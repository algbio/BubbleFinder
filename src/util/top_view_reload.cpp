// Finds snarls and other bubbles from saved SPQR trees.
// Reads one part of the index at a time to keep memory use small.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "util/top_view.hpp"
#include "util/all_topology.hpp"
#include "util/spqr_partition_index.hpp"
#include "stats/requests.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqri_builder.hpp"
#include "util/spqr64_index_reader.hpp"
#include "util/query64_owned_raw_orchestrator.hpp"
#include "io/graph_io.hpp"
#include "io/snarl_clique_cover.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/query_memory_profile.hpp"

namespace haplobubble
{
    namespace
    {

        [[noreturn]] void fail(const std::string &detail)
        {
            throw std::runtime_error("invalid SPQR query: " + detail);
        }

        void add(std::uint64_t &value, std::uint64_t increment, const char *detail)
        {
            if (increment > std::numeric_limits<std::uint64_t>::max() - value)
            {
                throw std::overflow_error(detail);
            }
            value += increment;
        }

        std::string_view rendered_name(const spqr_partition_index::BorrowedGlobalNodeName &name,
                                       std::array<char, 20> &storage)
        {
            if (name.is_string())
                return name.string_view_value();
            const auto encoded = std::to_chars(storage.data(), storage.data() + storage.size(),
                                               name.numeric_value());
            if (encoded.ec != std::errc{})
                fail("numeric canonical name");
            return {storage.data(), static_cast<std::size_t>(encoded.ptr - storage.data())};
        }

        class GlobalNamesRef
        {
          public:
            static GlobalNamesRef
            borrow(const spqr_partition_index::MappedGlobalNodeNamesView &mapped)
            {
                if (!mapped.valid())
                    fail("mapped GLOBNAME view is not bound");
                GlobalNamesRef result;
                result.mapped_ = &mapped;
                return result;
            }

            static GlobalNamesRef borrow(const gfa_wide::Graph &direct)
            {
                if (direct.node_count() == 0u)
                    fail("direct GFA name table is empty");
                GlobalNamesRef result;
                result.direct_ = &direct;
                return result;
            }

            std::uint64_t count() const
            {
                if (mapped_ != nullptr)
                    return mapped_->count();
                if (direct_ != nullptr)
                    return direct_->node_count();
                fail("unbound global name source");
            }

            bool dense_numeric_range(std::uint64_t &base, std::uint64_t &size) const
            {
                if (mapped_ != nullptr)
                {
                    if (mapped_->has_stored_names() || mapped_->trash_begin() != mapped_->count())
                    {
                        return false;
                    }
                    base = mapped_->numeric_base();
                    size = mapped_->count();
                    return true;
                }
                if (direct_ != nullptr && direct_->has_dense_numeric_names())
                {
                    base = direct_->numeric_name_base();
                    size = direct_->node_count();
                    return true;
                }
                return false;
            }

            std::uint64_t trash_begin() const
            {
                if (mapped_ != nullptr)
                    return mapped_->trash_begin();
                if (direct_ != nullptr)
                    return std::min(direct_->trash_node_begin, direct_->node_count());
                fail("unbound global name source");
            }

            spqr_partition_index::BorrowedGlobalNodeName name(std::uint64_t ordinal) const
            {
                if (mapped_ != nullptr)
                    return mapped_->name(ordinal);
                if (direct_ == nullptr || ordinal >= direct_->node_count())
                {
                    fail("direct global name ordinal");
                }
                if (direct_->node_has_numeric_name(ordinal))
                {
                    return spqr_partition_index::BorrowedGlobalNodeName::from_numeric(
                        direct_->numeric_node_name(ordinal));
                }
                return spqr_partition_index::BorrowedGlobalNodeName::from_string(
                    direct_->node_name(ordinal));
            }

          private:
            const spqr_partition_index::MappedGlobalNodeNamesView *mapped_ = nullptr;
            const gfa_wide::Graph *direct_ = nullptr;
        };

        struct NativeQueryShard
        {
            const spqr_index::NativeStructuralReady *owner;
            std::size_t ordinal;
            spqr_partition_index::topology_view::MappedTopologyView topology;
        };

        struct NativeQuerySource
        {
            const spqr_index::NativeStructuralReady &owner;
            std::size_t shard_count() const { return owner.shard_count(); }
            NativeQueryShard bind_shard(std::size_t ordinal) const
            {
                return {&owner, ordinal, owner.topology(ordinal)};
            }
        };

        template <class Source>
        inline constexpr bool query_edge64_source =
            std::is_same_v<Source, spqr_partition_index::WidePartitionQuerySource64>;

        template <class Callback>
        decltype(auto)
        with_wide_query_source(const spqr_partition_index::MappedPartitionViews &mapped,
                               std::uint64_t trash_begin, Callback &&callback)
        {
            namespace spi = spqr_partition_index;
            // The headers tell if 64 bit edge ids are needed. If not, keep all the 32 bit size checks
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            // Test hook that forces a small index through the 64 bit edge code. Not in normal builds
            const bool force_query64 = std::getenv("BF_DIAGNOSTIC_FORCE_RELOAD_QUERY64") != nullptr;
            if (force_query64)
                std::cerr << "[diagnostic-memory] forced_reload_query64=1\n";
#else
            constexpr bool force_query64 = false;
#endif
            if (force_query64 || spi::wide_width::probe_complete_component_headers(
                                     mapped.index()) == spi::wide_width::Probe::edge64_required)
            {
                const spi::WidePartitionQuerySource64 source(mapped, trash_begin);
                return callback(source);
            }
            const spi::WidePartitionQuerySource source(mapped, trash_begin);
            return callback(source);
        }

        template <class Source> bool query_materializes_wide(const Source &)
        {
            return false;
        }
        bool query_materializes_wide(const spqr_partition_index::WidePartitionQuerySource &)
        {
            return true;
        }
        bool query_materializes_wide(const spqr_partition_index::WidePartitionQuerySource64 &)
        {
            return true;
        }

        std::optional<spqr_partition_index::WidePartitionQuerySource64::QueryTree>
        query_raw_tree(const spqr_partition_index::WidePartitionQuerySource64::Shard &shard,
                       std::uint32_t block, std::uint64_t ordinal = UINT64_MAX)
        {
            return shard.tree(block, ordinal);
        }

        std::uint32_t query_tree_node_count(
            const std::optional<spqr_partition_index::WidePartitionQuerySource64::QueryTree> &tree)
        {
            if (!tree)
                fail("unbound 64-bit query tree size probe");
            return std::visit([](const auto &typed) { return typed.tree_node_count(); }, *tree);
        }

        const spqr_partition_index::spqr_view::BorrowedSpqrTree *query_narrow_tree(
            const std::optional<spqr_partition_index::WidePartitionQuerySource64::QueryTree> &tree)
        {
            return tree ? std::get_if<spqr_partition_index::spqr_view::BorrowedSpqrTree>(&*tree)
                        : nullptr;
        }

        std::uint32_t query_tree_node_count(
            const std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree> &tree)
        {
            if (!tree)
                fail("unbound narrow query tree size probe");
            return tree->tree_node_count();
        }

        const spqr_partition_index::spqr_view::BorrowedSpqrTree *query_narrow_tree(
            const std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree> &tree)
        {
            return tree ? &*tree : nullptr;
        }

        spqr_partition_index::query64::KernelTreeReader query_wide_kernel_tree(
            const spqr_partition_index::WidePartitionQuerySource64::Shard &shard,
            const std::optional<spqr_partition_index::WidePartitionQuerySource64::QueryTree> &tree,
            std::uint32_t block)
        {
            namespace q64 = spqr_partition_index::query64;
            if (!tree)
                fail("64-bit query kernel tree absent");
            const auto *owned = shard.owned_tree(block);
            const auto *borrowed = query_narrow_tree(tree);
            if (bool(owned) == bool(borrowed))
                fail("64-bit query kernel backing association");
            const auto reader = owned ? q64::KernelTreeReader::bind_owned(*owned)
                                      : q64::KernelTreeReader::bind_borrowed(*borrowed);
            if (reader.block() != block || reader.tree_node_count() != query_tree_node_count(tree))
                fail("64-bit query kernel block binding");
            return reader;
        }

        std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree>
        query_raw_tree(const spqr_partition_index::WidePartitionQuerySource::Shard &shard,
                       std::uint32_t block, std::uint64_t ordinal = UINT64_MAX)
        {
            return shard.tree(block, ordinal);
        }

        std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree>
        query_raw_tree(const spqr_partition_index::MappedPartitionViews::ShardViews &shard,
                       std::uint32_t block, std::uint64_t ordinal = UINT64_MAX)
        {
            // Use the direct index when it matches, else fall back to keyed lookup
            const auto records = shard.spqr.tree_blocks();
            const auto stored = ordinal < records.size && records.at(ordinal).block == block
                                    ? shard.spqr.block(ordinal)
                                    : shard.spqr.find_block(block);
            if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                stored.traversal_preorder().empty())
                return std::nullopt;
            return spqr_partition_index::spqr_view::BorrowedSpqrTree::bind(stored);
        }

        std::optional<spqr_partition_index::spqr_view::BorrowedSpqrTree>
        query_raw_tree(const NativeQueryShard &shard, std::uint32_t block,
                       std::uint64_t = UINT64_MAX)
        {
            auto tree = shard.owner->raw_tree(shard.ordinal, block);
            if (!tree.valid())
                return std::nullopt;
            return tree;
        }

    }
    namespace
    {
        // Keep signs on endpoints until the shared output step. Numeric names remove duplicates early
        struct RawSuperbubblePair
        {
            std::uint64_t first, second;
            bool operator<(const RawSuperbubblePair &other) const
            {
                return std::pair{first, second} < std::pair{other.first, other.second};
            }
            bool operator==(const RawSuperbubblePair &other) const
            {
                return first == other.first && second == other.second;
            }
        };

        struct RawSuperbubbleSink final : spqr_topology::DirectedRawSuperbubbleSink
        {
            explicit RawSuperbubbleSink(bool trivial) : include_trivial(trivial) {}
            bool include_trivial;
            std::vector<RawSuperbubblePair> pairs;
            void push(const spqr_topology::DirectedRawSuperbubbleEvent &event) override
            {
                // commit() already made the selection, so apply -T before projecting or removing duplicates
                if (!include_trivial && !event.nontrivial)
                    return;
                if (event.source_global_raw_ordinal > (UINT64_MAX >> 1u) ||
                    event.target_global_raw_ordinal > (UINT64_MAX >> 1u))
                    fail("standalone signed endpoint width");
                auto a = (event.source_global_raw_ordinal << 1u) | event.source_reverse;
                auto b = (event.target_global_raw_ordinal << 1u) | event.target_reverse;
                if (std::pair{b ^ 1u, a ^ 1u} < std::pair{a, b})
                {
                    const auto source = b ^ 1u;
                    b = a ^ 1u;
                    a = source;
                }
                pairs.push_back({a, b});
            }
        };

        int compare_rendered_with_tail(
            const spqr_partition_index::BorrowedGlobalNodeName &left_name, char left_tail,
            const spqr_partition_index::BorrowedGlobalNodeName &right_name, char right_tail)
        {
            std::array<char, 20> left_storage{}, right_storage{};
            const auto left = rendered_name(left_name, left_storage);
            const auto right = rendered_name(right_name, right_storage);
            const auto shared = std::min(left.size(), right.size());
            const int prefix = left.substr(0u, shared).compare(right.substr(0u, shared));
            if (prefix != 0)
                return prefix;
            const auto compare_char = [](char a, char b)
            {
                if (std::char_traits<char>::lt(a, b))
                    return -1;
                if (std::char_traits<char>::lt(b, a))
                    return 1;
                return 0;
            };
            if (left.size() == right.size())
                return compare_char(left_tail, right_tail);
            if (left.size() < right.size())
            {
                const int next = compare_char(left_tail, right[left.size()]);
                // Same next byte. The left string plus tail ends first, while the right still has its tail
                return next != 0 ? next : -1;
            }
            const int next = compare_char(left[right.size()], right_tail);
            return next != 0 ? next : 1;
        }

        struct RankedSuperbubbleSink final : spqr_topology::DirectedRawSuperbubbleSink
        {
            using CanonicalNames =
                spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView;

            RankedSuperbubbleSink(GlobalNamesRef name_source, CanonicalNames canonical_names,
                                  bool numeric_names, bool trivial)
                : names(name_source), canonical(canonical_names), all_numeric(numeric_names),
                  include_trivial(trivial)
            {
            }

            GlobalNamesRef names;
            CanonicalNames canonical;
            bool all_numeric;
            bool include_trivial;
            std::vector<std::uint64_t> pairs;

            void push(const spqr_topology::DirectedRawSuperbubbleEvent &event) override
            {
                if (!include_trivial && !event.nontrivial)
                    return;
                if (event.source_global_raw_ordinal > (UINT64_MAX >> 1u) ||
                    event.target_global_raw_ordinal > (UINT64_MAX >> 1u))
                    fail("standalone signed endpoint width");
                auto first = canonical.rank(event.source_global_raw_ordinal);
                auto second = canonical.rank(event.target_global_raw_ordinal);
                // Signs are removed later, so aliases and same node pairs drop out of the output
                if (first == second)
                    return;
                if (all_numeric)
                {
                    // Ranks follow the decimal text and '+'/'-' sort before digits, so order matches
                    if (second < first)
                        std::swap(first, second);
                }
                else
                {
                    // Compare the reverse complements without copying names.
                    const char first_tail = event.source_reverse ? '+' : '-';
                    const char second_tail = event.target_reverse ? '-' : '+';
                    if (compare_rendered_with_tail(
                            names.name(event.target_global_raw_ordinal), second_tail,
                            names.name(event.source_global_raw_ordinal), first_tail) < 0)
                        std::swap(first, second);
                }
                pairs.push_back((static_cast<std::uint64_t>(first) << 32u) | second);
            }
        };

        // Packs up to 15 digits as nibbles, so key order matches text order (1 < 10 < 100 < 2)
        std::uint64_t numeric_superbubble_name_key(std::uint64_t value)
        {
            std::array<char, 15> digits{};
            const auto converted =
                std::to_chars(digits.data(), digits.data() + digits.size(), value);
            if (converted.ec != std::errc{})
                fail("superbubble numeric key width");
            std::uint64_t key = 0u;
            for (const char *digit = digits.data(); digit != converted.ptr; ++digit)
            {
                key = (key << 4u) | static_cast<std::uint64_t>(*digit - '0' + 1);
            }
            const auto length = static_cast<unsigned>(converted.ptr - digits.data());
            return key << (4u * (16u - length));
        }

        void append_numeric_superbubble_name(std::string &buffer, std::uint64_t key)
        {
            while (key != 0u)
            {
                buffer.push_back(static_cast<char>('0' + (key >> 60u) - 1u));
                key <<= 4u;
            }
        }

        std::optional<std::uint64_t>
        try_write_dense_numeric_superbubble_pairs(std::vector<RawSuperbubblePair> &pairs,
                                                  GlobalNamesRef names, const std::string &output)
        {
            constexpr std::uint64_t largest_name = 999999999999999ull;
            std::uint64_t base = 0u;
            std::uint64_t count = 0u;
            if (!names.dense_numeric_range(base, count) || count == 0u || base > largest_name ||
                count - 1u > largest_name - base)
            {
                return std::nullopt;
            }
            // Check everything before changing the vector, so a failure never half changes it
            std::size_t kept = 0u;
            for (const auto pair : pairs)
            {
                const std::uint64_t source = pair.first >> 1u;
                const std::uint64_t target = pair.second >> 1u;
                if (source >= count || target >= count)
                {
                    fail("superbubble numeric endpoint ordinal");
                }
                if (source == target)
                    continue;
                auto first = numeric_superbubble_name_key(base + source);
                auto second = numeric_superbubble_name_key(base + target);
                // Sign characters sort before digits, so sorting the bare numbers gives the same order
                if (second < first)
                    std::swap(first, second);
                pairs[kept++] = {first, second};
            }
            pairs.resize(kept);
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            const auto write = [&](std::ostream &stream)
            {
                constexpr std::size_t chunk_size = 1u << 20u;
                std::string buffer;
                buffer.reserve(chunk_size + 64u);
                buffer.append(std::to_string(pairs.size()));
                buffer.push_back('\n');
                for (const auto &pair : pairs)
                {
                    append_numeric_superbubble_name(buffer, pair.first);
                    buffer.push_back(' ');
                    append_numeric_superbubble_name(buffer, pair.second);
                    buffer.push_back('\n');
                    if (buffer.size() >= chunk_size)
                    {
                        stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                    }
                }
                stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                if (!stream)
                    fail("standalone superbubble output");
            };
            if (output.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output, "standalone shared SPQR superbubbles", write);
            return pairs.size();
        }

        std::uint64_t write_raw_superbubble_pairs(std::vector<RawSuperbubblePair> pairs,
                                                  GlobalNamesRef names, const std::string &output)
        {
            if (const auto count = try_write_dense_numeric_superbubble_pairs(pairs, names, output))
            {
                return *count;
            }
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            std::vector<std::pair<std::string, std::string>> named;
            named.reserve(pairs.size());
            for (const auto &pair : pairs)
            {
                std::array<char, 20> sa{}, sb{};
                std::string a(rendered_name(names.name(pair.first >> 1u), sa));
                std::string b(rendered_name(names.name(pair.second >> 1u), sb));
                a.push_back((pair.first & 1u) ? '-' : '+');
                b.push_back((pair.second & 1u) ? '-' : '+');
                auto projected = GraphIO::canonicalBidirectedBubblePair(std::move(a), std::move(b));
                if (projected.first != projected.second)
                    named.push_back(std::move(projected));
            }
            std::vector<RawSuperbubblePair>().swap(pairs);
            std::sort(named.begin(), named.end());
            named.erase(std::unique(named.begin(), named.end()), named.end());
            const auto write = [&](std::ostream &stream)
            {
                stream << named.size() << '\n';
                for (const auto &pair : named)
                    stream << pair.first << ' ' << pair.second << '\n';
                if (!stream)
                    fail("standalone superbubble output");
            };
            if (output.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output, "standalone shared SPQR superbubbles", write);
            return named.size();
        }

        std::uint64_t write_ranked_superbubble_pairs(
            std::vector<std::uint64_t> pairs, GlobalNamesRef names,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                &canonical,
            const std::string &output)
        {
            // Build the tables if needed. The alias reads below use them
            canonical.materialize();
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            const auto write = [&](std::ostream &stream)
            {
                std::string buffer;
                buffer.reserve(1u << 20u);
                buffer.append(std::to_string(pairs.size()));
                buffer.push_back('\n');
                for (const auto packed : pairs)
                {
                    const auto first = static_cast<std::uint32_t>(packed >> 32u);
                    const auto second = static_cast<std::uint32_t>(packed);
                    const auto first_raw = canonical.representative(first);
                    const auto second_raw = canonical.representative(second);
                    std::array<char, 20> first_storage{}, second_storage{};
                    const auto first_name = rendered_name(names.name(first_raw), first_storage);
                    const auto second_name = rendered_name(names.name(second_raw), second_storage);
                    buffer.append(first_name.data(), first_name.size());
                    buffer.push_back(' ');
                    buffer.append(second_name.data(), second_name.size());
                    buffer.push_back('\n');
                    if (buffer.size() >= (1u << 20u))
                    {
                        stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                    }
                }
                stream.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                if (!stream)
                    fail("standalone superbubble output");
            };
            if (output.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output, "standalone shared SPQR superbubbles", write);
            return pairs.size();
        }
    }

    std::optional<std::uint64_t> compute_gfa_superbubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial)
    {
        if (path == output_path)
            fail("superbubble input/output path");
        RawSuperbubbleSink sink(include_trivial);
        spqr_topology::DirectedRawSuperbubbleSink &output = sink;
        std::uint64_t count = 0u;
        const auto consume_names = [&](const gfa_wide::Graph &graph)
        {
            count = write_raw_superbubble_pairs(std::move(sink.pairs),
                                                GlobalNamesRef::borrow(graph), output_path);
        };
        const bool consumed = spqr_index::compute_gfa_superbubbles(
            path, threads, output, consume_names);
        return consumed ? std::optional<std::uint64_t>(count) : std::nullopt;
    }

    namespace
    {
        // Each block runs on one thread with its own workspace. Never nest the schedulers
        template <class Visit>
        void visit_small_query_blocks(std::uint64_t block_count, std::uint32_t workers,
                                      const Visit &visit)
        {
            std::atomic<std::uint64_t> next{0u};
            std::atomic<bool> failed{false};
            std::vector<std::exception_ptr> errors(workers);
            const auto run = [&](std::uint32_t lane)
            {
                try
                {
                    while (!failed.load(std::memory_order_relaxed))
                    {
                        const auto begin = next.fetch_add(64u, std::memory_order_relaxed);
                        if (begin >= block_count)
                            break;
                        const auto end = begin + std::min<std::uint64_t>(64u, block_count - begin);
                        for (auto i = begin; i < end; ++i)
                            visit(i, lane);
                    }
                }
                catch (...)
                {
                    errors[lane] = std::current_exception();
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            std::vector<std::thread> pool;
            try
            {
                for (std::uint32_t lane = 1u; lane < workers; ++lane)
                    pool.emplace_back(run, lane);
            }
            catch (...)
            {
                failed.store(true, std::memory_order_relaxed);
                for (auto &thread : pool)
                    thread.join();
                throw;
            }
            run(0u);
            for (auto &thread : pool)
                thread.join();
            for (const auto &error : errors)
                if (error)
                    std::rethrow_exception(error);
        }

        std::uint64_t write_raw_ultrabubble_pairs(std::vector<RawSuperbubblePair> pairs,
                                                  GlobalNamesRef names,
                                                  const std::string &output_path)
        {
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
            const auto write = [&](std::ostream &stream)
            {
                stream << pairs.size() << '\n';
                for (const auto &pair : pairs)
                {
                    std::array<char, 20> sa{}, sb{};
                    stream << rendered_name(names.name(pair.first >> 1u), sa)
                           << ((pair.first & 1u) ? '+' : '-') << ' '
                           << rendered_name(names.name(pair.second >> 1u), sb)
                           << ((pair.second & 1u) ? '+' : '-') << '\n';
                }
                if (!stream)
                    fail("standalone ultrabubble output");
            };
            if (output_path.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output_path, "shared SPQR ultrabubbles", write);
            return pairs.size();
        }
        struct RawUltrabubbleSink final : spqr_topology::SignedRawUltrabubbleSink
        {
            bool wants_directed_details() const noexcept override { return false; }
            explicit RawUltrabubbleSink(bool trivial, bool bounded = false)
                : include_trivial(trivial), bounded_pages(bounded)
            {
            }
            bool include_trivial;
            bool bounded_pages;
            std::vector<RawSuperbubblePair> pairs;
            // Use small pages so no worker keeps a big growing vector
            // (under 512 KiB extra each)
            std::vector<std::vector<RawSuperbubblePair>> pages;
            void push(const spqr_topology::SignedRawUltrabubbleEvent &event) override
            {
                if (!(event.topology_mask & TopologyUltrabubble) ||
                    (!include_trivial && !(event.nontrivial_topology_mask & TopologyUltrabubble)))
                    return;
                if (event.first_raw_ordinal > (UINT64_MAX >> 1u) ||
                    event.second_raw_ordinal > (UINT64_MAX >> 1u) || event.first_sign > 1u ||
                    event.second_sign > 1u)
                    fail("standalone ultrabubble endpoint width/sign");
                auto a = (event.first_raw_ordinal << 1u) | (event.first_sign == 0u);
                auto b = (event.second_raw_ordinal << 1u) | (event.second_sign == 0u);
                if (a > b)
                    std::swap(a, b);
                if (std::pair{a ^ 1u, b ^ 1u} < std::pair{a, b})
                {
                    a ^= 1u;
                    b ^= 1u;
                }
                if (!bounded_pages)
                {
                    pairs.push_back({a, b});
                }
                else
                {
                    constexpr std::size_t page_pairs = 32768u;
                    if (pages.empty() || pages.back().size() == page_pairs)
                    {
                        pages.emplace_back();
                        pages.back().reserve(page_pairs);
                    }
                    pages.back().push_back({a, b});
                }
            }
        };
    }

    std::optional<std::uint64_t> compute_gfa_ultrabubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial)
    {
        if (path == output_path)
            fail("ultrabubble input/output path");
        RawUltrabubbleSink sink(include_trivial);
        std::uint64_t count = 0;
        const bool consumed = spqr_index::compute_gfa_ultrabubbles(
            path, threads, sink,
            [&](const gfa_wide::Graph &graph)
            {
                count = write_raw_ultrabubble_pairs(std::move(sink.pairs),
                                                    GlobalNamesRef::borrow(graph), output_path);
            });
        return consumed ? std::optional<std::uint64_t>(count) : std::nullopt;
    }

    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const std::string &path,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads)
    {
        if (path.empty() || path == output_path)
            fail("ultrabubble input/output path");
        spqr_partition_index::MappedPartitionViews mapped(path);
        return reload_spqr_ultrabubbles_to_tsv(mapped, output_path, include_trivial, threads);
    }

    template <class Source>
    static std::uint64_t query_structural_ultrabubbles(const Source &mapped, GlobalNamesRef names,
                                                       const std::string &output_path,
                                                       bool include_trivial, std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        RawUltrabubbleSink sink(include_trivial);
        struct DiscardFactors final : spqr_topology::RawTopologySink
        {
            void push_pair(const spqr_topology::RawTopologyPair &) override {}
            void push_clique(const spqr_topology::RawTopologyCliqueView &) override {}
        } unused;
        std::uint64_t tree_nodes = 0u;
        for (std::uint64_t shard = 0u; shard != mapped.shard_count(); ++shard)
        {
            const auto bound = mapped.bind_shard(shard);
            const auto blocks = bound.topology.blocks();
            const bool block_parallel = threads > 1u && blocks.size >= 10000u &&
                                        std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr &&
                                        std::getenv("BF_TEST_INTRA_SPQR_SMALL") == nullptr;
            const auto block_workers = block_parallel ? threads : 1u;
            std::vector<spqr_topology::UltrabubbleBlockWorkspace> workspaces(block_workers);
            std::vector<spqr_topology::query64::UltrabubbleBlockWorkspace> wide_workspaces(
                query_edge64_source<Source> ? block_workers : 0u);
            auto &workspace = workspaces[0];
            if constexpr (!query_edge64_source<Source>)
                for (std::uint32_t lane = 1u; lane < block_workers; ++lane)
                    workspaces[lane].share_shard_cache_from(workspace, bound.topology, false);
            if constexpr (query_edge64_source<Source>)
            {
                for (std::uint32_t lane = 1u; lane < block_workers; ++lane)
                    wide_workspaces[lane].share_shard_cache_from(wide_workspaces[0], bound.topology,
                                                                 false);
            }
            const auto run_non_tree = [&](const auto &block, std::uint32_t lane, auto &output)
            {
                if constexpr (query_edge64_source<Source>)
                    spqr_topology::query64::run_non_tree_ultrabubble_kernel(
                        bound.topology, block, wide_workspaces[lane], unused, &output);
                else
                    spqr_topology::run_non_tree_ultrabubble_kernel(
                        bound.topology, block, workspaces[lane], unused, &output);
            };
            std::vector<std::uint64_t> large_blocks;
            if (block_parallel)
            {
                std::vector<std::vector<std::uint64_t>> large_by_lane(threads);
                std::vector<std::uint64_t> small_nodes(threads, 0u);
                std::vector<RawUltrabubbleSink> lanes;
                lanes.reserve(block_workers);
                for (std::uint32_t lane = 0u; lane < block_workers; ++lane)
                    lanes.emplace_back(include_trivial, true);
                visit_small_query_blocks(
                    blocks.size, block_workers,
                    [&](std::uint64_t i, std::uint32_t lane)
                    {
                        const auto block = blocks.at(i);
                        if (block.node_end - block.node_begin < 3u ||
                            block.input_edge_end - block.input_edge_begin < 2u)
                        {
                            run_non_tree(block, lane, lanes[lane]);
                        }
                        else
                        {
                            const auto tree = query_raw_tree(bound, block.block, i);
                            if (!tree)
                                fail("small ultrabubble tree changed after admission");
                            if (query_tree_node_count(tree) >= 100000u)
                            {
                                large_by_lane[lane].push_back(i);
                                return;
                            }
                            add(small_nodes[lane], query_tree_node_count(tree),
                                "small query node count");
                            if constexpr (query_edge64_source<Source>)
                            {
                                const auto wide = query_wide_kernel_tree(bound, tree, block.block);
                                const auto plan = spi::query64::build_kernel_traversal_plan(wide);
                                spqr_topology::query64::run_spqr_ultrabubble_kernel(
                                    wide, bound.topology, block, plan, wide_workspaces[lane],
                                    unused, &lanes[lane]);
                            }
                            else if (const auto *narrow = query_narrow_tree(tree))
                            {
                                const auto plan = spqr_topology::build_spqr_traversal_plan(*narrow);
                                spqr_topology::run_spqr_ultrabubble_kernel(
                                    *narrow, bound.topology, block, plan, workspaces[lane], unused,
                                    &lanes[lane]);
                            }
                            else
                                fail("small ultrabubble unexpected query tree type");
                        }
                    });
                std::size_t count = sink.pairs.size();
                for (const auto &lane : lanes)
                    for (const auto &page : lane.pages)
                    {
                        if (page.size() > std::numeric_limits<std::size_t>::max() - count)
                            fail("small ultrabubble output overflow");
                        count += page.size();
                    }
                sink.pairs.reserve(count);
                for (auto &lane : lanes)
                    for (auto &page : lane.pages)
                    {
                        sink.pairs.insert(sink.pairs.end(), page.begin(), page.end());
                        std::vector<RawSuperbubblePair>().swap(page);
                    }
                for (std::uint32_t lane = 0u; lane < threads; ++lane)
                {
                    large_blocks.insert(large_blocks.end(), large_by_lane[lane].begin(),
                                        large_by_lane[lane].end());
                    add(tree_nodes, small_nodes[lane], "small query node count");
                }
                std::sort(large_blocks.begin(), large_blocks.end());
            }
            for (std::uint64_t slot = 0u;
                 slot < (block_parallel ? large_blocks.size() : blocks.size); ++slot)
            {
                const auto i = block_parallel ? large_blocks[slot] : slot;
                const auto block = blocks.at(i);
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                {
                    run_non_tree(block, 0u, sink);
                }
                else
                {
                    const auto borrowed = query_raw_tree(bound, block.block, i);
                    if (!borrowed)
                        fail("ultrabubbles requires direct-navigation SPQR; recreate the index");
                    const auto run_tree = [&](const auto &tree, auto &tree_workspace)
                    {
                        constexpr bool edge64 = std::is_same_v<std::decay_t<decltype(tree)>,
                                                               spi::query64::KernelTreeReader>;
                        const auto plan = [&]
                        {
                            if constexpr (edge64)
                                return spi::query64::build_kernel_traversal_plan(tree);
                            else
                                return spqr_topology::build_spqr_traversal_plan(tree);
                        }();
                        if (threads >= 2u && std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr &&
                            (tree.tree_node_count() >= 100000u ||
                             std::getenv("BF_TEST_INTRA_SPQR_SMALL") != nullptr))
                        {
                            const auto schedule = [&]
                            {
                                if constexpr (edge64)
                                    return spi::query64::make_kernel_subtree_schedule(tree, plan,
                                                                                      threads);
                                else
                                    return spqr_topology::SpqrSubtreeSchedule(tree, plan, threads);
                            }();
                            std::vector<RawUltrabubbleSink> lanes;
                            lanes.reserve(threads);
                            for (std::uint32_t w = 0; w < threads; ++w)
                                lanes.emplace_back(include_trivial, true);
                            // DiscardFactors has no state, so threads can share it. The rest is per thread
                            std::vector<spqr_topology::RawTopologySink *> factors(threads, &unused);
                            std::vector<spqr_topology::SignedRawUltrabubbleSink *> outputs;
                            for (auto &lane : lanes)
                                outputs.push_back(&lane);
                            if constexpr (edge64)
                                spqr_topology::query64::run_parallel_spqr_ultrabubble_kernel(
                                    tree, bound.topology, block, plan, schedule, tree_workspace,
                                    factors, outputs);
                            else
                                spqr_topology::run_parallel_spqr_ultrabubble_kernel(
                                    tree, bound.topology, block, plan, schedule, tree_workspace,
                                    factors, outputs);
                            std::size_t count = sink.pairs.size();
                            for (const auto &lane : lanes)
                                for (const auto &page : lane.pages)
                                    count += page.size();
                            sink.pairs.reserve(count);
                            for (auto &lane : lanes)
                            {
                                for (auto &page : lane.pages)
                                {
                                    sink.pairs.insert(sink.pairs.end(), page.begin(), page.end());
                                    std::vector<RawSuperbubblePair>().swap(page);
                                }
                            }
                        }
                        else
                        {
                            if constexpr (edge64)
                                spqr_topology::query64::run_spqr_ultrabubble_kernel(
                                    tree, bound.topology, block, plan, tree_workspace, unused,
                                    &sink);
                            else
                                spqr_topology::run_spqr_ultrabubble_kernel(
                                    tree, bound.topology, block, plan, tree_workspace, unused,
                                    &sink);
                        }
                        tree_nodes += tree.tree_node_count();
                    };
                    if constexpr (query_edge64_source<Source>)
                    {
                        const auto wide = query_wide_kernel_tree(bound, borrowed, block.block);
                        run_tree(wide, wide_workspaces[0]);
                    }
                    else if (const auto *narrow = query_narrow_tree(borrowed))
                    {
                        run_tree(*narrow, workspace);
                    }
                    else
                        fail("ultrabubble unexpected query tree type");
                }
            }
        }
        std::cerr << "[ultrabubbles-spqr] source="
                  << (query_materializes_wide(mapped) ? "BFWSPQR+BLOCKCUT" : "SPQRVIEW+TOPOLOGY")
                  << " persisted_bubble_sections_read=0 spqr_builds=0"
                  << " snapshot_reconstructions=0 skeleton_materializations="
                  << (query_materializes_wide(mapped) ? "wide-query" : "0")
                  << " traversal_plan_builds="
                  << (query_materializes_wide(mapped) ? "wide-query" : "0")
                  << " tree_nodes=" << tree_nodes << '\n';
        return write_raw_ultrabubble_pairs(std::move(sink.pairs), names, output_path);
    }

    std::uint64_t
    reload_spqr_ultrabubbles_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                    const std::string &output_path, bool include_trivial,
                                    std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path)
            fail("ultrabubble input/output path");
        const auto &outer = mapped.index();
        const auto *section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!section)
            fail("ultrabubble reload requires GLOBNAME");
        const auto names =
            spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*section));
        if (spi::wide_query_detail::has_complete_components(outer))
        {
            return with_wide_query_source(mapped, names.trash_begin(),
                                          [&](const auto &source)
                                          {
                                              return query_structural_ultrabubbles(
                                                  source, GlobalNamesRef::borrow(names),
                                                  output_path, include_trivial, threads);
                                          });
        }
        if (const auto *blockcut = outer.find_unique_section(spi::block_cut_section_type))
        {
            const auto bytes = outer.section_payload(*blockcut);
            const auto manifest = spi::wide_query_detail::read(
                bytes, [&](std::istream &input)
                { return spi::BlockCutManifest::read(input, bytes.size); });
            if (std::any_of(manifest.blocks.begin(), manifest.blocks.end(), [](const auto &block)
                            { return (block.flags & spi::block_cut_wide_spqr_flag) != 0u; }))
            {
                return with_wide_query_source(mapped, names.trash_begin(),
                                              [&](const auto &source)
                                              {
                                                  return query_structural_ultrabubbles(
                                                      source, GlobalNamesRef::borrow(names),
                                                      output_path, include_trivial, threads);
                                              });
            }
        }
        return query_structural_ultrabubbles(mapped, GlobalNamesRef::borrow(names), output_path,
                                             include_trivial, threads);
    }

    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads)
    {
        if (!ready.valid() || threads == 0u)
            fail("native ultrabubble owner/workers");
        return query_structural_ultrabubbles(NativeQuerySource{ready},
                                             GlobalNamesRef::borrow(ready.graph_names()),
                                             output_path, include_trivial, threads);
    }

    std::optional<std::uint64_t> try_reload_spqr_snarls(const std::string &path,
                                                        const std::string &output_path,
                                                        bool include_trivial, std::uint32_t threads)
    {
        if (path.empty() || path == output_path || threads == 0u)
            fail("standalone snarl paths/workers");
        spqr_partition_index::MappedPartitionViews mapped(path);
        return try_reload_spqr_snarls(mapped, output_path, include_trivial, threads);
    }

    // Drop pairs a clique already covers, without expanding the clique.
    // Pair ids are local to one index part but clique ids are global, so map them first
    static void remove_covered_signed_snarl_pairs(
        std::vector<RawSuperbubblePair> &pairs,
        const std::vector<std::vector<std::uint64_t>> &cliques,
        const spqr_partition_index::topology_view::MappedTopologyView &topology)
    {
        if (pairs.empty() || cliques.empty())
            return;
        using Membership = std::pair<std::uint64_t, std::size_t>;
        std::size_t count = 0;
        for (const auto &clique : cliques)
        {
            if (clique.size() > std::numeric_limits<std::size_t>::max() - count)
                fail("snarl clique membership overflow");
            count += clique.size();
        }
        std::vector<Membership> memberships;
        memberships.reserve(count);
        for (std::size_t id = 0; id < cliques.size(); ++id)
            for (const auto endpoint : cliques[id])
                memberships.emplace_back(endpoint, id);
        std::sort(memberships.begin(), memberships.end());
        const auto range = [&](std::uint64_t endpoint)
        {
            return std::make_pair(
                std::lower_bound(memberships.begin(), memberships.end(), Membership{endpoint, 0}),
                std::upper_bound(memberships.begin(), memberships.end(),
                                 Membership{endpoint, std::numeric_limits<std::size_t>::max()}));
        };
        const auto global = [&](std::uint64_t local)
        {
            const auto raw = topology.global_node(local >> 1u);
            if (raw > (std::numeric_limits<std::uint64_t>::max() >> 1u))
                fail("snarl global signed endpoint overflow");
            return (raw << 1u) | (local & 1u);
        };
        pairs.erase(
            std::remove_if(pairs.begin(), pairs.end(),
                           [&](const auto &pair)
                           {
                               const auto a = global(pair.first), b = global(pair.second);
                               if (a == b)
                                   return false;
                               auto x = range(a), y = range(b);
                               if (x.second - x.first > y.second - y.first)
                                   std::swap(x, y);
                               if (x.first == x.second)
                                   return false;
                               for (auto it = x.first; it != x.second; ++it)
                                   if (std::binary_search(y.first, y.second,
                                                          Membership{y.first->first, it->second}))
                                       return true;
                               return false;
                           }),
            pairs.end());
    }

    static void remove_covered_signed_snarl_pairs64(
        std::vector<RawSuperbubblePair> &pairs,
        const std::vector<std::vector<std::uint64_t>> &cliques,
        const spqr_partition_index::topology_view::QueryMappedTopologyView64 &topology)
    {
        if (pairs.empty() || cliques.empty())
            return;
        using Membership = std::pair<std::uint64_t, std::size_t>;
        std::size_t count = 0;
        for (const auto &clique : cliques)
        {
            if (clique.size() > std::numeric_limits<std::size_t>::max() - count)
                fail("snarl clique membership overflow");
            count += clique.size();
        }
        std::vector<Membership> memberships;
        memberships.reserve(count);
        for (std::size_t id = 0; id < cliques.size(); ++id)
            for (const auto endpoint : cliques[id])
                memberships.emplace_back(endpoint, id);
        std::sort(memberships.begin(), memberships.end());
        const auto range = [&](std::uint64_t endpoint)
        {
            return std::make_pair(
                std::lower_bound(memberships.begin(), memberships.end(), Membership{endpoint, 0}),
                std::upper_bound(memberships.begin(), memberships.end(),
                                 Membership{endpoint, std::numeric_limits<std::size_t>::max()}));
        };
        const auto global = [&](std::uint64_t local)
        {
            const auto raw = topology.global_node(local >> 1u);
            if (raw > (std::numeric_limits<std::uint64_t>::max() >> 1u))
                fail("snarl global signed endpoint overflow");
            return (raw << 1u) | (local & 1u);
        };
        pairs.erase(
            std::remove_if(pairs.begin(), pairs.end(),
                           [&](const auto &pair)
                           {
                               const auto a = global(pair.first), b = global(pair.second);
                               if (a == b)
                                   return false;
                               auto x = range(a), y = range(b);
                               if (x.second - x.first > y.second - y.first)
                                   std::swap(x, y);
                               if (x.first == x.second)
                                   return false;
                               for (auto it = x.first; it != x.second; ++it)
                                   if (std::binary_search(y.first, y.second,
                                                          Membership{y.first->first, it->second}))
                                       return true;
                               return false;
                           }),
            pairs.end());
    }

    template <class Source>
    static std::optional<std::uint64_t>
    query_structural_snarls(const Source &mapped, GlobalNamesRef names,
                            const std::string &output_path, bool include_trivial,
                            std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        namespace st = spqr_topology;
        // Check that every block is compatible before writing anything
        const auto compatible = [&](const auto &bound)
        {
            const auto blocks = bound.topology.blocks();
            for (std::uint64_t i = 0; i < blocks.size; ++i)
            {
                const auto block = blocks.at(i);
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                    continue;
                const auto borrowed = query_raw_tree(bound, block.block, i);
                if (!borrowed)
                    return false;
                if (const auto *narrow = query_narrow_tree(borrowed))
                {
                    if (!narrow->has_transient_parent_edges() || !narrow->has_s_memberships())
                        return false;
                }
                else if constexpr (query_edge64_source<Source>)
                {
                    if (!std::visit(
                            [](const auto &tree) {
                                return tree.has_transient_parent_edges() &&
                                       tree.has_s_memberships();
                            },
                            *borrowed))
                        return false;
                }
                else
                    return false;
            }
            return true;
        };
        // Parts with 64 bit ids are checked once while collecting. Nothing is written until all pass
        if (!query_materializes_wide(mapped))
        {
            for (std::uint64_t shard = 0; shard < mapped.shard_count(); ++shard)
                if (!compatible(mapped.bind_shard(shard)))
                    return std::nullopt;
        }
        bubblefinder::stats::query_endpoint_read_ready(
            query_materializes_wide(mapped)
                ? "dispatch-open-map-name-binding-wide-validation-in-analysis"
                : "dispatch-open-map-name-binding-and-existing-structural-compatibility-preflight");
        struct Sink final : st::RawTopologySink, st::SignedRawSnarlSink
        {
            bool include_trivial;
            std::uint64_t node_count;
            std::uint64_t local_count;
            std::vector<RawSuperbubblePair> pairs;
            std::vector<std::vector<std::uint64_t>> cliques;
            Sink(bool trivial, std::uint64_t count, std::uint64_t local)
                : include_trivial(trivial), node_count(count), local_count(local)
            {
            }
            void push_pair(const st::RawTopologyPair &) override {}
            void push_clique(const st::RawTopologyCliqueView &) override {}
            // Signed callbacks run first. They reuse the cached P node results and the small S node code
            bool accepts_known_p() const noexcept override { return true; }
            bool legacy_loop_triviality() const noexcept override { return true; }
            bool wants_clique_occurrences() const noexcept override { return true; }
            void push_snarl_clique(const st::SignedRawSnarlSide *sides, std::uint64_t size) override
            {
                for (std::uint64_t i = 0; i < size; ++i)
                    if (sides[i].raw_node >= node_count || sides[i].local_node >= local_count)
                        fail("signed snarl clique endpoint");
                bubblefinder::io_detail::emit_signed_snarl_clique(
                    sides, size, include_trivial,
                    [&](auto factor) { cliques.push_back(std::move(factor)); });
            }
            st::SignedRawSnarlSink *signed_snarl_sink() noexcept override { return this; }
            void push_snarl(std::uint64_t a, std::uint8_t sa, std::uint64_t b, std::uint8_t sb,
                            bool nontrivial, std::uint32_t local_a, std::uint32_t local_b) override
            {
                if (a >= node_count || b >= node_count || sa > 1u || sb > 1u ||
                    local_a >= local_count || local_b >= local_count)
                    fail("signed snarl endpoint");
                if ((!include_trivial && !nontrivial) || (a == b && sa == sb))
                    return;
                // Pairs are ordered by their local ids in this section, not by global name
                a = (std::uint64_t{local_a} << 1u) | sa;
                b = (std::uint64_t{local_b} << 1u) | sb;
                if (b < a)
                    std::swap(a, b);
                pairs.push_back({a, b});
            }
        };
        struct ShardSnarls
        {
            std::vector<RawSuperbubblePair> pairs;
            std::vector<std::vector<std::uint64_t>> cliques;
        };
        std::vector<ShardSnarls> results;
        results.reserve(mapped.shard_count());
        std::uint64_t count = 0u, tree_nodes = 0u;
        for (std::uint64_t shard = 0; shard < mapped.shard_count(); ++shard)
        {
            const auto bound = mapped.bind_shard(shard);
            if (query_materializes_wide(mapped) && !compatible(bound))
                return std::nullopt;
            Sink sink(include_trivial, names.count(), bound.topology.counts().nodes);
            st::SnarlWorkspace workspace;
            std::vector<st::query64::SnarlWorkspace> wide_workspaces(
                query_edge64_source<Source> ? 1u : 0u);
            const auto components = bound.topology.components();
            for (std::uint64_t c = 0; c < components.size; ++c)
            {
                if constexpr (query_edge64_source<Source>)
                    st::query64::emit_cut_snarl_factors(bound.topology, components.at(c), c,
                                                        wide_workspaces[0], sink);
                else
                    st::emit_cut_snarl_factors(bound.topology, components.at(c), c, workspace,
                                               sink);
            }
            const auto blocks = bound.topology.blocks();
            const bool block_parallel = threads > 1u && blocks.size >= 10000u &&
                                        std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr &&
                                        std::getenv("BF_TEST_INTRA_SPQR_SMALL") == nullptr;
            std::vector<std::uint64_t> large_blocks;
            if (block_parallel)
            {
                std::vector<std::vector<std::uint64_t>> large_by_lane(threads);
                std::vector<std::uint64_t> small_nodes(threads, 0u);
                std::vector<st::SnarlWorkspace> scratch(threads);
                std::vector<st::query64::SnarlWorkspace> wide_scratch(
                    query_edge64_source<Source> ? threads : 0u);
                std::vector<Sink> lanes;
                lanes.reserve(threads);
                for (std::uint32_t lane = 0u; lane < threads; ++lane)
                    lanes.emplace_back(include_trivial, names.count(),
                                       bound.topology.counts().nodes);
                visit_small_query_blocks(
                    blocks.size, threads,
                    [&](std::uint64_t i, std::uint32_t lane)
                    {
                        const auto block = blocks.at(i);
                        if (block.node_end - block.node_begin == 2u &&
                            block.input_edge_end - block.input_edge_begin >= 2u)
                        {
                            if constexpr (query_edge64_source<Source>)
                                wide_scratch[lane].emit_native_two_pole_block(bound.topology, block,
                                                                              lanes[lane]);
                            else
                                scratch[lane].emit_native_two_pole_block(bound.topology, block,
                                                                         lanes[lane]);
                            return;
                        }
                        if (block.node_end - block.node_begin < 3u ||
                            block.input_edge_end - block.input_edge_begin < 2u)
                            return;
                        const auto tree = query_raw_tree(bound, block.block, i);
                        if (!tree)
                            fail("small snarl tree changed after admission");
                        if (query_tree_node_count(tree) >= 100000u)
                        {
                            large_by_lane[lane].push_back(i);
                            return;
                        }
                        add(small_nodes[lane], query_tree_node_count(tree),
                            "small query node count");
                        const std::vector<st::RawTopologySink *> outputs{&lanes[lane]};
                        if constexpr (query_edge64_source<Source>)
                        {
                            const auto wide = query_wide_kernel_tree(bound, tree, block.block);
                            const auto plan = spi::query64::build_kernel_traversal_plan(wide);
                            const auto schedule =
                                spi::query64::make_kernel_subtree_schedule(wide, plan, 1u);
                            st::query64::run_parallel_spqr_snarl_kernel(
                                wide, bound.topology, block, plan, schedule, wide_scratch[lane],
                                outputs);
                        }
                        else if (const auto *narrow = query_narrow_tree(tree))
                        {
                            const auto plan = st::build_spqr_traversal_plan(*narrow);
                            const st::SpqrSubtreeSchedule schedule(*narrow, plan, 1u);
                            st::run_parallel_spqr_snarl_kernel(*narrow, bound.topology, block, plan,
                                                               schedule, scratch[lane], outputs);
                        }
                        else
                            fail("small snarl unexpected query tree type");
                    });
                std::size_t pairs = sink.pairs.size(), cliques = sink.cliques.size();
                for (const auto &lane : lanes)
                {
                    if (lane.pairs.size() > std::numeric_limits<std::size_t>::max() - pairs ||
                        lane.cliques.size() > std::numeric_limits<std::size_t>::max() - cliques)
                        fail("small snarl output overflow");
                    pairs += lane.pairs.size();
                    cliques += lane.cliques.size();
                }
                sink.pairs.reserve(pairs);
                sink.cliques.reserve(cliques);
                for (auto &lane : lanes)
                {
                    sink.pairs.insert(sink.pairs.end(), lane.pairs.begin(), lane.pairs.end());
                    std::vector<RawSuperbubblePair>().swap(lane.pairs);
                    for (auto &clique : lane.cliques)
                        sink.cliques.push_back(std::move(clique));
                }
                for (std::uint32_t lane = 0u; lane < threads; ++lane)
                {
                    large_blocks.insert(large_blocks.end(), large_by_lane[lane].begin(),
                                        large_by_lane[lane].end());
                    add(tree_nodes, small_nodes[lane], "small query node count");
                }
                std::sort(large_blocks.begin(), large_blocks.end());
            }
            for (std::uint64_t slot = 0u;
                 slot < (block_parallel ? large_blocks.size() : blocks.size); ++slot)
            {
                const auto i = block_parallel ? large_blocks[slot] : slot;
                const auto block = blocks.at(i);
                if (block.node_end - block.node_begin == 2u &&
                    block.input_edge_end - block.input_edge_begin >= 2u)
                {
                    if constexpr (query_edge64_source<Source>)
                        wide_workspaces[0].emit_native_two_pole_block(bound.topology, block, sink);
                    else
                        workspace.emit_native_two_pole_block(bound.topology, block, sink);
                    continue;
                }
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                    continue;
                const auto borrowed = query_raw_tree(bound, block.block, i);
                if (!borrowed)
                    fail("standalone snarl tree changed after preflight");
                const auto run_tree = [&](const auto &tree, auto &tree_workspace)
                {
                    constexpr bool edge64 = std::is_same_v<std::decay_t<decltype(tree)>,
                                                           spi::query64::KernelTreeReader>;
                    const auto plan = [&]
                    {
                        if constexpr (edge64)
                            return spi::query64::build_kernel_traversal_plan(tree);
                        else
                            return st::build_spqr_traversal_plan(tree);
                    }();
                    const auto workers = tree.tree_node_count() >= 100000u ? threads : 1u;
                    const auto schedule = [&]
                    {
                        if constexpr (edge64)
                            return spi::query64::make_kernel_subtree_schedule(tree, plan, workers);
                        else
                            return st::SpqrSubtreeSchedule(tree, plan, workers);
                    }();
                    std::vector<Sink> lanes;
                    lanes.reserve(workers);
                    std::vector<st::RawTopologySink *> outputs;
                    outputs.reserve(workers);
                    outputs.push_back(&sink);
                    for (std::uint32_t w = 1; w < workers; ++w)
                    {
                        lanes.emplace_back(include_trivial, names.count(),
                                           bound.topology.counts().nodes);
                        outputs.push_back(&lanes.back());
                    }
                    if constexpr (edge64)
                        st::query64::run_parallel_spqr_snarl_kernel(
                            tree, bound.topology, block, plan, schedule, tree_workspace, outputs);
                    else
                        st::run_parallel_spqr_snarl_kernel(tree, bound.topology, block, plan,
                                                           schedule, tree_workspace, outputs);
                    for (auto &lane : lanes)
                    {
                        sink.pairs.insert(sink.pairs.end(), lane.pairs.begin(), lane.pairs.end());
                        std::vector<RawSuperbubblePair>().swap(lane.pairs);
                        for (auto &clique : lane.cliques)
                            sink.cliques.push_back(std::move(clique));
                    }
                    add(tree_nodes, tree.tree_node_count(), "snarl tree node count");
                };
                if constexpr (query_edge64_source<Source>)
                {
                    const auto wide = query_wide_kernel_tree(bound, borrowed, block.block);
                    run_tree(wide, wide_workspaces[0]);
                }
                else if (const auto *narrow = query_narrow_tree(borrowed))
                {
                    run_tree(*narrow, workspace);
                }
                else
                    fail("snarl unexpected query tree type");
            }
            std::sort(sink.pairs.begin(), sink.pairs.end());
            sink.pairs.erase(std::unique(sink.pairs.begin(), sink.pairs.end()), sink.pairs.end());
            for (auto &clique : sink.cliques)
                std::sort(clique.begin(), clique.end());
            std::sort(sink.cliques.begin(), sink.cliques.end());
            sink.cliques.erase(std::unique(sink.cliques.begin(), sink.cliques.end()),
                               sink.cliques.end());
            if constexpr (query_edge64_source<Source>)
                remove_covered_signed_snarl_pairs64(sink.pairs, sink.cliques, bound.topology);
            else
                remove_covered_signed_snarl_pairs(sink.pairs, sink.cliques, bound.topology);
            if (query_materializes_wide(mapped))
            {
                // Map endpoints to global ids before this index part is freed, and never decode it again
                const auto project = [&](std::uint64_t side)
                {
                    const auto raw = bound.topology.global_node(side >> 1u);
                    if (raw > (UINT64_MAX >> 1u))
                        fail("wide snarl signed endpoint overflow");
                    return (raw << 1u) | (side & 1u);
                };
                for (auto &pair : sink.pairs)
                {
                    pair.first = project(pair.first);
                    pair.second = project(pair.second);
                }
            }
            add(count, sink.pairs.size(), "snarl output count");
            add(count, sink.cliques.size(), "snarl clique output count");
            results.push_back({std::move(sink.pairs), std::move(sink.cliques)});
        }
        const auto global_names = names;
        const auto write = [&](std::ostream &out)
        {
            std::string buffer;
            buffer.reserve(1u << 20u);
            buffer.append(std::to_string(count));
            buffer.push_back('\n');
            for (std::size_t shard = 0; shard < results.size(); ++shard)
            {
                std::optional<spi::topology_view::MappedTopologyView> topology;
                if constexpr (!query_edge64_source<Source>)
                {
                    if (!query_materializes_wide(mapped))
                        topology = mapped.bind_shard(shard).topology;
                }
                for (const auto &clique : results[shard].cliques)
                {
                    for (std::size_t i = 0; i < clique.size(); ++i)
                    {
                        if (i)
                            buffer.push_back(' ');
                        std::array<char, 20> scratch{};
                        const auto name =
                            rendered_name(global_names.name(clique[i] >> 1u), scratch);
                        buffer.append(name.data(), name.size());
                        buffer.push_back((clique[i] & 1u) ? '-' : '+');
                        if (buffer.size() >= (1u << 20u))
                        {
                            out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                            buffer.clear();
                        }
                    }
                    buffer.push_back('\n');
                }
                for (const auto &pair : results[shard].pairs)
                {
                    std::array<char, 20> sa{}, sb{};
                    auto a = rendered_name(
                        global_names.name(topology ? topology->global_node(pair.first >> 1u)
                                                   : pair.first >> 1u),
                        sa);
                    auto b = rendered_name(
                        global_names.name(topology ? topology->global_node(pair.second >> 1u)
                                                   : pair.second >> 1u),
                        sb);
                    char sign_a = (pair.first & 1u) ? '-' : '+';
                    char sign_b = (pair.second & 1u) ? '-' : '+';
                    // Order by name first, then by sign on a tie (same as fastEndpointLess)
                    const auto order = a.compare(b);
                    if (order > 0 || (order == 0 && sign_b < sign_a))
                    {
                        std::swap(a, b);
                        std::swap(sign_a, sign_b);
                    }
                    buffer.append(a.data(), a.size());
                    buffer.push_back(sign_a);
                    buffer.push_back(' ');
                    buffer.append(b.data(), b.size());
                    buffer.push_back(sign_b);
                    buffer.push_back('\n');
                    if (buffer.size() >= (1u << 20u))
                    {
                        out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                        buffer.clear();
                    }
                }
            }
            out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            if (!out)
                fail("standalone snarl output");
        };
        {
            bubblefinder::stats::QueryEndpointOutputScope endpoint_output(
                output_path, "structural-spqr-snarls",
                "final-tsv-rendering-lazy-name-topology-binding-atomic-private-output-close",
                false);
            if (output_path.empty())
                write(std::cout);
            else
                atomic_output::write_stream(output_path, "native mapped SPQR snarls", write);
        }
        std::cerr
            << "[snarls-spqr] source="
            << (query_materializes_wide(mapped) ? "BFWSPQR+BLOCKCUT" : "SPQRVIEW+TOPOLOGY")
            << " persisted_bubble_sections_read=0 spqr_builds=0 snapshot_reconstructions=0 skeleton_materializations="
            << (query_materializes_wide(mapped) ? "wide-query" : "0")
            << " traversal_plan_builds=" << (query_materializes_wide(mapped) ? "wide-query" : "0")
            << " legacy_auxiliary_builds=0 tree_nodes=" << tree_nodes << '\n';
        return count;
    }

    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_partition_index::MappedPartitionViews &mapped,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads)
    {
        namespace spi = spqr_partition_index;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path || threads == 0u)
            fail("standalone snarl paths/workers");
        const auto &outer = mapped.index();
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            return std::nullopt;
        if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto profile = outer.section_payload(*section);
            if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                return std::nullopt;
        }
        const auto *names_section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!names_section)
            fail("standalone snarl GLOBNAME");
        const auto names =
            spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*names_section));
        if (names.count() != outer.global_counts().nodes)
            fail("standalone snarl name count");
        if (spi::wide_query_detail::has_complete_components(outer))
        {
            return with_wide_query_source(mapped, names.trash_begin(),
                                          [&](const auto &source)
                                          {
                                              return query_structural_snarls(
                                                  source, GlobalNamesRef::borrow(names),
                                                  output_path, include_trivial, threads);
                                          });
        }
        if (const auto *blockcut = outer.find_unique_section(spi::block_cut_section_type))
        {
            const auto bytes = outer.section_payload(*blockcut);
            const auto manifest = spi::wide_query_detail::read(
                bytes, [&](std::istream &input)
                { return spi::BlockCutManifest::read(input, bytes.size); });
            if (std::any_of(manifest.blocks.begin(), manifest.blocks.end(), [](const auto &block)
                            { return (block.flags & spi::block_cut_wide_spqr_flag) != 0u; }))
            {
                return with_wide_query_source(mapped, names.trash_begin(),
                                              [&](const auto &source)
                                              {
                                                  return query_structural_snarls(
                                                      source, GlobalNamesRef::borrow(names),
                                                      output_path, include_trivial, threads);
                                              });
            }
        }
        return query_structural_snarls(mapped, GlobalNamesRef::borrow(names), output_path,
                                       include_trivial, threads);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_index::NativeStructuralReady &ready,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads)
    {
        if (!ready.valid() || threads == 0u)
            fail("native snarl owner/workers");
        return query_structural_snarls(NativeQuerySource{ready},
                                       GlobalNamesRef::borrow(ready.graph_names()), output_path,
                                       include_trivial, threads);
    }

    template <class Visit>
    static std::optional<std::uint64_t> query_structural_superbubbles(
        GlobalNamesRef global_names,
        const spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage *ranked_names,
        RankedSuperbubbleSink *ranked_sink, const std::string &output_path,
        bool include_trivial, const Visit &visit)
    {
        RawSuperbubbleSink raw_sink(include_trivial);
        spqr_topology::DirectedRawSuperbubbleSink &selected_sink =
            ranked_sink ? static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(*ranked_sink)
                        : static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(raw_sink);
        spqr_topology::DirectedRawSuperbubbleSink &sink = selected_sink;
        visit(sink);
        const auto count =
            ranked_sink != nullptr
                ? write_ranked_superbubble_pairs(std::move(ranked_sink->pairs), global_names,
                                                 ranked_names->view(), output_path)
                : write_raw_superbubble_pairs(std::move(raw_sink.pairs), global_names, output_path);
        return count;
    }

    static std::optional<std::uint64_t>
    try_reload_bound_spqr_superbubbles(const spqr_partition_index::MappedOuterV4Index &outer,
                                       const std::string &output_path,
                                       std::uint32_t threads, bool include_trivial)
    {
        struct Binding
        {
            const spqr_partition_index::MappedOuterV4Index &outer;
            spqr_partition_index::MappedGlobalNodeNamesView names;
        } bound{outer, {}};
        namespace split = spqr_partition_index::split_view;
        for (std::uint64_t shard = 0; shard != bound.outer.shard_count(); ++shard)
            if (!split::find_dir_spqr_section(bound.outer, shard))
                return std::nullopt;
        const auto *names =
            bound.outer.find_unique_section(spqr_partition_index::global_node_names_section_type);
        if (!names)
            fail("missing standalone GLOBNAME");
        bound.names = spqr_partition_index::MappedGlobalNodeNamesView::bind_shallow(
            bound.outer.section_payload(*names));
        if (bound.names.count() != bound.outer.global_counts().nodes)
            fail("standalone GLOBNAME count");
        using CanonicalNamesStorage =
            spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage;
        std::unique_ptr<CanonicalNamesStorage> ranked_names;
        std::unique_ptr<RankedSuperbubbleSink> ranked_sink;
        const auto global_names = GlobalNamesRef::borrow(bound.names);
        if (std::getenv("BF_LEGACY_SUPERBUBBLE_OUTPUT") == nullptr)
        {
            const auto *names_index = bound.outer.find_unique_section(
                spqr_partition_index::top_view::writer::canonical_names_section_type);
            if (names_index != nullptr)
            {
                const auto name_bytes = bound.outer.section_payload(*names);
                const auto fingerprint = bfcore::sha256_bytes(std::string_view(
                    reinterpret_cast<const char *>(name_bytes.data), name_bytes.size));
                const auto payload = bound.outer.section_payload(*names_index);
                ranked_names = std::make_unique<CanonicalNamesStorage>(
                    payload.data, payload.size, bound.names.count(), fingerprint);
                const bool all_numeric = !bound.names.has_stored_names() &&
                                         bound.names.trash_begin() == bound.names.count();
                ranked_sink = std::make_unique<RankedSuperbubbleSink>(
                    global_names, ranked_names->view(), all_numeric, include_trivial);
            }
        }
        return query_structural_superbubbles(
            global_names, ranked_names.get(), ranked_sink.get(), output_path, include_trivial,
            [&](spqr_topology::DirectedRawSuperbubbleSink &sink)
            {
                namespace topology = spqr_partition_index::topology_view;
                const auto bytes = bound.outer.mapped_bytes();
                std::vector<bool> seen(bound.outer.shard_count(), false);
                for (const auto &section : bound.outer.sections())
                {
                    if (section.descriptor.type != topology::topology_section_type)
                        continue;
                    const auto payload = bound.outer.section_payload(section);
                    const auto header_offset = spqr_partition_index::MappedOuterV4Index::read_u32(
                        payload, 12u, "TOPOLOGY preamble");
                    const auto shard = spqr_partition_index::MappedOuterV4Index::read_u64(
                        payload,
                        header_offset + offsetof(topology::TopologyViewHeaderDisk, shard_index),
                        "TOPOLOGY shard");
                    if (shard >= seen.size() || seen[shard])
                        fail("standalone TOPOLOGY shard");
                    seen[shard] = true;
                    const auto view = topology::MappedTopologyView::bind(
                        bytes.data, bytes.size, section.descriptor,
                        bound.outer.shard(shard).descriptor, shard);
                    namespace split = spqr_partition_index::split_view;
                    const auto directed = split::bind_dir_spqr_tree_for_shard(
                        bound.outer, shard, view, split::GraphProfile::oriented_bidirected);
                    spqr_topology::SuperbubbleWorkspace workspace;
                    for (std::uint64_t c = 0; c != directed.components().size; ++c)
                        spqr_topology::run_tree_only_split_superbubble_component(
                            directed, view, c, workspace, sink, threads);
                }
                if (std::find(seen.begin(), seen.end(), false) != seen.end())
                    fail("missing standalone TOPOLOGY");
            });
    }

    std::optional<std::uint64_t> try_reload_spqr_superbubbles(const std::string &path,
                                                              const std::string &output_path,
                                                              std::uint32_t threads,
                                                              bool include_trivial)
    {
        if (path == output_path)
            fail("superbubble input/output path");
        spqr_partition_index::MappedOuterV4Index outer(path);
        return try_reload_bound_spqr_superbubbles(outer, output_path, threads, include_trivial);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_partition_index::MappedPartitionViews &mapped,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial)
    {
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path)
            fail("superbubble input/output path");
        return try_reload_bound_spqr_superbubbles(mapped.index(), output_path, threads, include_trivial);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_index::NativeStructuralReady &ready,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial)
    {
        if (!ready.valid() || threads == 0u)
            fail("native superbubble owner/workers");
        if (!ready.certificate().include_directed)
            return std::nullopt;
        const auto &names = ready.graph_names();
        const auto global_names = GlobalNamesRef::borrow(names);
        const auto &canonical = ready.canonical_names();
        std::unique_ptr<RankedSuperbubbleSink> ranked_sink;
        if (std::getenv("BF_LEGACY_SUPERBUBBLE_OUTPUT") == nullptr)
        {
            const bool all_numeric =
                !names.has_stored_node_names() &&
                std::min(names.trash_node_begin, names.node_count()) == names.node_count();
            ranked_sink = std::make_unique<RankedSuperbubbleSink>(global_names, canonical.view(),
                                                                  all_numeric, include_trivial);
            std::cerr << "[superbubbles-spqr] source=native-DIRSPQR+TOPOLOGY "
                         "output=ranked persisted_bubble_sections_read=0\n";
        }
        return query_structural_superbubbles(
            global_names, &canonical, ranked_sink.get(), output_path, include_trivial,
            [&](spqr_topology::DirectedRawSuperbubbleSink &sink)
            {
                for (std::size_t shard = 0; shard < ready.shard_count(); ++shard)
                {
                    const auto &topology = ready.topology(shard);
                    const auto directed = ready.directed(shard);
                    spqr_topology::SuperbubbleWorkspace workspace;
                    for (std::uint64_t c = 0; c < directed.components().size; ++c)
                        spqr_topology::run_tree_only_split_superbubble_component(
                            directed, topology, c, workspace, sink, threads);
                }
            });
    }

}
