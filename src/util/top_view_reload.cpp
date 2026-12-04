// Answers a query on a saved .spqri index. It fills the top view from the stored SPQR trees and writes the
// bubbles from it.

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <ostream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "util/top_view.hpp"
#include "util/all_topology.hpp"
#include "util/minimality.hpp"
#include "util/spqr_partition_index.hpp"
#include "stats/requests.hpp"
#include "util/spqr_partition_strict_reload.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqri_builder.hpp"
#include "util/spqr64_index_reader.hpp"
#include "util/query64_owned_raw_orchestrator.hpp"
#include "io/graph_io.hpp"
#include "io/snarl_clique_cover.hpp"
#include "util/index_haplotypes.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/all_output.hpp"
#include "util/query_memory_profile.hpp"

// Reloads the saved bubble tables of a partitioned index and builds the minimal pairs
// (see --minimality) from them.
namespace haplobubble
{
    namespace
    {

        namespace tv = spqr_partition_index::top_view;
        namespace hp = spqr_partition_index::haplotype_postings;

        // Global state, so only one pair capture can run at a time
        struct PresenceCaptureState
        {
            PartitionPresencePairConsumer *consumer = nullptr;
            std::uint64_t delivered = 0u;
            bool completed = false;
        };
        PresenceCaptureState g_presence_capture;

        // Some fast paths skip rows, so they are off when the final rows are needed
        bool explicit_final_rows_requested() noexcept
        {
            return bubblefinder::stats::query_expanded_pairs ||
                   bubblefinder::stats::query_count_unique_pairs ||
                   g_presence_capture.consumer != nullptr;
        }

        struct ReloadPhaseTimer
        {
            void mark(const char *) const noexcept {}
        };

        [[noreturn]] void fail(const std::string &detail)
        {
            throw std::runtime_error("invalid partitioned TOPVIEW reload: " + detail);
        }

        void add(std::uint64_t &value, std::uint64_t increment, const char *detail)
        {
            if (increment > std::numeric_limits<std::uint64_t>::max() - value)
            {
                throw std::overflow_error(detail);
            }
            value += increment;
        }

        void validate_selection(CompactSelection selection)
        {
            if (selection != CompactSelection::All && selection != CompactSelection::Iso &&
                selection != CompactSelection::Allo && selection != CompactSelection::Haplo)
            {
                fail("selection");
            }
        }

        void append_escaped(std::string &output, std::string_view value)
        {
            if (value.empty())
                fail("empty canonical name");
            for (const char ch : value)
            {
                if (ch == 9)
                {
                    output.push_back(92);
                    output.push_back(116);
                }
                else if (ch == 10)
                {
                    output.push_back(92);
                    output.push_back(110);
                }
                else if (ch == 13)
                {
                    output.push_back(92);
                    output.push_back(114);
                }
                else if (ch == 92)
                {
                    output.push_back(92);
                    output.push_back(92);
                }
                else
                    output.push_back(ch);
            }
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

        bool rendered_less(const spqr_partition_index::BorrowedGlobalNodeName &left,
                           const spqr_partition_index::BorrowedGlobalNodeName &right)
        {
            std::array<char, 20> left_storage{};
            std::array<char, 20> right_storage{};
            return rendered_name(left, left_storage) < rendered_name(right, right_storage);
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

        struct ProfileWordsRef
        {
            const std::uint64_t *data = nullptr;
            std::uint64_t size = 0u;

            std::uint64_t at(std::uint64_t index) const
            {
                if (data == nullptr || index >= size)
                {
                    fail("profile word index");
                }
                return data[static_cast<std::size_t>(index)];
            }
        };

        class ProfileRef
        {
          public:
            static ProfileRef borrow(const hp::View &mapped,
                                     const std::vector<std::string> *haplotype_names = nullptr)
            {
                if (!mapped.valid())
                    fail("mapped haplotype postings view is not bound");
                ProfileRef result;
                result.mapped_ = &mapped;
                result.mapped_names_ = haplotype_names;
                return result;
            }

            static ProfileRef borrow(const hp::PreparedProfileView &direct)
            {
                if (!direct.valid())
                    fail("prepared haplotype postings view is not bound");
                ProfileRef result;
                result.direct_ = &direct;
                return result;
            }

            const hp::Counts &counts() const
            {
                if (mapped_ != nullptr)
                    return mapped_->counts();
                if (direct_ != nullptr)
                    return direct_->counts();
                fail("unbound profile source");
            }

            std::uint32_t profile_id(std::uint64_t graph_node) const
            {
                if (mapped_ != nullptr)
                    return mapped_->profile_id(graph_node);
                if (direct_ != nullptr)
                    return direct_->profile_id(graph_node);
                fail("unbound profile source");
            }

            ProfileWordsRef profile_words(std::uint32_t profile_id) const
            {
                if (mapped_ != nullptr)
                {
                    const auto words = mapped_->profile_words(profile_id);
                    return {words.data, words.size};
                }
                if (direct_ != nullptr)
                {
                    const auto words = direct_->profile_words(profile_id);
                    return {words.data, words.size};
                }
                fail("unbound profile source");
            }

            const std::vector<std::string> *haplotype_names() const noexcept
            {
                if (mapped_ != nullptr)
                    return mapped_names_;
                if (direct_ != nullptr)
                    return direct_->haplotype_names();
                return nullptr;
            }

          private:
            const hp::View *mapped_ = nullptr;
            const hp::PreparedProfileView *direct_ = nullptr;
            const std::vector<std::string> *mapped_names_ = nullptr;
        };

    }

    std::string endpoint_haplotypes_path(const std::string &tsv_path, bool directory_output)
    {
        if (tsv_path.empty())
            fail("empty TSV path for endpoint haplotypes");
        static constexpr std::string_view side_suffix = ".endpoint_haplotypes.tsv";
        const auto slash = tsv_path.find_last_of('/');
        const std::string directory =
            slash == std::string::npos ? std::string() : tsv_path.substr(0, slash + 1u);
        if (directory_output)
            return directory + "endpoint_haplotypes.tsv";
        const std::string base = tsv_path.substr(directory.size());
        constexpr std::string_view tsv = ".tsv";
        const std::string stem =
            base.size() > tsv.size() && base.compare(base.size() - tsv.size(), tsv.size(), tsv) == 0
                ? base.substr(0, base.size() - tsv.size())
                : base;
        long name_max = ::pathconf(directory.empty() ? "." : directory.c_str(), _PC_NAME_MAX);
        if (name_max <= 0)
            name_max = 255;
        if (stem.size() + side_suffix.size() <= static_cast<std::size_t>(name_max))
            return directory + stem + std::string(side_suffix);
        const std::string hash = bfcore::sha256_hex(base).substr(0, 16u);
        const std::size_t fixed = 1u + hash.size() + side_suffix.size(); // 41 chars
        if (static_cast<std::size_t>(name_max) < fixed)
            fail("directory name limit too small for endpoint_haplotypes.tsv");
        std::size_t keep = std::min(stem.size(), static_cast<std::size_t>(name_max) - fixed);
        while (keep != 0u && keep < stem.size() &&
               (static_cast<unsigned char>(stem[keep]) & 0xC0u) == 0x80u)
            --keep;
        const std::string path =
            directory + stem.substr(0, keep) + "." + hash + std::string(side_suffix);
        std::cerr << "[endpoint-haplotypes] side file name shortened to fit NAME_MAX=" << name_max
                  << ": " << path << '\n';
        return path;
    }

    namespace
    {

        // Haplotype names for endpoint_haplotypes.tsv, and empty if they don't match the index
        std::vector<std::string>
        mapped_haplotype_names(const spqr_partition_index::MappedOuterV4Index &outer,
                               const hp::View &postings)
        {
            namespace spi = spqr_partition_index;
            const auto *section = outer.find_unique_section(spi::global_haplotypes_section_type);
            if (section == nullptr)
                return {};
            const auto payload = outer.section_payload(*section);
            auto names = hp::globhaps_carrier_names(payload.data, payload.size,
                                                    postings.header().grouping_policy);
            if (names.size() != postings.counts().eligible_groups)
                return {};
            return names;
        }

        struct BoundTopViews
        {
            spqr_partition_index::MappedOuterV4Index outer;
            hp::View postings;
            spqr_partition_index::MappedGlobalNodeNamesView names;
            std::vector<tv::TopViewRef> views;
            std::uint64_t canonical_names = 0u;
        };

        BoundTopViews bind_top_views(const std::string &path)
        {
            BoundTopViews result;
            result.outer = spqr_partition_index::MappedOuterV4Index(path);
            if (!result.outer.valid() || result.outer.shard_count() == 0u ||
                result.outer.global_counts().nodes == 0u)
            {
                fail("empty outer-v4 index");
            }

            result.postings = hp::bind_unique(result.outer);
            if (!result.postings.valid() ||
                result.postings.counts().graph_nodes != result.outer.global_counts().nodes ||
                !result.postings.has_exact_payload_fingerprints() ||
                !result.postings.has_canonical_name_union() ||
                !result.postings.topology_validated())
            {
                fail("haplotype postings binding");
            }
            const auto *names_section = result.outer.find_unique_section(
                spqr_partition_index::global_node_names_section_type);
            if (names_section == nullptr)
                fail("missing GLOBNAME section");
            result.names = spqr_partition_index::MappedGlobalNodeNamesView::bind_shallow(
                result.outer.section_payload(*names_section));
            if (!result.names.valid() || result.names.count() != result.outer.global_counts().nodes)
            {
                fail("GLOBNAME binding");
            }

            const std::uint64_t shard_count = result.outer.shard_count();
            std::vector<const spqr_partition_index::MappedOuterV4Index::MappedSection *> sections(
                static_cast<std::size_t>(shard_count), nullptr);
            for (const auto &section : result.outer.sections())
            {
                if (section.descriptor.type != tv::top_view_section_type)
                    continue;
                const auto payload = result.outer.section_payload(section);
                const auto header = tv::peek_header({payload.data, payload.size});
                if (header.shard_index >= shard_count)
                {
                    fail("TOPVIEW shard index outside outer catalogue");
                }
                auto *&slot = sections[static_cast<std::size_t>(header.shard_index)];
                if (slot != nullptr)
                    fail("duplicate TOPVIEW section for shard");
                slot = &section;
                if (result.canonical_names == 0u)
                {
                    result.canonical_names = header.canonical_name_count;
                }
                else if (result.canonical_names != header.canonical_name_count)
                {
                    fail("mixed TOPVIEW canonical name domains");
                }
            }
            if (result.canonical_names == 0u ||
                result.canonical_names >
                    static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u)
            {
                fail("TOPVIEW canonical name count");
            }

            result.views.reserve(static_cast<std::size_t>(shard_count));
            for (std::uint64_t shard_index = 0u; shard_index != shard_count; ++shard_index)
            {
                const auto *section = sections[static_cast<std::size_t>(shard_index)];
                if (section == nullptr)
                {
                    fail("missing required TOPVIEW section for shard " +
                         std::to_string(shard_index) + "; rebuild the .spqri with TOPVIEW");
                }
                const auto &shard = result.outer.shard(shard_index);
                const auto payload = result.outer.section_payload(*section);
                tv::ExpectedBindings expected;
                expected.shard_index = shard_index;
                expected.shard_offset = shard.descriptor.offset;
                expected.shard_size = shard.descriptor.size;
                expected.global_node_count = result.outer.global_counts().nodes;
                expected.shard_node_count = shard.descriptor.counts.nodes;
                expected.canonical_name_count = result.canonical_names;
                expected.node_namespace_fingerprint = result.postings.header().globname_fingerprint;
                result.views.push_back(tv::TopViewRef::borrow(
                    tv::MappedTopView::bind({payload.data, payload.size}, expected)));
            }
            return result;
        }

        struct CachedProfile
        {
            static constexpr std::uint32_t uninitialized =
                std::numeric_limits<std::uint32_t>::max();
            std::uint32_t direct_id = uninitialized;
            std::uint32_t union_index = uninitialized;
        };

        class TopViewNamespace
        {
          public:
            TopViewNamespace(
                const std::vector<tv::TopViewRef> &views, GlobalNamesRef names, ProfileRef postings,
                PartitionTopViewMergeCertificate &certificate,
                const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                    *authority = nullptr,
                const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                    *minimum_names = nullptr)
                : minimum_names_(minimum_names), views_(views), names_(names), postings_(postings),
                  certificate_(certificate)
            {
                if (views_.empty())
                    fail("no TOPVIEW shards");
                canonical_names_ = views_.front().header().canonical_name_count;
                if (minimum_names_ && (minimum_names_->graph_nodes() != names_.count() ||
                                       minimum_names_->canonical_names() != names_.count() ||
                                       canonical_names_ != names_.count()))
                    fail("certified minimum needs an injective canonical namespace");
                if (minimum_names_)
                {
                    for (const auto &view : views_)
                    {
                        add(certificate_.atom_records, view.atoms().size,
                            "minimum atom count overflow");
                        add(certificate_.alias_raws, view.alias_raws().size,
                            "minimum alias count overflow");
                    }
                    certificate_.canonical_names = canonical_names_;
                    return;
                }
                if (!minimum_names_ && authority &&
                    authority->canonical_names() == names_.count() &&
                    authority->canonical_names() == canonical_names_ &&
                    !explicit_final_rows_requested())
                {
                    std::uint64_t occurrences = 0u;
                    bool singleton = true;
                    for (const auto &view : views_)
                    {
                        add(occurrences, view.atoms().size, "direct namespace atom count");
                        singleton = singleton && (view.header().capabilities &
                                                  tv::implicit_singleton_aliases_capability);
                    }
                    // Uses one u32 per name, so skip that big array when only a few names occur
                    if (singleton && occurrences >= canonical_names_ / 4u)
                    {
                        direct_authority_ = authority;
                        // Build the tables if needed, because the scans below read them
                        direct_authority_->materialize();
                        validate_direct_profiles();
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
                        if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
                            std::cerr << "[diagnostic-memory] direct_profile_namespace=1 names="
                                      << canonical_names_ << " atom_occurrences=" << occurrences
                                      << " profile_capacity_bytes="
                                      << direct_profiles_.capacity() * sizeof(direct_profiles_[0])
                                      << '\n';
#endif
                        return;
                    }
                }
                validate_and_merge_atoms();
                if (!minimum_names_ && !entries_.empty())
                    build_lookup();
            }

            std::uint64_t size() const noexcept { return canonical_names_; }

            std::string_view name(NameId id, std::array<char, 20> &storage) const
            {
                if (minimum_names_)
                    return rendered_name(names_.name(minimum_raw(id)), storage);
                if (direct_authority_)
                {
                    if (id >= direct_profiles_.size() || direct_profiles_[id] == tv::invalid_id)
                        fail("unreferenced direct canonical name");
                    return rendered_name(names_.name(direct_authority_->aliases(id).at(0u)),
                                         storage);
                }
                const ReferencedAtom &referenced = entry(id);
                const auto &atom = views_[referenced.shard].atoms().at(referenced.atom);
                const auto name = names_.name(atom.representative_global_raw);
                return rendered_name(name, storage);
            }

            void append_name(NameId id, std::string &output) const
            {
                std::array<char, 20> storage{};
                append_escaped(output, name(id, storage));
            }

            StrengthClass classify(NameId first, NameId second)
            {
                const CachedProfile left = profile(first);
                const CachedProfile right = profile(second);
                if (empty(left) || empty(right))
                    return StrengthClass::Unknown;
                if (equal(left, right))
                    return StrengthClass::Iso;
                return StrengthClass::Allo;
            }

            bool empty_profile(NameId id) { return empty(profile(id)); }

            void presence_counts(NameId first, NameId second, std::uint64_t &h_first,
                                 std::uint64_t &h_second, std::uint64_t &shared)
            {
                const CachedProfile left = profile(first);
                const CachedProfile right = profile(second);
                const bool left_empty = empty(left);
                const bool right_empty = empty(right);
                h_first = h_second = shared = 0u;
                const std::uint64_t words = postings_.counts().words_per_profile;
                for (std::uint64_t index = 0u; index != words; ++index)
                {
                    const std::uint64_t a = left_empty ? 0u : word(left, index);
                    const std::uint64_t b = right_empty ? 0u : word(right, index);
                    h_first += static_cast<std::uint64_t>(__builtin_popcountll(a));
                    h_second += static_cast<std::uint64_t>(__builtin_popcountll(b));
                    shared += static_cast<std::uint64_t>(__builtin_popcountll(a & b));
                }
            }

            bool same_profile(NameId first, NameId second)
            {
                return equal(profile(first), profile(second));
            }

            // One row per name, in sorted name order, with its haplotypes as sorted index ranges.
            // "all" means every haplotype, "-" means none. Returns the row count
            std::uint64_t write_endpoint_haplotypes(std::FILE *output,
                                                    const PartitionAllEndpointSet &endpoints,
                                                    std::uint64_t carriers)
            {
                if (endpoints.canonical_names() != canonical_names_)
                    fail("endpoint set namespace");
                const bool frozen = profiles_frozen_;
                profiles_frozen_ = false; // single threaded again
                const std::uint64_t words = postings_.counts().words_per_profile;
                std::string buffer, rendered;
                buffer.reserve(std::size_t{1} << 17u);
                CachedProfile last{};
                bool have_last = false;
                std::uint64_t rows = 0u;
                const auto render = [&](const CachedProfile &p)
                {
                    rendered.clear();
                    if (empty(p))
                    {
                        rendered = "-";
                        return;
                    }
                    std::uint64_t count = 0u;
                    for (std::uint64_t i = 0u; i != words; ++i)
                        count += static_cast<std::uint64_t>(__builtin_popcountll(word(p, i)));
                    if (count == carriers)
                    {
                        rendered = "all";
                        return;
                    }
                    std::uint64_t run_begin = 0u, run_end = 0u; // [begin, end)
                    bool open = false;
                    const auto close = [&]
                    {
                        if (!rendered.empty())
                            rendered.push_back(',');
                        rendered += std::to_string(run_begin);
                        if (run_end - run_begin > 1u)
                        {
                            rendered.push_back('-');
                            rendered += std::to_string(run_end - 1u);
                        }
                    };
                    for (std::uint64_t i = 0u; i != words; ++i)
                    {
                        std::uint64_t bits = word(p, i);
                        while (bits != 0u)
                        {
                            const std::uint64_t index =
                                i * 64u + static_cast<unsigned>(__builtin_ctzll(bits));
                            bits &= bits - 1u;
                            if (open && index == run_end)
                            {
                                ++run_end;
                                continue;
                            }
                            if (open)
                                close();
                            run_begin = index;
                            run_end = index + 1u;
                            open = true;
                        }
                    }
                    if (open)
                        close();
                };
                for (std::uint64_t w = 0u; w != endpoints.word_count(); ++w)
                {
                    std::uint64_t bits = endpoints.word(w);
                    while (bits != 0u)
                    {
                        const auto id = static_cast<NameId>(
                            w * 64u + static_cast<unsigned>(__builtin_ctzll(bits)));
                        bits &= bits - 1u;
                        const CachedProfile p = profile(id);
                        if (!have_last || p.direct_id != last.direct_id ||
                            p.union_index != last.union_index)
                        {
                            render(p);
                            last = p;
                            have_last = true;
                        }
                        append_name(id, buffer);
                        buffer.push_back('\t');
                        buffer += rendered;
                        buffer.push_back('\n');
                        ++rows;
                        if (buffer.size() >= (std::size_t{1} << 16u))
                        {
                            if (std::fwrite(buffer.data(), 1u, buffer.size(), output) !=
                                buffer.size())
                                fail("endpoint haplotypes write");
                            buffer.clear();
                        }
                    }
                }
                if (!buffer.empty() &&
                    std::fwrite(buffer.data(), 1u, buffer.size(), output) != buffer.size())
                    fail("endpoint haplotypes write");
                profiles_frozen_ = frozen;
                return rows;
            }

            void prepare_parallel_profiles()
            {
                if (direct_authority_)
                    return;
                if (profiles_frozen_)
                    return;
                // Do all lazy updates now, on this thread, and after this the workers only read
                for (auto &entry : entries_)
                {
                    auto &cached = entry.profile;
                    if (cached.direct_id == CachedProfile::uninitialized &&
                        cached.union_index == CachedProfile::uninitialized)
                    {
                        cached = build_profile(entry);
                        add(certificate_.profile_cache_misses, 1u,
                            "TOPVIEW profile cache count overflow");
                    }
                }
                profiles_frozen_ = true;
            }

            // Only used by the stats export, not by normal query output
            void visit_classified_vertices(
                const std::function<void(NameId, std::string_view, std::uint32_t)> &consume,
                const PreparedQueryProfileConsumer &consume_profile = {})
            {
                const auto width = postings_.counts().words_per_profile;
                std::vector<std::vector<std::uint64_t>> groups(
                    1, std::vector<std::uint64_t>(width, 0u));
                std::unordered_map<std::uint64_t, std::uint32_t> known;
                std::unordered_multimap<std::uint64_t, std::uint32_t> hashes;
                if (consume_profile)
                    consume_profile(0u, groups.front());
                const auto hash_words = [](const auto &words)
                {
                    std::uint64_t h = 1469598103934665603ull;
                    for (auto w : words)
                    {
                        h ^= w;
                        h *= 1099511628211ull;
                    }
                    return h;
                };
                hashes.emplace(hash_words(groups.front()), 0u);
                std::vector<std::uint64_t> scratch(width);
                for (const auto &e : entries_)
                {
                    const auto p = profile(e.rank);
                    const auto key = p.union_index != CachedProfile::uninitialized
                                         ? (std::uint64_t(p.union_index) << 1) | 1u
                                         : std::uint64_t(p.direct_id) << 1;
                    auto found = known.find(key);
                    std::uint32_t group = 0u;
                    if (found != known.end())
                        group = found->second;
                    else
                    {
                        for (std::uint64_t i = 0; i < width; ++i)
                            scratch[i] = word(p, i);
                        const auto h = hash_words(scratch);
                        const auto range = hashes.equal_range(h);
                        group = CachedProfile::uninitialized;
                        for (auto it = range.first; it != range.second; ++it)
                            if (groups[it->second] == scratch)
                            {
                                group = it->second;
                                break;
                            }
                        if (group == CachedProfile::uninitialized)
                        {
                            if (groups.size() >= CachedProfile::uninitialized)
                                fail("stats class group width");
                            group = static_cast<std::uint32_t>(groups.size());
                            groups.push_back(scratch);
                            hashes.emplace(h, group);
                            if (consume_profile)
                                consume_profile(group, groups.back());
                        }
                        known.emplace(key, group);
                    }
                    std::array<char, 20> storage{};
                    consume(e.rank, name(e.rank, storage), group);
                }
            }

          private:
            std::uint64_t minimum_raw(NameId rank) const
            {
                const auto aliases = minimum_names_->aliases(rank);
                if (aliases.size != 1u)
                    fail("certified minimum endpoint alias");
                return aliases.at(0u);
            }

            void validate_direct_profiles()
            {
                direct_profiles_.assign(canonical_names_, tv::invalid_id);
                for (const auto &view : views_)
                {
                    const auto atoms = view.atoms();
                    const auto aliases = view.alias_raws();
                    if (view.header().canonical_name_count != canonical_names_ ||
                        view.header().global_node_count != names_.count() ||
                        aliases.size != atoms.size)
                        fail("direct namespace binding");
                    if (atoms.empty() &&
                        (!view.pair_factors().empty() || !view.cliques().empty() ||
                         !view.clique_endpoints().empty() || !view.clique_exceptions().empty() ||
                         !view.oriented_relations().empty() || !view.oriented_rc_order().empty()))
                        fail("direct namespace empty structural payload");
                    if (atoms.authority && direct_authority_->borrows(atoms.authority))
                    {
                        // Check the data once, then fill each node's haplotype set once, even if a cut vertex repeats
                        if (!(view.header().capabilities &
                              tv::implicit_singleton_aliases_capability) ||
                            (atoms.size && !atoms.ranks) ||
                            aliases.query_authority != atoms.authority ||
                            aliases.query_ranks != atoms.ranks)
                            fail("virtual namespace authority binding");
                        for (std::uint64_t i = 0; i != atoms.size; ++i)
                        {
                            const auto rank = atoms.ranks[i];
                            if (rank >= canonical_names_ || (i && atoms.ranks[i - 1u] >= rank))
                                fail("virtual namespace rank order");
                            if (direct_profiles_[rank] != tv::invalid_id)
                                continue;
                            const auto atom = atoms.authority->query_singleton_atom(rank);
                            const auto id = postings_.profile_id(atom.representative_global_raw);
                            if (id == tv::invalid_id)
                                fail("direct profile sentinel");
                            direct_profiles_[rank] = id;
                            add(certificate_.profile_cache_misses, 1u, "direct profile count");
                        }
                    }
                    else
                        for (std::uint64_t i = 0; i != atoms.size; ++i)
                        {
                            const auto atom = atoms.at(i);
                            const auto rank = atom.canonical_name_rank;
                            if (rank >= canonical_names_)
                                fail("direct namespace rank bounds");
                            const auto span = direct_authority_->aliases(rank);
                            if (span.size != 1u || atom.representative_global_raw != span.at(0u) ||
                                direct_authority_->rank(span.at(0u)) != rank)
                                fail("direct namespace representative mismatch");
                            validate_atom(view, i, names_.name(span.at(0u)));
                            if (direct_profiles_[rank] == tv::invalid_id)
                            {
                                const auto id = postings_.profile_id(span.at(0u));
                                if (id == tv::invalid_id)
                                    fail("direct profile sentinel");
                                direct_profiles_[rank] = id;
                                add(certificate_.profile_cache_misses, 1u, "direct profile count");
                            }
                        }
                    add(certificate_.atom_records, atoms.size, "direct atom count");
                    add(certificate_.alias_raws, aliases.size, "direct alias count");
                }
                bool previous = false;
                spqr_partition_index::BorrowedGlobalNodeName previous_name;
                for (std::uint64_t rank = 0; rank != canonical_names_; ++rank)
                {
                    if (direct_profiles_[rank] == tv::invalid_id)
                        continue;
                    const auto current = names_.name(direct_authority_->aliases(rank).at(0u));
                    if (previous && !rendered_less(previous_name, current))
                        fail("direct referenced ranks are not lexical");
                    previous_name = current;
                    previous = true;
                }
                certificate_.canonical_names = canonical_names_;
                profiles_frozen_ = true;
            }

            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *direct_authority_ = nullptr;
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *minimum_names_ = nullptr;
            std::vector<std::uint32_t> direct_profiles_;
            struct ReferencedAtom
            {
                std::uint32_t rank = tv::invalid_id;
                std::uint32_t shard = tv::invalid_id;
                std::uint64_t atom = tv::invalid_u64;
                CachedProfile profile{};
            };

            void validate_atom(const tv::TopViewRef &view, std::uint64_t ordinal,
                               const spqr_partition_index::BorrowedGlobalNodeName &expected)
            {
                const auto atoms = view.atoms();
                const auto offsets = view.alias_offsets();
                const auto aliases = view.alias_raws();
                const auto &atom = atoms.at(ordinal);
                if (atom.reserved != 0u || atom.canonical_name_rank >= canonical_names_ ||
                    atom.representative_global_raw >= names_.count() ||
                    offsets.size != atoms.size + 1u || offsets.at(0u) != 0u ||
                    offsets.at(atoms.size) != aliases.size || ordinal + 1u >= offsets.size ||
                    (ordinal != 0u &&
                     atoms.at(ordinal - 1u).canonical_name_rank >= atom.canonical_name_rank))
                {
                    fail("TOPVIEW atom binding/order");
                }
                const std::uint64_t begin = offsets.at(ordinal);
                const std::uint64_t end = offsets.at(ordinal + 1u);
                if (begin >= end || end > aliases.size ||
                    aliases.at(begin) != atom.representative_global_raw)
                {
                    fail("TOPVIEW alias span");
                }
                for (std::uint64_t index = begin; index != end; ++index)
                {
                    const std::uint64_t raw = aliases.at(index);
                    if (raw >= names_.count() || names_.name(raw) != expected ||
                        (index != begin && aliases.at(index - 1u) >= raw))
                    {
                        fail("TOPVIEW alias namespace");
                    }
                }
            }

            bool same_alias_span(std::size_t first_shard, std::uint64_t first_atom,
                                 std::size_t second_shard, std::uint64_t second_atom) const
            {
                const auto first_offsets = views_[first_shard].alias_offsets();
                const auto first_aliases = views_[first_shard].alias_raws();
                const auto second_offsets = views_[second_shard].alias_offsets();
                const auto second_aliases = views_[second_shard].alias_raws();
                const std::uint64_t first_begin = first_offsets.at(first_atom);
                const std::uint64_t first_end = first_offsets.at(first_atom + 1u);
                const std::uint64_t second_begin = second_offsets.at(second_atom);
                const std::uint64_t second_end = second_offsets.at(second_atom + 1u);
                if (first_end - first_begin != second_end - second_begin)
                    return false;
                for (std::uint64_t offset = 0u; offset != first_end - first_begin; ++offset)
                {
                    if (first_aliases.at(first_begin + offset) !=
                        second_aliases.at(second_begin + offset))
                    {
                        return false;
                    }
                }
                return true;
            }

            void validate_and_merge_atoms()
            {
                std::uint64_t atom_upper_bound = 0u;
                for (const auto &view : views_)
                {
                    add(atom_upper_bound, view.atoms().size, "TOPVIEW atom reserve overflow");
                }
                atom_upper_bound = std::min(atom_upper_bound, canonical_names_);
                if (atom_upper_bound > entries_.max_size())
                {
                    fail("TOPVIEW referenced atom reserve size");
                }
                // Reserve once. Growing would keep two copies of a huge list in memory
                entries_.reserve(static_cast<std::size_t>(atom_upper_bound));
                std::vector<std::uint64_t> positions(views_.size(), 0u);
                // With many index parts, merge their sorted lists instead of scanning every part for each atom
                // Ties go to the lower part
                using AtomHead = std::pair<std::uint32_t, std::size_t>;
                const bool use_frontier = views_.size() > 4u;
                std::priority_queue<AtomHead, std::vector<AtomHead>, std::greater<AtomHead>> heads;
                if (use_frontier)
                {
                    for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                    {
                        const auto atoms = views_[shard].atoms();
                        if (!atoms.empty())
                            heads.emplace(atoms.at(0u).canonical_name_rank, shard);
                    }
                }
                bool have_previous = false;
                std::uint32_t previous_rank = 0u;
                spqr_partition_index::BorrowedGlobalNodeName previous_name;
                while (true)
                {
                    std::uint32_t rank = tv::invalid_id;
                    if (use_frontier)
                    {
                        if (!heads.empty())
                            rank = heads.top().first;
                    }
                    else
                    {
                        for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                        {
                            const auto atoms = views_[shard].atoms();
                            if (positions[shard] < atoms.size)
                            {
                                rank =
                                    std::min(rank, atoms.at(positions[shard]).canonical_name_rank);
                            }
                        }
                    }
                    if (rank == tv::invalid_id)
                        break;
                    if (have_previous && rank <= previous_rank)
                    {
                        fail("TOPVIEW atom rank merge order");
                    }

                    bool found = false;
                    std::size_t source_shard = 0u;
                    std::uint64_t source_atom = 0u;
                    spqr_partition_index::BorrowedGlobalNodeName canonical;
                    const auto consume_atom = [&](std::size_t shard)
                    {
                        const auto atoms = views_[shard].atoms();
                        if (positions[shard] == atoms.size ||
                            atoms.at(positions[shard]).canonical_name_rank != rank)
                        {
                            return;
                        }
                        const std::uint64_t atom_ordinal = positions[shard];
                        const auto &atom = atoms.at(atom_ordinal);
                        const auto candidate = names_.name(atom.representative_global_raw);
                        if (!found)
                        {
                            canonical = candidate;
                            source_shard = shard;
                            source_atom = atom_ordinal;
                            found = true;
                        }
                        else if (candidate != canonical ||
                                 !same_alias_span(source_shard, source_atom, shard, atom_ordinal))
                        {
                            fail("TOPVIEW canonical atom differs across shards");
                        }
                        validate_atom(views_[shard], atom_ordinal, canonical);
                        ++positions[shard];
                        add(certificate_.atom_records, 1u, "TOPVIEW atom count overflow");
                    };
                    if (use_frontier)
                    {
                        do
                        {
                            const std::size_t shard = heads.top().second;
                            heads.pop();
                            consume_atom(shard);
                            const auto atoms = views_[shard].atoms();
                            if (positions[shard] != atoms.size)
                            {
                                const auto next_rank =
                                    atoms.at(positions[shard]).canonical_name_rank;
                                if (next_rank <= rank)
                                    fail("TOPVIEW atom rank merge order");
                                heads.emplace(next_rank, shard);
                            }
                        } while (!heads.empty() && heads.top().first == rank);
                    }
                    else
                    {
                        for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                            consume_atom(shard);
                    }
                    if (!found || (have_previous && !rendered_less(previous_name, canonical)))
                    {
                        fail("TOPVIEW referenced atom ranks are not lexical");
                    }
                    if (source_shard >= static_cast<std::size_t>(tv::invalid_id) ||
                        entries_.size() >= static_cast<std::size_t>(tv::invalid_id))
                    {
                        fail("TOPVIEW referenced atom index width");
                    }
                    entries_.push_back(
                        {rank, static_cast<std::uint32_t>(source_shard), source_atom, {}});
                    previous_rank = rank;
                    previous_name = canonical;
                    have_previous = true;
                }
                for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                {
                    if (positions[shard] != views_[shard].atoms().size)
                    {
                        fail("TOPVIEW atom rank merge did not finish");
                    }
                    const auto atoms = views_[shard].atoms();
                    const auto offsets = views_[shard].alias_offsets();
                    const auto aliases = views_[shard].alias_raws();
                    if (atoms.empty() && (offsets.size != 1u || offsets.at(0u) != 0u))
                    {
                        fail("TOPVIEW zero-atom alias offsets");
                    }
                    if (atoms.empty() &&
                        (!aliases.empty() || !views_[shard].pair_factors().empty() ||
                         !views_[shard].cliques().empty() ||
                         !views_[shard].clique_endpoints().empty() ||
                         !views_[shard].clique_exceptions().empty() ||
                         !views_[shard].oriented_relations().empty() ||
                         !views_[shard].oriented_rc_order().empty()))
                    {
                        fail("TOPVIEW zero-atom structural payload");
                    }
                    add(certificate_.alias_raws, aliases.size, "TOPVIEW alias count overflow");
                }
                certificate_.canonical_names = canonical_names_;
            }

            void build_lookup()
            {
                const bool dense = canonical_names_ <= entries_.size() * 2u;
                if (dense)
                {
                    if (canonical_names_ > lookup_.max_size())
                    {
                        fail("TOPVIEW dense lookup size");
                    }
                    lookup_.assign(static_cast<std::size_t>(canonical_names_), tv::invalid_id);
                    lookup_mask_ = 0u;
                    for (std::uint32_t index = 0u; index != entries_.size(); ++index)
                    {
                        lookup_[entries_[index].rank] = index;
                    }
                    return;
                }

                std::uint64_t wanted = entries_.size() + entries_.size() / 4u + 1u;
                std::uint64_t capacity = 2u;
                while (capacity < wanted)
                {
                    if (capacity > static_cast<std::uint64_t>(lookup_.max_size()) / 2u)
                    {
                        fail("TOPVIEW sparse lookup size");
                    }
                    capacity *= 2u;
                }
                lookup_.assign(static_cast<std::size_t>(capacity), tv::invalid_id);
                lookup_mask_ = capacity - 1u;
                for (std::uint32_t index = 0u; index != entries_.size(); ++index)
                {
                    std::uint64_t slot = hash_rank(entries_[index].rank) & lookup_mask_;
                    while (lookup_[slot] != tv::invalid_id)
                    {
                        slot = (slot + 1u) & lookup_mask_;
                    }
                    lookup_[slot] = index;
                }
            }

            static std::uint64_t hash_rank(std::uint32_t rank) noexcept
            {
                return static_cast<std::uint64_t>(rank) * 11400714819323198485ull;
            }

            std::uint32_t entry_index(std::uint32_t rank) const
            {
                if (entries_.empty())
                    fail("TOPVIEW zero-atom namespace lookup");
                if (rank >= canonical_names_)
                    fail("name rank outside namespace");
                if (lookup_mask_ == 0u)
                {
                    const std::uint32_t index = lookup_.at(rank);
                    if (index == tv::invalid_id)
                        fail("unreferenced canonical name rank");
                    return index;
                }
                std::uint64_t slot = hash_rank(rank) & lookup_mask_;
                for (std::uint64_t probes = 0u; probes != lookup_.size(); ++probes)
                {
                    const std::uint32_t index = lookup_[slot];
                    if (index == tv::invalid_id)
                        break;
                    if (entries_[index].rank == rank)
                        return index;
                    slot = (slot + 1u) & lookup_mask_;
                }
                fail("unreferenced canonical name rank");
            }

            const ReferencedAtom &entry(std::uint32_t rank) const
            {
                return entries_.at(entry_index(rank));
            }

            CachedProfile build_profile(const ReferencedAtom &source)
            {
                const auto &view = views_[source.shard];
                const auto offsets = view.alias_offsets();
                const auto aliases = view.alias_raws();
                const std::uint64_t begin = offsets.at(source.atom);
                const std::uint64_t end = offsets.at(source.atom + 1u);
                if (begin == end)
                    fail("canonical atom has no aliases");

                const std::uint32_t first_id = postings_.profile_id(aliases.at(begin));
                const std::uint64_t words = postings_.counts().words_per_profile;
                std::vector<std::uint64_t> merged;
                bool union_started = false;
                for (std::uint64_t index = begin + 1u; index != end; ++index)
                {
                    const std::uint32_t id = postings_.profile_id(aliases.at(index));
                    if (!union_started && id == first_id)
                        continue;
                    if (!union_started)
                    {
                        if (words > static_cast<std::uint64_t>(merged.max_size()))
                        {
                            fail("haplotype postings union word count");
                        }
                        merged.assign(static_cast<std::size_t>(words), 0u);
                        const auto first = postings_.profile_words(first_id);
                        if (first.size != words)
                            fail("haplotype postings profile width");
                        for (std::uint64_t word = 0u; word != words; ++word)
                        {
                            merged[static_cast<std::size_t>(word)] = first.at(word);
                        }
                        union_started = true;
                    }
                    const auto profile = postings_.profile_words(id);
                    if (profile.size != words)
                        fail("haplotype postings profile width");
                    for (std::uint64_t word = 0u; word != words; ++word)
                    {
                        merged[static_cast<std::size_t>(word)] |= profile.at(word);
                    }
                }

                CachedProfile result;
                if (!union_started)
                {
                    result.direct_id = first_id;
                    return result;
                }
                if (union_profiles_.size() >=
                    static_cast<std::size_t>(CachedProfile::uninitialized))
                {
                    fail("too many TOPVIEW union profiles");
                }
                result.direct_id = CachedProfile::uninitialized;
                result.union_index = static_cast<std::uint32_t>(union_profiles_.size());
                union_profiles_.push_back(std::move(merged));
                add(certificate_.union_profiles, 1u, "TOPVIEW union profile count overflow");
                return result;
            }

            CachedProfile profile(std::uint32_t rank)
            {
                if (minimum_names_)
                {
                    CachedProfile result;
                    result.direct_id = postings_.profile_id(minimum_raw(rank));
                    return result;
                }
                if (direct_authority_)
                {
                    if (rank >= direct_profiles_.size() || direct_profiles_[rank] == tv::invalid_id)
                        fail("unreferenced direct profile");
                    CachedProfile result;
                    result.direct_id = direct_profiles_[rank];
                    return result;
                }
                ReferencedAtom &referenced = entries_.at(entry_index(rank));
                CachedProfile &cached = referenced.profile;
                if (cached.direct_id == CachedProfile::uninitialized &&
                    cached.union_index == CachedProfile::uninitialized)
                {
                    if (profiles_frozen_)
                        fail("unprepared profile in parallel factor output");
                    cached = build_profile(referenced);
                    add(certificate_.profile_cache_misses, 1u,
                        "TOPVIEW profile cache count overflow");
                }
                return cached;
            }

            bool empty(const CachedProfile &profile) const
            {
                if (profile.union_index != CachedProfile::uninitialized)
                {
                    const auto &words = union_profiles_.at(profile.union_index);
                    return std::all_of(words.begin(), words.end(),
                                       [](std::uint64_t word) { return word == 0u; });
                }
                return profile.direct_id == 0u;
            }

            std::uint64_t word(const CachedProfile &profile, std::uint64_t index) const
            {
                if (profile.union_index != CachedProfile::uninitialized)
                {
                    return union_profiles_.at(profile.union_index)
                        .at(static_cast<std::size_t>(index));
                }
                return postings_.profile_words(profile.direct_id).at(index);
            }

            bool equal(const CachedProfile &left, const CachedProfile &right) const
            {
                if (left.union_index == CachedProfile::uninitialized &&
                    right.union_index == CachedProfile::uninitialized)
                {
                    return left.direct_id == right.direct_id;
                }
                const std::uint64_t words = postings_.counts().words_per_profile;
                for (std::uint64_t index = 0u; index != words; ++index)
                {
                    if (word(left, index) != word(right, index))
                        return false;
                }
                return true;
            }

            const std::vector<tv::TopViewRef> &views_;
            GlobalNamesRef names_;
            ProfileRef postings_;
            PartitionTopViewMergeCertificate &certificate_;
            std::uint64_t canonical_names_ = 0u;
            std::vector<ReferencedAtom> entries_;
            std::vector<std::uint32_t> lookup_;
            std::uint64_t lookup_mask_ = 0u;
            std::vector<std::vector<std::uint64_t>> union_profiles_;
            bool profiles_frozen_ = false;
        };

        struct StructuralRow
        {
            PartitionAllOrientedKey key{};
            std::uint8_t topology_mask = 0u;
            std::uint8_t nontrivial_mask = 0u;
            // Only for signed `all` output. 0 means no sign ('.'), else a row code. Always 0 without the option
            std::uint8_t signs = 0u;
        };

        inline bool row_less(const StructuralRow &left, const StructuralRow &right) noexcept
        {
            return left.key < right.key || (left.key == right.key && left.signs < right.signs);
        }

        inline bool same_row_key(const StructuralRow &left, const StructuralRow &right) noexcept
        {
            return left.key == right.key && left.signs == right.signs;
        }

        constexpr std::uint8_t signed_predicates = static_cast<std::uint8_t>(
            tv::predicate_snarl | tv::predicate_superbubble | tv::predicate_ultrabubble);

        // Set once per query before output threads start, then read only
        struct SignedRenderState
        {
            bool on = false;
            bool include_trivial = false;
            bool derive_superbubble_mirrors = false;
        };
        SignedRenderState g_signed_render;

        constexpr std::uint8_t sign_plus = 0u, sign_minus = 1u, sign_dot = 2u;
        const std::vector<std::uint8_t> k_no_signs;
        inline std::uint8_t first_sign_of(std::uint8_t code) noexcept
        {
            return code == 0u                                ? sign_dot
                   : signed_endpoints::row_first_minus(code) ? sign_minus
                                                             : sign_plus;
        }
        inline std::uint8_t second_sign_of(std::uint8_t code) noexcept
        {
            return code == 0u                                 ? sign_dot
                   : signed_endpoints::row_second_minus(code) ? sign_minus
                                                              : sign_plus;
        }

        // For signed `all` output. One oriented relation as two node sides, sorted within each index part
        struct SignedRelationRow
        {
            NameId first = 0u;
            NameId second = 0u;
            std::uint8_t signs = 0u;
            std::uint8_t topology = 0u;
            std::uint8_t nontrivial = 0u;
            std::uint8_t reserved = 0u;
        };
        static_assert(sizeof(SignedRelationRow) == 12u, "signed relation rows stay compact");
        using SignedRelationTable = std::vector<std::vector<SignedRelationRow>>;
        const SignedRelationTable *g_signed_relations = nullptr;

        std::uint64_t oriented_row_count(const tv::TopViewRef &view, std::size_t shard)
        {
            return g_signed_relations ? (*g_signed_relations).at(shard).size()
                                      : view.oriented_relations().size;
        }

        NameId oriented_row_first(const tv::TopViewRef &view, std::size_t shard,
                                  std::uint64_t index)
        {
            return g_signed_relations
                       ? (*g_signed_relations)[shard].at(static_cast<std::size_t>(index)).first
                       : view.endpoint_rank(view.oriented_relations().at(index).first_atom);
        }

        using InputRange = std::pair<std::uint64_t, std::uint64_t>;

        void require_bare_facts(const std::vector<tv::TopViewRef> &views, const char *consumer)
        {
            for (const auto &view : views)
                if (view.signed_endpoints())
                    fail(std::string(consumer) +
                         ": sided TOPVIEW factors (build them under BareFactScope)");
        }

        // A signed clique seen without signs. Pairs excluded for every side combo become exceptions
        struct ProjectedClique
        {
            std::vector<NameId> ranks;
            std::vector<tv::CliqueExceptionRecord> exceptions;
        };

        ProjectedClique project_signed_clique(const tv::TopViewRef &view,
                                              const tv::CliqueFactorRecord &clique)
        {
            ProjectedClique result;
            const auto endpoints = view.clique_endpoints();
            const auto exceptions = view.clique_exceptions();
            std::vector<std::uint32_t> group_of(clique.endpoints_count), group_size;
            for (std::uint32_t i = 0u; i != clique.endpoints_count; ++i)
            {
                const NameId r = view.endpoint_rank(endpoints.at(clique.endpoints_begin + i));
                if (result.ranks.empty() || result.ranks.back() != r)
                {
                    if (!result.ranks.empty() && result.ranks.back() > r)
                        fail("signed clique endpoint order");
                    result.ranks.push_back(r);
                    group_size.push_back(0u);
                }
                group_of[i] = static_cast<std::uint32_t>(result.ranks.size() - 1u);
                ++group_size.back();
            }
            if (result.ranks.size() < 2u)
                fail("signed clique has fewer than two names");
            struct Bucket
            {
                std::uint32_t a, b, count;
                std::uint8_t topology, nontrivial;
            };
            std::vector<Bucket> buckets;
            for (std::uint32_t k = 0u; k != clique.exceptions_count; ++k)
            {
                const auto e = exceptions.at(clique.exceptions_begin + k);
                if (e.first_index >= clique.endpoints_count ||
                    e.second_index >= clique.endpoints_count)
                    fail("signed clique exception index");
                const auto a = group_of[e.first_index], b = group_of[e.second_index];
                if (a >= b)
                    fail("signed clique exception on one name");
                const auto t = e.topology_override == tv::topology_mask_inherit
                                   ? clique.topology_mask
                                   : e.topology_override;
                buckets.push_back({a, b, 1u, t, e.nontrivial_mask});
            }
            std::sort(buckets.begin(), buckets.end(), [](const Bucket &x, const Bucket &y)
                      { return std::tie(x.a, x.b) < std::tie(y.a, y.b); });
            for (std::size_t i = 0u; i != buckets.size();)
            {
                Bucket merged = buckets[i++];
                while (i != buckets.size() && buckets[i].a == merged.a && buckets[i].b == merged.b)
                {
                    merged.count += 1u;
                    merged.topology |= buckets[i].topology;
                    merged.nontrivial |= buckets[i].nontrivial;
                    ++i;
                }
                if (merged.count != group_size[merged.a] * group_size[merged.b])
                    continue;
                if (merged.topology == clique.topology_mask &&
                    merged.nontrivial == clique.nontrivial_mask)
                    continue;
                tv::CliqueExceptionRecord e{};
                e.first_index = merged.a;
                e.second_index = merged.b;
                e.topology_override = merged.topology == clique.topology_mask
                                          ? tv::topology_mask_inherit
                                          : merged.topology;
                e.nontrivial_mask = merged.nontrivial;
                result.exceptions.push_back(e);
            }
            return result;
        }

        class BaseFactorCursor
        {
          public:
            enum class Kind : std::uint8_t
            {
                pairs,
                clique,
                small
            };

            static BaseFactorCursor pairs(const tv::TopViewRef &view, std::uint64_t begin = 0u,
                                          std::uint64_t end = tv::invalid_u64)
            {
                BaseFactorCursor result(view, Kind::pairs);
                if (end == tv::invalid_u64)
                    end = view.pair_factors().size;
                if (begin > end || end > view.pair_factors().size)
                    fail("pair cursor range");
                result.bind_sides();
                result.pair_index_ = begin;
                result.pair_end_ = end;
                result.seek_pair();
                if (begin && begin < end)
                {
                    const auto first = result.current_.key;
                    --result.pair_index_;
                    result.pair_sub_ = 0u;
                    result.seek_pair();
                    if (!(result.current_.key < first))
                        fail("pair order at range boundary");
                    ++result.pair_index_;
                    result.pair_sub_ = 0u;
                    result.seek_pair();
                }
                return result;
            }

            static BaseFactorCursor clique(const tv::TopViewRef &view, std::uint64_t clique_index)
            {
                BaseFactorCursor result(view, Kind::clique);
                result.bind_sides();
                result.clique_index_ = clique_index;
                result.prepare_clique();
                if (result.signed_clique_)
                    result.seek_signed_clique_pair();
                else if (result.port_signed_)
                    result.seek_port_pair();
                else if (result.projected_clique_)
                    result.seek_projected_pair();
                else
                    result.seek_clique_pair();
                return result;
            }

            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("base factor cursor at end");
                return current_;
            }

            void advance()
            {
                if (empty_)
                    fail("base factor cursor at end");
                const auto previous = current_;
                if (kind_ == Kind::pairs)
                {
                    if (signed_)
                        ++pair_sub_;
                    else
                        ++pair_index_;
                    seek_pair();
                }
                else if (kind_ == Kind::clique)
                {
                    if (signed_clique_)
                    {
                        advance_signed_combination();
                        seek_signed_clique_pair();
                    }
                    else if (port_signed_)
                    {
                        ++port_slot_;
                        seek_port_pair();
                    }
                    else if (projected_clique_)
                    {
                        advance_projected();
                        seek_projected_pair();
                    }
                    else
                    {
                        advance_combination();
                        seek_clique_pair();
                    }
                }
                else
                {
                    ++small_pair_;
                    seek_small_pair();
                }
                if (!empty_ && !row_less(previous, current_))
                {
                    fail("TOPVIEW factor cursor is not strictly ordered");
                }
            }

            static BaseFactorCursor small(const tv::TopViewRef &view, std::uint64_t index)
            {
                BaseFactorCursor result(view, Kind::small);
                result.small_ = view.query_small_s3().at(index);
                result.seek_small_pair();
                return result;
            }

          private:
            BaseFactorCursor(const tv::TopViewRef &view, Kind kind) : view_(&view), kind_(kind) {}

            static NameId rank(const tv::TopViewRef &view, std::uint32_t atom)
            {
                return view.endpoint_rank(atom);
            }

            // Entries always have sides. The TSV writer uses them, and other readers get an unsigned view
            // with the sides dropped and the classes of a pair ORed together
            void bind_sides()
            {
                sided_view_ = view_->signed_endpoints();
                signed_ = sided_view_ && g_signed_render.on;
                project_ = sided_view_ && !g_signed_render.on;
            }

            void advance_projected()
            {
                ++second_index_;
                if (second_index_ == projected_.ranks.size())
                {
                    ++first_index_;
                    second_index_ = first_index_ + 1u;
                }
            }

            void seek_projected_pair()
            {
                const auto &ranks = projected_.ranks;
                const auto &exceptions = projected_.exceptions;
                while (first_index_ + 1u < ranks.size())
                {
                    std::uint8_t topology = clique_.topology_mask;
                    std::uint8_t nontrivial = clique_.nontrivial_mask;
                    if (exception_index_ < exceptions.size() &&
                        exceptions[exception_index_].first_index == first_index_ &&
                        exceptions[exception_index_].second_index == second_index_)
                    {
                        const auto &exception = exceptions[exception_index_++];
                        topology = exception.topology_override == tv::topology_mask_inherit
                                       ? clique_.topology_mask
                                       : exception.topology_override;
                        nontrivial = exception.nontrivial_mask;
                    }
                    if (topology != 0u)
                    {
                        current_ = {{ranks[first_index_], ranks[second_index_], false, false},
                                    topology,
                                    nontrivial};
                        empty_ = false;
                        return;
                    }
                    advance_projected();
                }
                if (exception_index_ != exceptions.size())
                    fail("unconsumed projected clique exception");
                empty_ = true;
            }

            void seek_pair()
            {
                const auto pairs = view_->pair_factors();
                for (;;)
                {
                    if (pair_index_ == pair_end_)
                    {
                        empty_ = true;
                        return;
                    }
                    if (signed_ && pair_sub_ != 0u && decoded_pair_ == pair_index_)
                    {
                        if (emit_pair_slot())
                            return;
                        pair_sub_ = 0u;
                        ++pair_index_;
                        continue;
                    }
                    const auto &pair = pairs.at(pair_index_);
                    if ((sided_view_ ? (pair.flags & ~signed_endpoints::pair_flags_mask) != 0u
                                     : pair.flags != 0u) ||
                        pair.reserved != 0u ||
                        !tv::valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                        (pair.topology_mask & (tv::predicate_two_sep | tv::predicate_snarl)) == 0u)
                    {
                        fail("TOPVIEW pair factor");
                    }
                    const NameId first = rank(*view_, pair.first_atom);
                    const NameId second = rank(*view_, pair.second_atom);
                    if (first >= second)
                        fail("TOPVIEW pair factor key");
                    if (!signed_)
                    {
                        current_ = {{first, second, false, false},
                                    pair.topology_mask,
                                    pair.nontrivial_mask};
                        empty_ = false;
                        return;
                    }
                    const unsigned present = pair.flags & 15u,
                                   nontrivial = (pair.flags >> 4u) & 15u;
                    const unsigned two_sep =
                        (pair.flags >> signed_endpoints::pair_two_sep_shift) & 15u;
                    const bool snarl = (pair.topology_mask & tv::predicate_snarl) != 0u;
                    const bool has_two_sep = (pair.topology_mask & tv::predicate_two_sep) != 0u;
                    if ((present != 0u) != snarl || (nontrivial & ~present) != 0u ||
                        (nontrivial != 0u) !=
                            ((pair.nontrivial_mask & tv::predicate_snarl) != 0u) ||
                        (two_sep != 0u && !has_two_sep))
                        fail("signed endpoints: pair factor without its sides");
                    decoded_pair_ = pair_index_;
                    decoded_ = {first,
                                second,
                                pair.topology_mask,
                                pair.nontrivial_mask,
                                static_cast<std::uint8_t>(present),
                                static_cast<std::uint8_t>(nontrivial),
                                static_cast<std::uint8_t>(two_sep)};
                    if (emit_pair_slot())
                        return;
                    pair_sub_ = 0u;
                    ++pair_index_;
                }
            }

            // Writes one row per side combination. Returns false when the pair has none left
            bool emit_pair_slot()
            {
                const auto &d = decoded_;
                const auto two_sep_nontrivial =
                    static_cast<std::uint8_t>(d.nontrivial_mask & tv::predicate_two_sep);
                for (; pair_sub_ < 5u; ++pair_sub_)
                {
                    if (pair_sub_ == 0u)
                    {
                        // Classes without sides are all except snarl, ultrabubble and superbubble
                        // Separation pairs count too when they have no sign combination
                        const auto sideless = static_cast<std::uint8_t>(
                            ~signed_predicates &
                            (d.two_sep ? static_cast<std::uint8_t>(~tv::predicate_two_sep)
                                       : std::uint8_t{0xffu}));
                        const auto topology = static_cast<std::uint8_t>(d.topology_mask & sideless);
                        if (!topology)
                            continue;
                        current_ = {{d.first, d.second, false, false},
                                    topology,
                                    static_cast<std::uint8_t>(d.nontrivial_mask & sideless),
                                    0u};
                        empty_ = false;
                        return true;
                    }
                    const unsigned q = pair_sub_ - 1u, bit = 1u << q;
                    const auto topology =
                        static_cast<std::uint8_t>(((d.present & bit) ? tv::predicate_snarl : 0u) |
                                                  ((d.two_sep & bit) ? tv::predicate_two_sep : 0u));
                    if (!topology)
                        continue;
                    current_ = {{d.first, d.second, false, false},
                                topology,
                                static_cast<std::uint8_t>(
                                    ((d.nontrivial & bit) ? tv::predicate_snarl : 0u) |
                                    ((d.two_sep & bit) ? two_sep_nontrivial : 0u)),
                                signed_endpoints::row_code((q & 2u) != 0u, (q & 1u) != 0u)};
                    empty_ = false;
                    return true;
                }
                return false;
            }

            NameId signed_rank_at(std::uint32_t index) const
            {
                return rank(*view_, view_->clique_endpoints().at(clique_.endpoints_begin + index));
            }

            std::uint32_t signed_group_end(std::uint32_t begin) const
            {
                if (begin >= clique_.endpoints_count)
                    return begin;
                const auto r = signed_rank_at(begin);
                std::uint32_t end = begin + 1u;
                while (end < clique_.endpoints_count && signed_rank_at(end) == r)
                    ++end;
                return end;
            }

            // Pairs of two different names, sorted by (name rank, name rank, sign, sign)
            void advance_signed_combination()
            {
                if (++jj_ < gj_end_)
                    return;
                jj_ = gj_begin_;
                if (++ii_ < gi_end_)
                    return;
                gj_begin_ = gj_end_;
                gj_end_ = signed_group_end(gj_begin_);
                if (gj_begin_ == clique_.endpoints_count)
                {
                    gi_begin_ = gi_end_;
                    gi_end_ = signed_group_end(gi_begin_);
                    gj_begin_ = gi_end_;
                    gj_end_ = signed_group_end(gj_begin_);
                }
                ii_ = gi_begin_;
                jj_ = gj_begin_;
            }

            void seek_signed_clique_pair()
            {
                const auto exceptions = view_->clique_exceptions();
                const auto signs = view_->clique_endpoint_signs();
                while (gj_begin_ < clique_.endpoints_count)
                {
                    std::uint8_t topology = clique_.topology_mask;
                    std::uint8_t nontrivial = clique_.nontrivial_mask;
                    std::uint32_t lo = 0u, hi = clique_.exceptions_count;
                    while (lo < hi)
                    {
                        const auto mid = lo + (hi - lo) / 2u;
                        const auto e = exceptions.at(clique_.exceptions_begin + mid);
                        if (std::pair{e.first_index, e.second_index} < std::pair{ii_, jj_})
                            lo = mid + 1u;
                        else
                            hi = mid;
                    }
                    if (lo < clique_.exceptions_count)
                    {
                        const auto e = exceptions.at(clique_.exceptions_begin + lo);
                        if (e.first_index == ii_ && e.second_index == jj_)
                        {
                            topology = e.topology_override == tv::topology_mask_inherit
                                           ? clique_.topology_mask
                                           : e.topology_override;
                            nontrivial = e.nontrivial_mask;
                        }
                    }
                    if (topology != 0u)
                    {
                        if (!tv::valid_topology_masks(topology, nontrivial))
                            fail("TOPVIEW signed clique pair");
                        current_ = {{signed_rank_at(ii_), signed_rank_at(jj_), false, false},
                                    topology,
                                    nontrivial,
                                    signed_endpoints::row_code(
                                        signs.at(clique_.endpoints_begin + ii_) != 0u,
                                        signs.at(clique_.endpoints_begin + jj_) != 0u)};
                        empty_ = false;
                        return;
                    }
                    if (nontrivial != 0u)
                        fail("excluded clique pair is nontrivial");
                    advance_signed_combination();
                }
                empty_ = true;
            }

            // Walks a signed cycle clique and writes one row per side choice of each pair
            void seek_port_pair()
            {
                const auto endpoints = view_->clique_endpoints();
                const auto exceptions = view_->clique_exceptions();
                const auto ports = view_->clique_endpoint_signs();
                while (first_index_ + 1u < clique_.endpoints_count)
                {
                    std::uint8_t topology = clique_.topology_mask;
                    std::uint8_t nontrivial = clique_.nontrivial_mask;
                    bool side_only = false;
                    std::uint32_t lo = 0u, hi = clique_.exceptions_count;
                    while (lo < hi)
                    {
                        const auto mid = lo + (hi - lo) / 2u;
                        const auto e = exceptions.at(clique_.exceptions_begin + mid);
                        if (std::pair{e.first_index, e.second_index} <
                            std::pair{first_index_, second_index_})
                            lo = mid + 1u;
                        else
                            hi = mid;
                    }
                    if (lo < clique_.exceptions_count)
                    {
                        const auto e = exceptions.at(clique_.exceptions_begin + lo);
                        if (e.first_index == first_index_ && e.second_index == second_index_)
                        {
                            side_only = e.flags == tv::exception_side_only_flag;
                            topology = e.topology_override == tv::topology_mask_inherit
                                           ? clique_.topology_mask
                                           : e.topology_override;
                            nontrivial = e.nontrivial_mask;
                        }
                    }
                    if (topology != 0u && !side_only)
                    {
                        const auto combos = signed_endpoints::port_combos(
                            ports.at(clique_.endpoints_begin + first_index_),
                            ports.at(clique_.endpoints_begin + second_index_));
                        for (; port_slot_ < 5u; ++port_slot_)
                        {
                            if (port_slot_ == 0u ? combos != 0u
                                                 : !(combos & (1u << (port_slot_ - 1u))))
                                continue;
                            const NameId first =
                                rank(*view_, endpoints.at(clique_.endpoints_begin + first_index_));
                            const NameId second =
                                rank(*view_, endpoints.at(clique_.endpoints_begin + second_index_));
                            if (!tv::valid_topology_masks(topology, nontrivial) || first >= second)
                                fail("TOPVIEW port clique pair");
                            current_ = {{first, second, false, false},
                                        topology,
                                        nontrivial,
                                        static_cast<std::uint8_t>(port_slot_)};
                            empty_ = false;
                            return;
                        }
                    }
                    else if (topology == 0u && nontrivial != 0u)
                    {
                        fail("excluded clique pair is nontrivial");
                    }
                    port_slot_ = 0u;
                    advance_combination();
                }
                empty_ = true;
            }

            void seek_small_pair()
            {
                if (!(small_.ranks[0] < small_.ranks[1] && small_.ranks[1] < small_.ranks[2]))
                    fail("ALL minimum small factor endpoint order");
                for (; small_pair_ < 3u; ++small_pair_)
                {
                    const auto packed = small_.mask(small_pair_ + 1u);
                    const auto topology = static_cast<std::uint8_t>(packed & 15u);
                    const auto nontrivial = static_cast<std::uint8_t>(packed >> 4u);
                    if (!topology)
                    {
                        if (nontrivial)
                            fail("ALL minimum small factor masks");
                        continue;
                    }
                    if (!tv::valid_topology_masks(topology, nontrivial))
                        fail("ALL minimum small factor masks");
                    current_ = {{small_.ranks[small_pair_ == 2u ? 1u : 0u],
                                 small_.ranks[small_pair_ == 0u ? 1u : 2u], false, false},
                                topology,
                                nontrivial};
                    empty_ = false;
                    return;
                }
                empty_ = true;
            }

            void prepare_clique()
            {
                const auto cliques = view_->cliques();
                if (clique_index_ >= cliques.size)
                    fail("TOPVIEW clique cursor index");
                clique_ = cliques.at(clique_index_);
                const auto endpoints = view_->clique_endpoints();
                const auto exceptions = view_->clique_exceptions();
                const bool sided_clique =
                    sided_view_ && (clique_.flags & tv::clique_signed_endpoints_flag) != 0u;
                const bool port_clique =
                    sided_view_ && (clique_.flags & tv::clique_two_sep_ports_flag) != 0u;
                signed_clique_ = sided_clique && signed_;
                projected_clique_ = sided_clique && project_;
                port_signed_ = port_clique && signed_;
                port_slot_ = 0u;
                if (clique_.endpoints_count < 2u ||
                    (clique_.flags & ~(sided_view_ ? tv::clique_signed_endpoints_flag |
                                                         tv::clique_two_sep_ports_flag
                                                   : 0u)) != 0u ||
                    clique_.reserved != 0u || clique_.endpoints_begin > endpoints.size ||
                    clique_.endpoints_count > endpoints.size - clique_.endpoints_begin ||
                    clique_.exceptions_begin > exceptions.size ||
                    clique_.exceptions_count > exceptions.size - clique_.exceptions_begin ||
                    !tv::valid_topology_masks(clique_.topology_mask, clique_.nontrivial_mask) ||
                    (clique_.topology_mask & (tv::predicate_two_sep | tv::predicate_snarl)) == 0u)
                {
                    fail("TOPVIEW clique factor");
                }
                NameId previous = 0u;
                for (std::uint32_t index = 0u; index != clique_.endpoints_count; ++index)
                {
                    const NameId current =
                        rank(*view_, endpoints.at(clique_.endpoints_begin + index));
                    if (index != 0u && (sided_clique ? previous > current : previous >= current))
                    {
                        fail("TOPVIEW clique endpoint order");
                    }
                    previous = current;
                }
                tv::CliqueExceptionRecord previous_exception{};
                for (std::uint32_t index = 0u; index != clique_.exceptions_count; ++index)
                {
                    const auto &exception = exceptions.at(clique_.exceptions_begin + index);
                    const std::uint8_t effective =
                        exception.topology_override == tv::topology_mask_inherit
                            ? clique_.topology_mask
                            : exception.topology_override;
                    if (exception.first_index >= exception.second_index ||
                        exception.second_index >= clique_.endpoints_count ||
                        (exception.flags != 0u &&
                         !(port_clique && exception.flags == tv::exception_side_only_flag)) ||
                        (effective & static_cast<std::uint8_t>(~clique_.topology_mask)) != 0u ||
                        (exception.nontrivial_mask & static_cast<std::uint8_t>(~effective)) != 0u ||
                        (index != 0u &&
                         std::pair{previous_exception.first_index,
                                   previous_exception.second_index} >=
                             std::pair{exception.first_index, exception.second_index}))
                    {
                        fail("TOPVIEW clique exception");
                    }
                    previous_exception = exception;
                }
                first_index_ = 0u;
                second_index_ = 1u;
                exception_index_ = 0u;
                if (projected_clique_)
                    projected_ = project_signed_clique(*view_, clique_);
                if (signed_clique_)
                {
                    gi_begin_ = 0u;
                    gi_end_ = signed_group_end(0u);
                    gj_begin_ = gi_end_;
                    gj_end_ = signed_group_end(gj_begin_);
                    ii_ = gi_begin_;
                    jj_ = gj_begin_;
                }
            }

            void advance_combination()
            {
                ++second_index_;
                if (second_index_ == clique_.endpoints_count)
                {
                    ++first_index_;
                    second_index_ = first_index_ + 1u;
                }
            }

            void seek_clique_pair()
            {
                const auto endpoints = view_->clique_endpoints();
                const auto exceptions = view_->clique_exceptions();
                while (first_index_ + 1u < clique_.endpoints_count)
                {
                    std::uint8_t topology = clique_.topology_mask;
                    std::uint8_t nontrivial = clique_.nontrivial_mask;
                    if (exception_index_ < clique_.exceptions_count)
                    {
                        const auto &exception =
                            exceptions.at(clique_.exceptions_begin + exception_index_);
                        const auto current = std::pair{first_index_, second_index_};
                        const auto exception_key =
                            std::pair{exception.first_index, exception.second_index};
                        if (exception_key < current)
                        {
                            fail("TOPVIEW clique exception cursor");
                        }
                        if (exception_key == current)
                        {
                            topology = exception.topology_override == tv::topology_mask_inherit
                                           ? clique_.topology_mask
                                           : exception.topology_override;
                            nontrivial = exception.nontrivial_mask;
                            ++exception_index_;
                        }
                    }
                    const std::uint32_t first_atom =
                        endpoints.at(clique_.endpoints_begin + first_index_);
                    const std::uint32_t second_atom =
                        endpoints.at(clique_.endpoints_begin + second_index_);
                    const NameId first = rank(*view_, first_atom);
                    const NameId second = rank(*view_, second_atom);
                    if (topology != 0u)
                    {
                        if (!tv::valid_topology_masks(topology, nontrivial) ||
                            (topology & (tv::predicate_two_sep | tv::predicate_snarl)) == 0u ||
                            first >= second)
                        {
                            fail("TOPVIEW clique pair");
                        }
                        current_ = {{first, second, false, false}, topology, nontrivial};
                        empty_ = false;
                        return;
                    }
                    if (nontrivial != 0u)
                        fail("excluded clique pair is nontrivial");
                    advance_combination();
                }
                if (exception_index_ != clique_.exceptions_count)
                {
                    fail("unconsumed TOPVIEW clique exception");
                }
                empty_ = true;
            }

            const tv::TopViewRef *view_ = nullptr;
            Kind kind_ = Kind::pairs;
            std::uint64_t pair_index_ = 0u;
            std::uint64_t pair_end_ = 0u;
            std::uint64_t clique_index_ = 0u;
            tv::CliqueFactorRecord clique_{};
            std::uint32_t first_index_ = 0u;
            std::uint32_t second_index_ = 1u;
            std::uint32_t exception_index_ = 0u;
            StructuralRow current_{};
            bool empty_ = true;
            tv::QuerySmallS3Factor small_{};
            unsigned small_pair_ = 0u;
            // Only used for signed `all` output
            bool sided_view_ = false;
            bool signed_ = false;
            bool project_ = false;
            bool signed_clique_ = false;
            bool projected_clique_ = false;
            bool port_signed_ = false;
            std::uint32_t port_slot_ = 0u;
            ProjectedClique projected_;
            std::uint32_t pair_sub_ = 0u;
            struct DecodedPair
            {
                NameId first = 0u, second = 0u;
                std::uint8_t topology_mask = 0u, nontrivial_mask = 0u, present = 0u,
                             nontrivial = 0u, two_sep = 0u;
            } decoded_{};
            std::uint64_t decoded_pair_ = tv::invalid_u64;
            std::uint32_t gi_begin_ = 0u, gi_end_ = 0u, gj_begin_ = 0u, gj_end_ = 0u, ii_ = 0u,
                          jj_ = 0u;
        };

        PartitionAllOrientedKey clique_lower_bound(const tv::TopViewRef &view,
                                                   std::uint64_t clique_index)
        {
            const auto cliques = view.cliques();
            const auto endpoints = view.clique_endpoints();
            const auto atoms = view.atoms();
            if (clique_index >= cliques.size)
                fail("TOPVIEW clique frontier index");
            const auto &clique = cliques.at(clique_index);
            if (clique.endpoints_count < 2u || clique.endpoints_begin > endpoints.size ||
                clique.endpoints_count > endpoints.size - clique.endpoints_begin)
            {
                fail("TOPVIEW clique frontier span");
            }
            const std::uint32_t first_atom = endpoints.at(clique.endpoints_begin);
            const std::uint32_t second_atom = endpoints.at(clique.endpoints_begin + 1u);
            const NameId first = view.endpoint_rank(first_atom);
            const NameId second = view.endpoint_rank(second_atom);
            // Signed cliques may list both sides of the first node, so allow first == second
            const bool signed_clique =
                view.signed_endpoints() && (clique.flags & tv::clique_signed_endpoints_flag) != 0u;
            if (signed_clique ? first > second : first >= second)
                fail("TOPVIEW clique frontier key");
            return {first, second, false, false};
        }

        void count_base_catalogue(const tv::TopViewRef &view,
                                  PartitionTopViewMergeCertificate &certificate,
                                  bool include_cliques)
        {
            add(certificate.pair_factors, view.pair_factors().size, "TOPVIEW pair count overflow");
            add(certificate.clique_factors, view.cliques().size, "TOPVIEW clique count overflow");
            add(certificate.clique_endpoints, view.clique_endpoints().size,
                "TOPVIEW clique endpoint count overflow");
            add(certificate.clique_exceptions, view.clique_exceptions().size,
                "TOPVIEW clique exception count overflow");
            const auto small = view.query_small_s3();
            if (small.size && include_cliques)
                fail("query S3 requires factor-preserving rendering");
            add(certificate.clique_factors, small.size, "query S3 logical factors");
            add(certificate.clique_endpoints, small.size * 3u, "query S3 logical endpoints");
            for (std::uint64_t i = 0; i < small.size; ++i)
                add(certificate.clique_exceptions, small.at(i).exception_count(),
                    "query S3 logical exceptions");
        }

        class BaseStream
        {
          public:
            BaseStream(const std::vector<tv::TopViewRef> &views,
                       PartitionTopViewMergeCertificate &certificate,
                       bool include_plain_cliques = true, bool include_exception_cliques = true,
                       const std::vector<InputRange> *ranges = nullptr,
                       std::uint8_t topology_filter = tv::known_predicates)
                : views_(views), next_clique_(views.size(), 0u), certificate_(certificate),
                  include_plain_cliques_(include_plain_cliques),
                  include_exception_cliques_(include_exception_cliques),
                  topology_filter_(topology_filter)
            {
                if (ranges && (ranges->size() != views_.size() || include_plain_cliques_ ||
                               include_exception_cliques_))
                    fail("base stream range binding");
                for (std::size_t shard = 0u; shard < views_.size(); ++shard)
                {
                    const auto &view = views_[shard];
                    if (!ranges)
                        count_base_catalogue(
                            view, certificate_,
                            (include_plain_cliques_ || include_exception_cliques_) &&
                                topology_filter_ == tv::known_predicates);
                    else
                        next_clique_[shard] = view.cliques().size;
                    const auto range =
                        ranges ? ranges->at(shard) : InputRange{0u, view.pair_factors().size};
                    BaseFactorCursor cursor =
                        BaseFactorCursor::pairs(view, range.first, range.second);
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                    if (include_plain_cliques_ || include_exception_cliques_)
                        enqueue_next_clique(shard);
                    if ((include_plain_cliques_ || include_exception_cliques_) &&
                        topology_filter_ != tv::known_predicates)
                    {
                        for (std::uint64_t i = 0; i < view.query_small_s3().size; ++i)
                        {
                            if (!(view.query_small_s3().at(i).mask(0) & topology_filter_))
                                continue;
                            auto small = BaseFactorCursor::small(view, i);
                            if (!small.empty())
                                heap_.push(std::move(small));
                        }
                    }
                }
                update_peak();
                advance();
            }

            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("base stream at end");
                return current_;
            }

            void advance()
            {
                for (;;)
                {
                    admit_cliques();
                    if (heap_.empty())
                    {
                        empty_ = true;
                        return;
                    }
                    const StructuralRow first = heap_.top().value();
                    StructuralRow merged = first;
                    do
                    {
                        const StructuralRow occurrence = heap_.top().value();
                        merged.topology_mask = static_cast<std::uint8_t>(merged.topology_mask |
                                                                         occurrence.topology_mask);
                        merged.nontrivial_mask = static_cast<std::uint8_t>(
                            merged.nontrivial_mask | occurrence.nontrivial_mask);
                        add(certificate_.base_factor_occurrences, 1u,
                            "TOPVIEW base occurrence count overflow");
                        heap_.advance_top();
                        admit_cliques();
                    } while (!heap_.empty() && same_row_key(heap_.top().value(), first));
                    if (!tv::valid_topology_masks(merged.topology_mask, merged.nontrivial_mask) ||
                        (merged.topology_mask & (tv::predicate_two_sep | tv::predicate_snarl)) ==
                            0u)
                    {
                        fail("merged TOPVIEW base masks");
                    }
                    merged.topology_mask &= topology_filter_;
                    merged.nontrivial_mask &= topology_filter_;
                    if (!merged.topology_mask)
                        continue;
                    current_ = merged;
                    empty_ = false;
                    add(certificate_.base_unique_pairs, 1u, "TOPVIEW base unique count overflow");
                    return;
                }
            }

          private:
            struct CursorCompare
            {
                bool operator()(const BaseFactorCursor &left, const BaseFactorCursor &right) const
                {
                    return row_less(right.value(), left.value());
                }
            };

            // Heap of cursors, and the top one moves in place, so no cursor copy per row
            class CursorHeap
            {
              public:
                bool empty() const noexcept { return items_.empty(); }
                std::size_t size() const noexcept { return items_.size(); }
                const BaseFactorCursor &top() const { return items_.front(); }
                void push(BaseFactorCursor &&cursor)
                {
                    items_.push_back(std::move(cursor));
                    std::push_heap(items_.begin(), items_.end(), CursorCompare{});
                }
                void advance_top()
                {
                    std::pop_heap(items_.begin(), items_.end(), CursorCompare{});
                    BaseFactorCursor &cursor = items_.back();
                    cursor.advance();
                    if (cursor.empty())
                        items_.pop_back();
                    else
                        std::push_heap(items_.begin(), items_.end(), CursorCompare{});
                }

              private:
                std::vector<BaseFactorCursor> items_;
            };

            void update_peak()
            {
                certificate_.peak_factor_heap_entries =
                    std::max(certificate_.peak_factor_heap_entries,
                             static_cast<std::uint64_t>(heap_.size()));
            }

            bool should_admit_clique(std::size_t shard, std::uint64_t clique_index) const
            {
                const auto cliques = views_[shard].cliques();
                if (clique_index >= cliques.size)
                    return false;
                const auto &clique = cliques.at(clique_index);
                // Exceptions can only remove classes, so a skipped factor needs no pair cursor
                if (!(clique.topology_mask & topology_filter_))
                    return false;
                return clique.exceptions_count == 0u ? include_plain_cliques_
                                                     : include_exception_cliques_;
            }

            struct CliqueFrontier
            {
                std::size_t shard;
                PartitionAllOrientedKey key;
            };
            struct FrontierCompare
            {
                bool operator()(const CliqueFrontier &a, const CliqueFrontier &b) const
                {
                    if (a.key == b.key)
                        return a.shard > b.shard;
                    return b.key < a.key;
                }
            };

            void enqueue_next_clique(std::size_t shard)
            {
                const auto cliques = views_[shard].cliques();
                while (next_clique_[shard] != cliques.size &&
                       !should_admit_clique(shard, next_clique_[shard]))
                {
                    ++next_clique_[shard];
                }
                if (next_clique_[shard] != cliques.size)
                {
                    frontiers_.push(
                        {shard, clique_lower_bound(views_[shard], next_clique_[shard])});
                }
            }

            void admit_cliques()
            {
                // Cliques go to their own stream in this mode, so there is nothing to add here
                if (!include_plain_cliques_ && !include_exception_cliques_)
                    return;
                while (!frontiers_.empty())
                {
                    const auto pending = frontiers_.top();
                    const std::size_t shard = pending.shard;
                    const auto frontier = pending.key;
                    if (!heap_.empty() && heap_.top().value().key < frontier)
                        return;
                    frontiers_.pop();

                    const std::uint64_t clique_index = next_clique_[shard]++;
                    BaseFactorCursor cursor = BaseFactorCursor::clique(views_[shard], clique_index);
                    if (next_clique_[shard] < views_[shard].cliques().size)
                    {
                        const auto next = clique_lower_bound(views_[shard], next_clique_[shard]);
                        if (next < frontier)
                        {
                            fail("TOPVIEW clique frontier order");
                        }
                    }
                    enqueue_next_clique(shard);
                    if (!cursor.empty())
                        heap_.push(std::move(cursor));
                    update_peak();
                }
            }

            const std::vector<tv::TopViewRef> &views_;
            std::vector<std::uint64_t> next_clique_;
            PartitionTopViewMergeCertificate &certificate_;
            bool include_plain_cliques_ = true;
            bool include_exception_cliques_ = true;
            std::uint8_t topology_filter_ = tv::known_predicates;
            std::priority_queue<CliqueFrontier, std::vector<CliqueFrontier>, FrontierCompare>
                frontiers_;
            CursorHeap heap_;
            StructuralRow current_{};
            bool empty_ = true;
        };

        class OrientedStream
        {
          public:
            // For signed `all` output, signed_rows is used instead of the relations, and ranges index its rows
            OrientedStream(const std::vector<tv::TopViewRef> &views,
                           PartitionTopViewMergeCertificate &certificate,
                           const std::vector<InputRange> *ranges = nullptr,
                           std::uint8_t topology_filter = tv::known_predicates,
                           const SignedRelationTable *signed_rows = nullptr)
                : views_(views), positions_(views.size(), 0u), ends_(views.size()),
                  certificate_(certificate), heap_(Compare{this}),
                  topology_filter_(topology_filter),
                  signed_rows_(signed_rows ? signed_rows : g_signed_relations)
            {
                if (ranges && ranges->size() != views_.size())
                    fail("oriented stream range binding");
                if (signed_rows_ && signed_rows_->size() != views_.size())
                    fail("signed relation table binding");
                for (std::size_t shard = 0u; shard != views_.size(); ++shard)
                {
                    if (!ranges)
                        add(certificate_.oriented_relations,
                            views_[shard].oriented_relations().size,
                            "TOPVIEW relation count overflow");
                    const auto rows = signed_rows_ ? (*signed_rows_)[shard].size()
                                                   : views_[shard].oriented_relations().size;
                    const auto range = ranges ? ranges->at(shard) : InputRange{0u, rows};
                    if (range.first > range.second || range.second > rows)
                        fail("oriented stream range");
                    positions_[shard] = range.first;
                    ends_[shard] = range.second;
                    if (range.first < range.second)
                    {
                        if (range.first && !row_less(row_at(shard, range.first - 1u), row(shard)))
                            fail("oriented order at range boundary");
                        heap_.push(shard);
                    }
                }
                advance();
            }

            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("oriented stream at end");
                return current_;
            }
            void advance()
            {
                if (heap_.empty())
                {
                    empty_ = true;
                    return;
                }
                const StructuralRow first = row(heap_.top());
                StructuralRow merged = first;
                do
                {
                    const std::size_t shard = heap_.top();
                    heap_.pop();
                    const StructuralRow occurrence = row(shard);
                    merged.topology_mask =
                        static_cast<std::uint8_t>(merged.topology_mask | occurrence.topology_mask);
                    merged.nontrivial_mask = static_cast<std::uint8_t>(merged.nontrivial_mask |
                                                                       occurrence.nontrivial_mask);
                    ++positions_[shard];
                    if (positions_[shard] < ends_[shard])
                    {
                        const StructuralRow next = row(shard);
                        if (!row_less(occurrence, next))
                        {
                            fail("TOPVIEW oriented relation order");
                        }
                        heap_.push(shard);
                    }
                } while (!heap_.empty() && same_row_key(row(heap_.top()), first));
                if (!tv::valid_topology_masks(merged.topology_mask, merged.nontrivial_mask))
                {
                    fail("merged TOPVIEW oriented masks");
                }
                current_ = merged;
                empty_ = false;
                add(certificate_.oriented_unique_rows, 1u, "TOPVIEW oriented row count overflow");
            }

          private:
            StructuralRow row(std::size_t shard) const { return row_at(shard, positions_[shard]); }

            StructuralRow row_at(std::size_t shard, std::uint64_t position) const
            {
                if (signed_rows_)
                {
                    const auto &value = (*signed_rows_)[shard].at(position);
                    return {{value.first, value.second, false, false},
                            static_cast<std::uint8_t>(value.topology & topology_filter_),
                            static_cast<std::uint8_t>(value.nontrivial & topology_filter_),
                            value.signs};
                }
                return relation_row(views_.at(shard),
                                    views_.at(shard).oriented_relations().at(position),
                                    topology_filter_);
            }

          public:
            static StructuralRow relation_row(const tv::TopViewRef &view,
                                              const tv::OrientedRelationRecord &relation,
                                              std::uint8_t topology_filter)
            {
                const auto atoms = view.atoms();
                if (relation.first_reverse > 1u || relation.second_reverse > 1u ||
                    relation.reserved != 0u ||
                    (relation.flags & ~tv::allowed_oriented_relation_flags) != 0u ||
                    !tv::valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
                {
                    fail("TOPVIEW oriented relation");
                }
                const bool ordered = (relation.flags & tv::oriented_relation_ordered_flag) != 0u;
                if (relation.kind == tv::OrientedRelationKind::directed_superbubble)
                {
                    if (!ordered || (relation.topology_mask & tv::predicate_superbubble) == 0u ||
                        (relation.topology_mask & tv::predicate_ultrabubble) != 0u)
                    {
                        fail("TOPVIEW directed superbubble relation");
                    }
                }
                else if (relation.kind == tv::OrientedRelationKind::signed_ultrabubble)
                {
                    const std::uint8_t required =
                        static_cast<std::uint8_t>(tv::predicate_snarl | tv::predicate_ultrabubble);
                    if (ordered || (relation.topology_mask & required) != required)
                    {
                        fail("TOPVIEW signed ultrabubble relation");
                    }
                }
                else
                {
                    fail("TOPVIEW oriented relation kind");
                }
                const NameId first = view.endpoint_rank(relation.first_atom);
                const NameId second = view.endpoint_rank(relation.second_atom);
                StructuralRow result{
                    {first, second, relation.first_reverse != 0u, relation.second_reverse != 0u},
                    relation.topology_mask,
                    relation.nontrivial_mask};
                result.topology_mask &= topology_filter;
                result.nontrivial_mask &= topology_filter;
                if (first == second && result.key.first_reverse == result.key.second_reverse)
                {
                    fail("TOPVIEW oriented self relation");
                }
                if (relation.kind == tv::OrientedRelationKind::signed_ultrabubble &&
                    reverse_complement(result.key) < result.key)
                {
                    fail("TOPVIEW ultrabubble key is not RC-canonical");
                }
                return result;
            }

          private:
            struct Compare
            {
                const OrientedStream *owner = nullptr;
                bool operator()(std::size_t left, std::size_t right) const
                {
                    return row_less(owner->row(right), owner->row(left));
                }
            };
            const std::vector<tv::TopViewRef> &views_;
            std::vector<std::uint64_t> positions_;
            std::vector<std::uint64_t> ends_;
            PartitionTopViewMergeCertificate &certificate_;
            std::priority_queue<std::size_t, std::vector<std::size_t>, Compare> heap_;
            std::uint8_t topology_filter_ = tv::known_predicates;
            const SignedRelationTable *signed_rows_ = nullptr;
            StructuralRow current_{};
            bool empty_ = true;
        };

        // A directed superbubble gives both displayed endpoint orders. Serial minimal ALL can
        // retain only the canonical fact and derive the SB-only reverse row after global merging.
        SignedRelationTable build_signed_relations(const std::vector<tv::TopViewRef> &views,
                                                   bool canonical_only)
        {
            SignedRelationTable result(views.size());
            std::vector<SignedRelationRow> reverse;
            for (std::size_t shard = 0u; shard != views.size(); ++shard)
            {
                const auto &view = views[shard];
                const auto relations = view.oriented_relations();
                auto &rows = result[shard];
                rows.reserve(static_cast<std::size_t>(relations.size));
                reverse.clear();
                for (std::uint64_t i = 0u; i != relations.size; ++i)
                {
                    const auto row =
                        OrientedStream::relation_row(view, relations.at(i), tv::known_predicates);
                    bool first_minus = row.key.first_reverse;
                    bool second_minus = !row.key.second_reverse;
                    NameId first = row.key.first, second = row.key.second;
                    if (first == second)
                    {
                        signed_endpoints::counters().same_raw_pairs.fetch_add(
                            1u, std::memory_order_relaxed);
                        continue;
                    }
                    // Both directions of a superbubble are emitted. Put any undirected predicates
                    // into the direction with canonical endpoint order, rather than making a third
                    // temporary row that the final coalescing pass would merge into it again.
                    constexpr std::uint8_t directed = tv::predicate_superbubble;
                    const auto undirected =
                        static_cast<std::uint8_t>(row.topology_mask & ~directed);
                    if (canonical_only)
                    {
                        if (second < first)
                        {
                            std::swap(first, second);
                            std::swap(first_minus, second_minus);
                        }
                        rows.push_back({first, second,
                                        signed_endpoints::row_code(first_minus, second_minus),
                                        row.topology_mask, row.nontrivial_mask, 0u});
                    }
                    else if (row.topology_mask & directed)
                    {
                        const auto nontrivial =
                            static_cast<std::uint8_t>(row.nontrivial_mask & directed);
                        const auto undirected_nontrivial =
                            static_cast<std::uint8_t>(row.nontrivial_mask & ~directed);
                        const bool forward_canonical = first < second;
                        rows.push_back({first, second,
                                        signed_endpoints::row_code(first_minus, second_minus),
                                        static_cast<std::uint8_t>(
                                            directed | (forward_canonical ? undirected : 0u)),
                                        static_cast<std::uint8_t>(
                                            nontrivial |
                                            (forward_canonical ? undirected_nontrivial : 0u)),
                                        0u});
                        reverse.push_back({second, first,
                                           signed_endpoints::row_code(second_minus, first_minus),
                                           static_cast<std::uint8_t>(
                                               directed | (forward_canonical ? 0u : undirected)),
                                           static_cast<std::uint8_t>(
                                               nontrivial |
                                               (forward_canonical ? 0u : undirected_nontrivial)),
                                           0u});
                    }
                    else if (undirected)
                    {
                        if (second < first)
                        {
                            std::swap(first, second);
                            std::swap(first_minus, second_minus);
                        }
                        rows.push_back(
                            {first, second, signed_endpoints::row_code(first_minus, second_minus),
                             undirected, static_cast<std::uint8_t>(row.nontrivial_mask & ~directed),
                             0u});
                    }
                }
                // Relations come in key order, so most parts of the index need no sort
                const auto row_less = [](const SignedRelationRow &a, const SignedRelationRow &b) {
                    return std::tie(a.first, a.second, a.signs) <
                           std::tie(b.first, b.second, b.signs);
                };
                if (!std::is_sorted(rows.begin(), rows.end(), row_less))
                    std::sort(rows.begin(), rows.end(), row_less);
                if (!reverse.empty())
                {
                    // Reverse complement rows get keys spread among the others, so sort and merge them in
                    std::sort(reverse.begin(), reverse.end(), row_less);
                    const auto middle = static_cast<std::ptrdiff_t>(rows.size());
                    rows.reserve(rows.size() + reverse.size());
                    rows.insert(rows.end(), reverse.begin(), reverse.end());
                    std::inplace_merge(rows.begin(), rows.begin() + middle, rows.end(), row_less);
                }
                std::size_t out = 0u;
                for (const auto &value : rows)
                {
                    if (out && rows[out - 1u].first == value.first &&
                        rows[out - 1u].second == value.second &&
                        rows[out - 1u].signs == value.signs)
                    {
                        rows[out - 1u].topology |= value.topology;
                        rows[out - 1u].nontrivial |= value.nontrivial;
                    }
                    else
                        rows[out++] = value;
                }
                rows.resize(out);
                rows.shrink_to_fit();
            }
            return result;
        }

        void add_strength(PartitionTopViewMergeCertificate &certificate, StrengthClass strength,
                          std::uint64_t amount = 1u)
        {
            if (strength == StrengthClass::Iso)
            {
                add(certificate.iso_rows, amount, "TOPVIEW isobubble count overflow");
            }
            else if (strength == StrengthClass::Allo)
            {
                add(certificate.allo_rows, amount, "TOPVIEW allobubble count overflow");
            }
            else
            {
                add(certificate.unknown_rows, amount, "TOPVIEW unknown count overflow");
            }
        }

        std::uint64_t choose_two(std::uint64_t n)
        {
            if (n < 2u)
                return 0u;
            if (n > std::numeric_limits<std::uint64_t>::max() / (n - 1u))
            {
                fail("TOPVIEW clique represented count overflow");
            }
            return (n * (n - 1u)) / 2u;
        }

        std::uint64_t multiply_groups(std::uint64_t left, std::uint64_t right)
        {
            if (left != 0u && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail("TOPVIEW bipartite represented count overflow");
            }
            return left * right;
        }

        struct ProfileEndpointGroup
        {
            std::vector<NameId> names;
            std::vector<std::uint8_t> signs; // only for signed all output, one per name
            bool empty = false;
        };

        NameId clique_atom_rank(const tv::TopViewRef &view, std::uint32_t atom)
        {
            return view.endpoint_rank(atom);
        }

        void validated_plain_clique_names(const tv::TopViewRef &view, std::uint64_t clique_index,
                                          std::vector<NameId> &names,
                                          std::vector<std::uint8_t> *signs = nullptr)
        {
            const auto cliques = view.cliques();
            const auto endpoints = view.clique_endpoints();
            const auto exceptions = view.clique_exceptions();
            if (clique_index >= cliques.size)
                fail("TOPVIEW plain clique index");
            const auto &clique = cliques.at(clique_index);
            const bool signed_view = view.signed_endpoints();
            const bool signed_clique =
                signed_view && (clique.flags & tv::clique_signed_endpoints_flag) != 0u;
            if (clique.endpoints_count < 2u ||
                (clique.flags &
                 ~(signed_view ? tv::clique_signed_endpoints_flag | tv::clique_two_sep_ports_flag
                               : 0u)) != 0u ||
                clique.reserved != 0u || clique.endpoints_begin > endpoints.size ||
                clique.endpoints_count > endpoints.size - clique.endpoints_begin ||
                clique.exceptions_begin > exceptions.size ||
                clique.exceptions_count > exceptions.size - clique.exceptions_begin ||
                !tv::valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & (tv::predicate_two_sep | tv::predicate_snarl)) == 0u ||
                (signed_view && !signs))
            {
                fail("TOPVIEW plain clique factor");
            }
            names.clear();
            names.reserve(clique.endpoints_count);
            if (signs)
                signs->clear();
            const auto sign_column = view.clique_endpoint_signs();
            for (std::uint32_t index = 0u; index != clique.endpoints_count; ++index)
            {
                const NameId rank =
                    clique_atom_rank(view, endpoints.at(clique.endpoints_begin + index));
                if (signed_clique)
                {
                    const auto sign = sign_column.at(clique.endpoints_begin + index);
                    if (sign > 1u ||
                        (!names.empty() &&
                         (names.back() > rank || (names.back() == rank && signs->back() >= sign))))
                        fail("TOPVIEW signed clique endpoint order");
                    signs->push_back(sign);
                }
                else
                {
                    if (!names.empty() && names.back() >= rank)
                    {
                        fail("TOPVIEW plain clique endpoint order");
                    }
                    if (signs && signed_view)
                        signs->push_back(2u); // '.' placeholder
                }
                names.push_back(rank);
            }
        }

        struct ProfileEndpointGroups
        {
            std::vector<ProfileEndpointGroup> groups;
            std::vector<std::size_t> group_by_input_index;
            std::size_t active_groups = 0u;
        };

        void group_by_profile(const std::vector<NameId> &names_in, TopViewNamespace &names,
                              ProfileEndpointGroups &result,
                              const std::vector<std::uint8_t> *signs_in = nullptr)
        {
            for (std::size_t group = 0u; group != result.active_groups; ++group)
            {
                result.groups[group].names.clear();
                result.groups[group].signs.clear();
            }
            result.active_groups = 0u;
            result.group_by_input_index.resize(names_in.size());
            for (std::size_t input_index = 0u; input_index != names_in.size(); ++input_index)
            {
                const NameId id = names_in[input_index];
                bool placed = false;
                for (std::size_t group_index = 0u; group_index != result.active_groups;
                     ++group_index)
                {
                    auto &group = result.groups[group_index];
                    if (names.same_profile(id, group.names.front()))
                    {
                        group.names.push_back(id);
                        if (signs_in)
                            group.signs.push_back((*signs_in)[input_index]);
                        result.group_by_input_index[input_index] = group_index;
                        placed = true;
                        break;
                    }
                }
                if (!placed)
                {
                    if (result.active_groups == result.groups.size())
                    {
                        result.groups.emplace_back();
                    }
                    auto &group = result.groups[result.active_groups];
                    group.empty = names.empty_profile(id);
                    group.names.push_back(id);
                    if (signs_in)
                        group.signs.push_back((*signs_in)[input_index]);
                    result.group_by_input_index[input_index] = result.active_groups++;
                }
            }
        }

        struct SparseGroupPairCount
        {
            std::uint64_t key = 0u;
            std::uint64_t count = 0u;
        };

        struct CliqueFactorWorkspace
        {
            struct ExceptionOutput
            {
                NameId first = 0u;
                NameId second = 0u;
                std::uint8_t topology = 0u;
                std::uint8_t nontrivial = 0u;
                StrengthClass strength = StrengthClass::Unknown;
                std::uint8_t first_sign = 0u;
                std::uint8_t second_sign = 0u;
            };
            std::vector<NameId> clique_names;
            ProfileEndpointGroups grouped;
            std::vector<std::uint64_t> same_group_exception_counts;
            std::vector<ExceptionOutput> exception_outputs;
            std::vector<NameId> nonempty_names;
            std::vector<NameId> empty_names;
            PartitionAllFactorRow row;
            // Only for signed `all` output. One sign per clique endpoint (0 '+', 1 '-', 2 '.')
            std::vector<std::uint8_t> clique_signs;
            std::vector<std::uint8_t> nonempty_signs;
            std::vector<std::uint8_t> empty_signs;
            std::vector<tv::CliqueExceptionRecord> signed_exceptions;
            // Scratch for signed separation pair cliques, reused between calls
            struct PortToken
            {
                std::uint32_t endpoint;
                std::uint8_t sign;
                std::uint8_t kind;
            };
            struct PortSide
            {
                std::vector<std::vector<std::uint32_t>> group;
                std::vector<std::uint32_t> empty, nonempty, all;
            };
            struct PortRow
            {
                std::tuple<unsigned, unsigned, std::size_t> key;
                PartitionAllFactorKind kind;
                const std::vector<std::uint32_t> *left;
                const std::vector<std::uint32_t> *right;
                StrengthClass strength;
                std::uint64_t count;
                // An allobubble row covers every pair across the two groups, before removed pairs are taken out
                bool structured = false;
            };
            std::vector<std::uint8_t> port_signs_ignored;
            std::vector<PortToken> port_tokens;
            std::vector<std::array<std::int32_t, 2>> port_token_of;
            std::array<std::array<PortSide, 2>, 3> port_sides;
            std::vector<std::pair<std::tuple<unsigned, unsigned, std::size_t>, std::uint64_t>>
                port_removed;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> port_removed_pairs;
            std::vector<PortRow> port_rows;
        };

        // The two sides of one node are never a pair, so add them as exceptions and return the count
        std::uint64_t
        merge_same_rank_exclusions(tv::MappedColumn<tv::CliqueExceptionRecord> &column,
                                   tv::CliqueFactorRecord &clique, CliqueFactorWorkspace &workspace)
        {
            const auto &ids = workspace.clique_names;
            std::uint64_t same_rank = 0u;
            for (std::size_t i = 1u; i < ids.size(); ++i)
                same_rank += ids[i] == ids[i - 1u];
            if (!same_rank)
                return 0u;
            auto &merged = workspace.signed_exceptions;
            merged.clear();
            merged.reserve(clique.exceptions_count + same_rank);
            for (std::uint32_t i = 0u; i != clique.exceptions_count; ++i)
            {
                const auto e = column.at(clique.exceptions_begin + i);
                if (ids.at(e.first_index) == ids.at(e.second_index))
                    fail("signed clique exception between one rank");
                merged.push_back(e);
            }
            for (std::uint32_t i = 1u; i < ids.size(); ++i)
                if (ids[i] == ids[i - 1u])
                    merged.push_back({i - 1u, i, 0u, 0u, 0u});
            std::sort(merged.begin(), merged.end(),
                      [](const auto &a, const auto &b) {
                          return std::tie(a.first_index, a.second_index) <
                                 std::tie(b.first_index, b.second_index);
                      });
            column = {merged.data(), merged.size(), nullptr, 0u};
            clique.exceptions_begin = 0u;
            clique.exceptions_count = static_cast<std::uint32_t>(merged.size());
            return same_rank;
        }

        // index is the caller's own endpoint index, used for exclusions
        struct CoverEndpoint
        {
            NameId id = 0u;
            std::uint8_t sign = 0u;
            std::uint32_t index = 0u;
        };
        using CoverPairs = std::vector<std::pair<std::uint32_t, std::uint32_t>>;

        // Write each pair of the clique (or of left x right) once, minus the excluded ones
        // Stays small with few exclusions, by splitting into groups with no exclusion inside
        template <class Emit>
        std::uint64_t emit_exact_cover(const std::vector<CoverEndpoint> &left,
                                       const std::vector<CoverEndpoint> &right,
                                       const CoverPairs &excluded, const Emit &emit)
        {
            const bool bipartite = !right.empty();
            const std::size_t nl = left.size(), n = nl + right.size();
            const auto at = [&](std::size_t q) -> const CoverEndpoint &
            { return q < nl ? left[q] : right[q - nl]; };
            std::uint32_t limit = 0u;
            for (std::size_t q = 0u; q != n; ++q)
                limit = std::max(limit, at(q).index + 1u);
            constexpr std::size_t absent = static_cast<std::size_t>(-1);
            std::vector<std::size_t> position(limit, absent);
            for (std::size_t q = 0u; q != n; ++q)
                position[at(q).index] = q;
            std::vector<std::vector<std::size_t>> adjacent(n);
            const auto link = [&](std::size_t a, std::size_t b)
            {
                if (bipartite && ((a < nl) == (b < nl)))
                    return; // not a pair of this row
                adjacent[a].push_back(b);
                adjacent[b].push_back(a);
            };
            for (const auto &[a, b] : excluded)
                if (a < limit && b < limit && position[a] != absent && position[b] != absent)
                    link(position[a], position[b]);
            // Also exclude the two sides of one node (lists are sorted by name rank, then side)
            if (!bipartite)
            {
                for (std::size_t q = 1u; q < nl; ++q)
                    if (left[q].id == left[q - 1u].id)
                        link(q - 1u, q);
            }
            else
            {
                for (std::size_t i = 0u, j = 0u; i < nl && j < right.size();)
                {
                    if (left[i].id < right[j].id)
                    {
                        ++i;
                        continue;
                    }
                    if (right[j].id < left[i].id)
                    {
                        ++j;
                        continue;
                    }
                    std::size_t i_end = i, j_end = j;
                    while (i_end < nl && left[i_end].id == left[i].id)
                        ++i_end;
                    while (j_end < right.size() && right[j_end].id == left[i].id)
                        ++j_end;
                    for (std::size_t a = i; a != i_end; ++a)
                        for (std::size_t b = j; b != j_end; ++b)
                            link(a, nl + b);
                    i = i_end;
                    j = j_end;
                }
            }
            for (auto &list : adjacent)
            {
                std::sort(list.begin(), list.end());
                list.erase(std::unique(list.begin(), list.end()), list.end());
            }

            std::uint64_t total = 0u;
            std::vector<CoverEndpoint> row_left, row_right;
            const auto put =
                [&](const std::vector<std::size_t> &l, const std::vector<std::size_t> &r)
            {
                // l and r are positions with no exclusion between or inside them
                const std::uint64_t count =
                    r.empty() ? (l.size() < 2u
                                     ? 0u
                                     : static_cast<std::uint64_t>(l.size()) * (l.size() - 1u) / 2u)
                              : static_cast<std::uint64_t>(l.size()) * r.size();
                if (!count)
                    return;
                total += count;
                row_left.clear();
                row_right.clear();
                if (count == 1u)
                {
                    auto first = l.front(), second = r.empty() ? l.back() : r.front();
                    if (std::pair{at(first).id, at(first).sign} >
                        std::pair{at(second).id, at(second).sign})
                        std::swap(first, second); // a pair row lists its lower endpoint first
                    row_left.push_back(at(first));
                    row_right.push_back(at(second));
                    emit(PartitionAllFactorKind::Exception, row_left, row_right, std::uint64_t{1u});
                    return;
                }
                for (auto q : l)
                    row_left.push_back(at(q));
                for (auto q : r)
                    row_right.push_back(at(q));
                emit(r.empty() ? PartitionAllFactorKind::Clique : PartitionAllFactorKind::Bipartite,
                     row_left, row_right, count);
            };
            // Cover ls x rs[lo, hi) minus the exclusions, by cutting rs in half
            std::vector<std::size_t> rank_in_r;
            std::function<void(const std::vector<std::size_t> &, const std::vector<std::size_t> &,
                               std::size_t, std::size_t)>
                halve = [&](const std::vector<std::size_t> &ls, const std::vector<std::size_t> &rs,
                            std::size_t lo, std::size_t hi)
            {
                if (ls.empty() || lo >= hi)
                    return;
                std::vector<std::size_t> untouched, touched;
                for (auto v : ls)
                {
                    bool hit = false;
                    for (auto u : adjacent[v])
                    {
                        const auto k = rank_in_r[u];
                        if (k != absent && k >= lo && k < hi)
                        {
                            hit = true;
                            break;
                        }
                    }
                    (hit ? touched : untouched).push_back(v);
                }
                if (!untouched.empty())
                    put(untouched, std::vector<std::size_t>(rs.begin() + lo, rs.begin() + hi));
                if (touched.empty() || hi - lo == 1u)
                    return; // a single endpoint excluded with all of them
                if (touched.size() == 1u)
                {
                    const auto v = touched.front();
                    std::vector<std::size_t> partners;
                    for (std::size_t k = lo; k != hi; ++k)
                        if (!std::binary_search(adjacent[v].begin(), adjacent[v].end(), rs[k]))
                            partners.push_back(rs[k]);
                    if (!partners.empty())
                        put(touched, partners);
                    return;
                }
                const std::size_t mid = lo + (hi - lo) / 2u;
                halve(touched, rs, lo, mid);
                halve(touched, rs, mid, hi);
            };
            const auto cover_bipartite =
                [&](const std::vector<std::size_t> &ls, const std::vector<std::size_t> &rs)
            {
                rank_in_r.assign(n, absent);
                for (std::size_t k = 0u; k != rs.size(); ++k)
                    rank_in_r[rs[k]] = k;
                halve(ls, rs, 0u, rs.size());
            };
            if (bipartite)
            {
                std::vector<std::size_t> ls(nl), rs(right.size());
                for (std::size_t q = 0u; q != nl; ++q)
                    ls[q] = q;
                for (std::size_t q = 0u; q != rs.size(); ++q)
                    rs[q] = nl + q;
                cover_bipartite(ls, rs);
                return total;
            }
            // Greedy coloring that puts endpoints into groups with no exclusion inside
            std::vector<std::size_t> colour(nl, absent);
            std::size_t colours = 0u;
            std::vector<char> used;
            for (std::size_t q = 0u; q != nl; ++q)
            {
                used.assign(colours + 1u, 0);
                for (auto u : adjacent[q])
                    if (colour[u] != absent)
                        used[colour[u]] = 1;
                std::size_t c = 0u;
                while (used[c])
                    ++c;
                colour[q] = c;
                colours = std::max(colours, c + 1u);
            }
            std::vector<std::vector<std::size_t>> classes(colours);
            for (std::size_t q = 0u; q != nl; ++q)
                classes[colour[q]].push_back(q);
            for (const auto &members : classes)
                put(members, {});
            for (std::size_t a = 0u; a != colours; ++a)
                for (std::size_t b = a + 1u; b != colours; ++b)
                    cover_bipartite(classes[a], classes[b]);
            return total;
        }

        // Fast path for small cliques. Keep the clique as is and don't expand it into pairs
        void emit_small_clique_factor(tv::MappedColumn<tv::CliqueExceptionRecord> column,
                                      const tv::CliqueFactorRecord &clique, std::uint8_t topology,
                                      std::uint8_t nontrivial, TopViewNamespace &names,
                                      PartitionAllStreamWriter &writer,
                                      PartitionTopViewMergeCertificate &certificate,
                                      CliqueFactorWorkspace &workspace)
        {
            constexpr auto oriented = tv::predicate_superbubble | tv::predicate_ultrabubble;
            const auto &ids = workspace.clique_names; // sorted, unique
            const unsigned n = static_cast<unsigned>(ids.size());
            const unsigned maximum = n * (n - 1u) / 2u;
            if (clique.exceptions_count > maximum)
                fail("small clique exception count");
            std::array<tv::CliqueExceptionRecord, 3> exceptions{};
            unsigned excluded = 0u;
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
            {
                auto e = column.at(clique.exceptions_begin + i);
                const auto inherited = e.topology_override == tv::topology_mask_inherit
                                           ? clique.topology_mask
                                           : e.topology_override;
                const auto effective = static_cast<std::uint8_t>(inherited & ~oriented);
                const auto nt = static_cast<std::uint8_t>(e.nontrivial_mask & ~oriented);
                if (e.first_index >= e.second_index || e.second_index >= n || e.flags != 0u ||
                    (inherited & ~clique.topology_mask) != 0u || (nt & ~effective) != 0u ||
                    (i &&
                     std::pair{exceptions[i - 1u].first_index, exceptions[i - 1u].second_index} >=
                         std::pair{e.first_index, e.second_index}))
                {
                    fail("TOPVIEW clique exception factor");
                }
                e.topology_override = effective;
                e.nontrivial_mask = nt;
                exceptions[i] = e;
                excluded += effective == 0u;
            }
            // All pairs are excluded. Nothing to write
            if (excluded == maximum)
                return;

            std::array<unsigned, 3> group{}, members{}, first{}, group_size{}, group_exceptions{};
            std::array<bool, 3> empty{};
            unsigned groups = 0u, empty_mask = 0u, nonempty_mask = 0u;
            for (unsigned i = 0; i != n; ++i)
            {
                unsigned g = 0;
                while (g != groups && !names.same_profile(ids[i], ids[first[g]]))
                    ++g;
                if (g == groups)
                {
                    first[g] = i;
                    empty[g] = names.empty_profile(ids[i]);
                    ++groups;
                }
                group[i] = g;
                members[g] |= 1u << i;
                ++group_size[g];
                (empty[g] ? empty_mask : nonempty_mask) |= 1u << i;
            }
            unsigned empty_exceptions = 0u, bipartite_exceptions = 0u, allo_exceptions = 0u;
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
            {
                const auto &e = exceptions[i];
                const auto a = group[e.first_index], b = group[e.second_index];
                if (empty[a] && empty[b])
                    ++empty_exceptions;
                else if (empty[a] || empty[b])
                    ++bipartite_exceptions;
                else if (a == b)
                    ++group_exceptions[a];
                else
                    ++allo_exceptions;
            }
            const auto size = [](unsigned mask) {
                return unsigned((mask & 1u) != 0u) + unsigned((mask & 2u) != 0u) +
                       unsigned((mask & 4u) != 0u);
            };
            const auto choose = [](unsigned n) { return n < 2u ? 0u : n * (n - 1u) / 2u; };
            const auto push = [&](PartitionAllFactorKind kind, unsigned left, unsigned right,
                                  StrengthClass strength, unsigned count, std::uint8_t tm,
                                  std::uint8_t nm)
            {
                auto &row = workspace.row;
                row.left.clear();
                row.right.clear();
                row.left_signs.clear();
                row.right_signs.clear();
                const bool with_signs = !workspace.clique_signs.empty();
                for (unsigned i = 0; i != n; ++i)
                {
                    if (left & (1u << i))
                    {
                        row.left.push_back(ids[i]);
                        if (with_signs)
                            row.left_signs.push_back(workspace.clique_signs[i]);
                    }
                    if (right & (1u << i))
                    {
                        row.right.push_back(ids[i]);
                        if (with_signs)
                            row.right_signs.push_back(workspace.clique_signs[i]);
                    }
                }
                row.kind = kind;
                row.strength = strength;
                row.topology_mask = tm;
                row.nontrivial_topology_mask = nm;
                row.represented_pairs = count;
                writer.push_factor(row);
                add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                add_strength(certificate, strength, count);
            };
            // A row with exclusions is written as a full cover (no *_except row)
            CoverPairs cover_excluded;
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
                cover_excluded.emplace_back(exceptions[i].first_index, exceptions[i].second_index);
            const auto mask_items = [&](unsigned mask)
            {
                std::vector<CoverEndpoint> items;
                for (unsigned i = 0; i != n; ++i)
                    if (mask & (1u << i))
                        items.push_back({ids[i],
                                         workspace.clique_signs.empty() ? std::uint8_t{0u}
                                                                        : workspace.clique_signs[i],
                                         i});
                return items;
            };
            const auto push_cover = [&](unsigned left, unsigned right, const CoverPairs &cut,
                                        StrengthClass strength, unsigned count)
            {
                const auto emitted = emit_exact_cover(
                    mask_items(left), mask_items(right), cut,
                    [&](PartitionAllFactorKind kind, const std::vector<CoverEndpoint> &l,
                        const std::vector<CoverEndpoint> &r, std::uint64_t c)
                    {
                        unsigned lm = 0u, rm = 0u;
                        for (const auto &e : l)
                            lm |= 1u << e.index;
                        for (const auto &e : r)
                            rm |= 1u << e.index;
                        push(kind, lm, rm, strength, static_cast<unsigned>(c), topology,
                             nontrivial);
                    });
                if (emitted != count)
                    fail("small clique exact cover count");
            };
            unsigned same_profile_pairs = 0;
            for (unsigned g = 0; g != groups; ++g)
            {
                if (empty[g])
                    continue;
                const auto total = choose(group_size[g]);
                same_profile_pairs += total;
                if (group_exceptions[g] > total)
                    fail("small clique same-profile exceptions");
                const auto count = total - group_exceptions[g];
                if (!count)
                    continue;
                if (group_exceptions[g])
                    push_cover(members[g], 0u, cover_excluded, StrengthClass::Iso, count);
                else
                    push(PartitionAllFactorKind::Clique, members[g], 0u, StrengthClass::Iso, count,
                         topology, nontrivial);
            }
            const auto empty_total = choose(size(empty_mask));
            const auto bipartite_total = size(empty_mask) * size(nonempty_mask);
            const auto nonempty_total = choose(size(nonempty_mask));
            if (empty_exceptions > empty_total || bipartite_exceptions > bipartite_total ||
                same_profile_pairs > nonempty_total ||
                allo_exceptions > nonempty_total - same_profile_pairs)
                fail("small clique cross-profile exceptions");
            if (empty_total > empty_exceptions)
            {
                if (empty_exceptions)
                    push_cover(empty_mask, 0u, cover_excluded, StrengthClass::Unknown,
                               empty_total - empty_exceptions);
                else
                    push(PartitionAllFactorKind::Clique, empty_mask, 0u, StrengthClass::Unknown,
                         empty_total, topology, nontrivial);
            }
            if (bipartite_total > bipartite_exceptions)
            {
                if (bipartite_exceptions)
                    push_cover(empty_mask, nonempty_mask, cover_excluded, StrengthClass::Unknown,
                               bipartite_total - bipartite_exceptions);
                else
                    push(PartitionAllFactorKind::Bipartite, empty_mask, nonempty_mask,
                         StrengthClass::Unknown, bipartite_total, topology, nontrivial);
            }
            const auto allo_count = nonempty_total - same_profile_pairs - allo_exceptions;
            if (allo_count)
            {
                if (allo_count == nonempty_total)
                {
                    push(PartitionAllFactorKind::Clique, nonempty_mask, 0u, StrengthClass::Allo,
                         allo_count, topology, nontrivial);
                }
                else
                {
                    // Allobubble pairs cross groups, so also exclude the same group pairs
                    CoverPairs cut = cover_excluded;
                    for (unsigned i = 0; i != n; ++i)
                        for (unsigned j = i + 1u; j != n; ++j)
                            if (!empty[group[i]] && group[i] == group[j])
                                cut.emplace_back(i, j);
                    std::sort(cut.begin(), cut.end());
                    push_cover(nonempty_mask, 0u, cut, StrengthClass::Allo, allo_count);
                }
            }
            for (unsigned i = 0; i != clique.exceptions_count; ++i)
            {
                const auto &e = exceptions[i];
                if (!e.topology_override)
                    continue; // no output row, so no strength to set
                const auto a = group[e.first_index], b = group[e.second_index];
                const auto strength = empty[a] || empty[b] ? StrengthClass::Unknown
                                      : a == b             ? StrengthClass::Iso
                                                           : StrengthClass::Allo;
                push(PartitionAllFactorKind::Exception, 1u << e.first_index, 1u << e.second_index,
                     strength, 1u, e.topology_override, e.nontrivial_mask);
            }
        }

        // Writes the pairs of a signed separation pair cycle. Each endpoint token has one side (P),
        // the other side (N) or both (PN). Valid pairs are PN with PN, P or N, and P with N,
        // written as one clique and two bipartite parts
        void emit_port_clique_factor(const tv::TopViewRef &view, std::uint64_t clique_index,
                                     TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                     PartitionTopViewMergeCertificate &certificate,
                                     CliqueFactorWorkspace &workspace, bool local_factors)
        {
            const auto clique = view.cliques().at(clique_index);
            const auto exceptions = view.clique_exceptions();
            const auto ports = view.clique_endpoint_signs();
            auto &ids = workspace.clique_names;
            validated_plain_clique_names(view, clique_index, ids, &workspace.port_signs_ignored);
            const std::uint32_t n = static_cast<std::uint32_t>(ids.size());
            for (std::uint32_t i = 1u; i < n; ++i)
                if (ids[i - 1u] >= ids[i])
                    fail("TOPVIEW port clique endpoint order");
            if (clique.topology_mask != tv::predicate_two_sep)
                fail("TOPVIEW port clique topology");
            // Every pair is excluded or has sides only, so write no row
            if (static_cast<std::uint64_t>(clique.exceptions_count) * 2u ==
                static_cast<std::uint64_t>(n) * (n - 1u))
            {
                for (std::uint32_t k = 0u; k != clique.exceptions_count; ++k)
                {
                    const auto e = exceptions.at(clique.exceptions_begin + k);
                    const auto effective = e.topology_override == tv::topology_mask_inherit
                                               ? clique.topology_mask
                                               : e.topology_override;
                    if (e.flags != tv::exception_side_only_flag && effective != 0u)
                        fail("TOPVIEW port clique exception");
                }
                if (local_factors)
                    return;
            }
            const auto topology = tv::predicate_two_sep;
            const auto nontrivial =
                static_cast<std::uint8_t>(clique.nontrivial_mask & tv::predicate_two_sep);
            auto &grouped = workspace.grouped;
            group_by_profile(ids, names, grouped);
            const std::size_t groups = grouped.active_groups;
            // Tokens in (rank, sign) order. Kind 0 means both P and N, 1 means P only, 2 means N only
            using Token = CliqueFactorWorkspace::PortToken;
            auto &tokens = workspace.port_tokens;
            auto &token_of = workspace.port_token_of;
            tokens.clear();
            token_of.assign(n, {{-1, -1}});
            for (std::uint32_t i = 0u; i != n; ++i)
            {
                const std::uint8_t port = ports.at(clique.endpoints_begin + i);
                if (port > 15u)
                    fail("TOPVIEW port clique port");
                const std::uint8_t previous = port & 3u, next = port >> 2u;
                for (std::uint8_t sign = 0u; sign != 2u; ++sign)
                {
                    const std::uint8_t bit =
                        sign == 0u ? signed_endpoints::side_plus : signed_endpoints::side_minus;
                    const bool p = (previous & bit) != 0u, q = (next & bit) != 0u;
                    if (!p && !q)
                        continue;
                    token_of[i][sign] = static_cast<std::int32_t>(tokens.size());
                    tokens.push_back({i, sign,
                                      static_cast<std::uint8_t>(p && q ? 0u
                                                                : p    ? 1u
                                                                       : 2u)});
                }
            }
            const auto group_of = [&](std::uint32_t endpoint)
            { return grouped.group_by_input_index[endpoint]; };
            const auto empty_of = [&](std::uint32_t endpoint)
            { return grouped.groups[group_of(endpoint)].empty; };
            // Token lists for each part (empty groups, non empty groups, all)
            // and each side, [0] left and [1] right, split by group
            auto &sides = workspace.port_sides;
            for (auto &part : sides)
                for (auto &side : part)
                {
                    if (side.group.size() < groups)
                        side.group.resize(groups);
                    for (std::size_t g = 0u; g != groups; ++g)
                        side.group[g].clear();
                    side.empty.clear();
                    side.nonempty.clear();
                    side.all.clear();
                }
            const auto place = [&](CliqueFactorWorkspace::PortSide &side, std::uint32_t token)
            {
                const auto endpoint = tokens[token].endpoint;
                side.all.push_back(token);
                if (empty_of(endpoint))
                    side.empty.push_back(token);
                else
                {
                    side.nonempty.push_back(token);
                    side.group[group_of(endpoint)].push_back(token);
                }
            };
            for (std::uint32_t t = 0u; t != tokens.size(); ++t)
            {
                const auto kind = tokens[t].kind;
                if (kind == 0u)
                {
                    place(sides[0][0], t);
                    place(sides[1][0], t);
                }
                else
                {
                    place(sides[1][1], t);
                    place(sides[2][kind == 1u ? 0u : 1u], t);
                }
            }
            // Counts pairs with two different names in a clique or a bipartite part
            const auto clique_pairs = [&](const std::vector<std::uint32_t> &list)
            {
                std::uint64_t same = 0u;
                for (std::size_t i = 1u; i < list.size(); ++i)
                    same += tokens[list[i - 1u]].endpoint == tokens[list[i]].endpoint;
                const std::uint64_t k = list.size();
                return (k < 2u ? 0u : k * (k - 1u) / 2u) - same;
            };
            const auto bipartite_pairs =
                [&](const std::vector<std::uint32_t> &a, const std::vector<std::uint32_t> &b)
            {
                std::uint64_t same = 0u;
                for (std::size_t i = 0u, j = 0u; i < a.size() && j < b.size();)
                {
                    const auto x = tokens[a[i]].endpoint, y = tokens[b[j]].endpoint;
                    if (x < y)
                        ++i;
                    else if (y < x)
                        ++j;
                    else
                    {
                        ++same;
                        ++i;
                        ++j;
                    }
                }
                return static_cast<std::uint64_t>(a.size()) * b.size() - same;
            };
            // Row key is (part, class, group). Class 0 isobubble, 1 or 2 unknown, 3 allobubble
            using Key = std::tuple<unsigned, unsigned, std::size_t>;
            const auto part_of = [](std::uint8_t a, std::uint8_t b) -> int
            {
                if (a == 0u && b == 0u)
                    return 0;
                if (a == 0u || b == 0u)
                    return 1;
                if (a != b)
                    return 2;
                return -1; // Two P ends or two N ends are not a pair
            };
            const auto key_of = [&](unsigned part, const Token &a, const Token &b)
            {
                const bool ea = empty_of(a.endpoint), eb = empty_of(b.endpoint);
                if (!ea && !eb && group_of(a.endpoint) == group_of(b.endpoint))
                    return Key{part, 0u, group_of(a.endpoint)};
                if (part == 0u)
                    return Key{part, ea && eb ? 1u : ea || eb ? 2u : 3u, 0u};
                if (ea)
                    return Key{part, 1u, 0u};
                if (eb)
                    return Key{part, 2u, 0u};
                return Key{part, 3u, 0u};
            };
            auto &removed = workspace.port_removed;
            auto &removed_pairs = workspace.port_removed_pairs;
            removed.clear();
            removed_pairs.clear();
            for (std::uint32_t k = 0u; k != clique.exceptions_count; ++k)
            {
                const auto e = exceptions.at(clique.exceptions_begin + k);
                const bool side_only = e.flags == tv::exception_side_only_flag;
                const auto effective = e.topology_override == tv::topology_mask_inherit
                                           ? clique.topology_mask
                                           : e.topology_override;
                if (!side_only && effective != 0u)
                    fail("TOPVIEW port clique exception");
                for (std::uint8_t sa = 0u; sa != 2u; ++sa)
                    for (std::uint8_t sb = 0u; sb != 2u; ++sb)
                    {
                        const auto ta = token_of.at(e.first_index)[sa],
                                   tb = token_of.at(e.second_index)[sb];
                        if (ta < 0 || tb < 0)
                            continue;
                        const int part = part_of(tokens[ta].kind, tokens[tb].kind);
                        if (part < 0)
                            continue;
                        auto a = static_cast<std::uint32_t>(ta), b = static_cast<std::uint32_t>(tb);
                        // Bipartite parts. The left token is PN (part 1) or P (part 2)
                        if ((part == 1 && tokens[a].kind != 0u) ||
                            (part == 2 && tokens[a].kind != 1u))
                            std::swap(a, b);
                        const Key key = key_of(static_cast<unsigned>(part), tokens[a], tokens[b]);
                        auto found =
                            std::find_if(removed.begin(), removed.end(),
                                         [&](const auto &entry) { return entry.first == key; });
                        if (found == removed.end())
                            removed.push_back({key, 1u});
                        else
                            ++found->second;
                        removed_pairs.emplace_back(a, b);
                    }
            }
            auto &row = workspace.row;
            std::uint64_t all_pairs = 0u;
            auto &pending = workspace.port_rows;
            pending.clear();
            const auto put_row = [&](const Key &key, bool bipartite, bool except_shape,
                                     const std::vector<std::uint32_t> &left,
                                     const std::vector<std::uint32_t> &right,
                                     StrengthClass strength, std::uint64_t total)
            {
                if (!total)
                    return;
                all_pairs += total;
                const auto found =
                    std::find_if(removed.begin(), removed.end(),
                                 [&](const auto &entry) { return entry.first == key; });
                const std::uint64_t cut = found == removed.end() ? 0u : found->second;
                if (cut > total)
                    fail("TOPVIEW port clique removed pairs");
                const auto kind =
                    bipartite ? (except_shape || cut ? PartitionAllFactorKind::BipartiteExcept
                                                     : PartitionAllFactorKind::Bipartite)
                              : (except_shape || cut ? PartitionAllFactorKind::CliqueExcept
                                                     : PartitionAllFactorKind::Clique);
                if (total - cut)
                    pending.push_back(
                        {key, kind, &left, &right, strength, total - cut, except_shape});
            };
            static const std::vector<std::uint32_t> none;
            for (unsigned part = 0u; part != 3u; ++part)
            {
                const auto &left = sides[part][0];
                const auto &right = part == 0u ? sides[part][0] : sides[part][1];
                std::uint64_t same_group = 0u;
                for (std::size_t g = 0u; g != groups; ++g)
                {
                    if (grouped.groups[g].empty)
                        continue;
                    const auto total = part == 0u ? clique_pairs(left.group[g])
                                                  : bipartite_pairs(left.group[g], right.group[g]);
                    same_group += total;
                    put_row(Key{part, 0u, g}, part != 0u, false, left.group[g],
                            part == 0u ? none : right.group[g], StrengthClass::Iso, total);
                }
                if (part == 0u)
                {
                    put_row(Key{part, 1u, 0u}, false, false, left.empty, none,
                            StrengthClass::Unknown, clique_pairs(left.empty));
                    put_row(Key{part, 2u, 0u}, true, false, left.empty, left.nonempty,
                            StrengthClass::Unknown, bipartite_pairs(left.empty, left.nonempty));
                    put_row(Key{part, 3u, 0u}, false, same_group != 0u, left.nonempty, none,
                            StrengthClass::Allo, clique_pairs(left.nonempty) - same_group);
                }
                else
                {
                    put_row(Key{part, 1u, 0u}, true, false, left.empty, right.all,
                            StrengthClass::Unknown, bipartite_pairs(left.empty, right.all));
                    put_row(Key{part, 2u, 0u}, true, false, left.nonempty, right.empty,
                            StrengthClass::Unknown, bipartite_pairs(left.nonempty, right.empty));
                    put_row(Key{part, 3u, 0u}, true, same_group != 0u, left.nonempty,
                            right.nonempty, StrengthClass::Allo,
                            bipartite_pairs(left.nonempty, right.nonempty) - same_group);
                }
            }
            add(certificate.base_factor_occurrences, all_pairs,
                "TOPVIEW base occurrence count overflow");
            add(certificate.base_unique_pairs, all_pairs, "TOPVIEW base unique count overflow");
            const auto put = [&](PartitionAllFactorKind kind,
                                 const std::vector<std::uint32_t> &left,
                                 const std::vector<std::uint32_t> &right, StrengthClass strength,
                                 std::uint8_t t, std::uint8_t nt, std::uint64_t count)
            {
                row.kind = kind;
                row.left.clear();
                row.right.clear();
                row.left_signs.clear();
                row.right_signs.clear();
                for (auto token : left)
                {
                    row.left.push_back(ids[tokens[token].endpoint]);
                    row.left_signs.push_back(tokens[token].sign);
                }
                for (auto token : right)
                {
                    row.right.push_back(ids[tokens[token].endpoint]);
                    row.right_signs.push_back(tokens[token].sign);
                }
                row.strength = strength;
                row.topology_mask = t;
                row.nontrivial_topology_mask = nt;
                row.represented_pairs = count;
                row.left_reverse = row.right_reverse = false;
                writer.push_factor(row);
                if (count)
                {
                    add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                    add_strength(certificate, strength, count);
                }
            };
            std::sort(pending.begin(), pending.end(),
                      [](const auto &a, const auto &b) { return a.key < b.key; });
            // A row that loses pairs is written as a full cover (no *_except row)
            const auto items_of = [&](const std::vector<std::uint32_t> &list)
            {
                std::vector<CoverEndpoint> items;
                items.reserve(list.size());
                for (auto t : list)
                    items.push_back({ids[tokens[t].endpoint], tokens[t].sign, t});
                return items;
            };
            std::vector<std::uint32_t> cover_left, cover_right;
            for (const auto &item : pending)
            {
                if (item.kind != PartitionAllFactorKind::CliqueExcept &&
                    item.kind != PartitionAllFactorKind::BipartiteExcept)
                {
                    put(item.kind, *item.left, *item.right, item.strength, topology, nontrivial,
                        item.count);
                    continue;
                }
                const unsigned part = std::get<0>(item.key);
                CoverPairs cut;
                for (const auto &[a, b] : removed_pairs)
                {
                    const int pa = part_of(tokens[a].kind, tokens[b].kind);
                    if (pa >= 0 &&
                        key_of(static_cast<unsigned>(pa), tokens[a], tokens[b]) == item.key)
                        cut.emplace_back(std::min(a, b), std::max(a, b));
                }
                std::sort(cut.begin(), cut.end());
                std::uint64_t emitted = 0u;
                const auto emit_piece =
                    [&](const std::vector<CoverEndpoint> &l, const std::vector<CoverEndpoint> &r)
                {
                    emitted += emit_exact_cover(
                        l, r, cut,
                        [&](PartitionAllFactorKind kind, const std::vector<CoverEndpoint> &a,
                            const std::vector<CoverEndpoint> &b, std::uint64_t c)
                        {
                            cover_left.clear();
                            cover_right.clear();
                            for (const auto &e : a)
                                cover_left.push_back(e.index);
                            for (const auto &e : b)
                                cover_right.push_back(e.index);
                            put(kind, cover_left, cover_right, item.strength, topology, nontrivial,
                                c);
                        });
                };
                if (!item.structured)
                {
                    emit_piece(items_of(*item.left),
                               part == 0u ? std::vector<CoverEndpoint>{} : items_of(*item.right));
                }
                else if (part == 0u)
                {
                    // Allobubble clique with no pairs inside one group. Pairs big groups with later tokens, then the single ones
                    const auto &side = sides[part][0];
                    std::vector<std::size_t> big;
                    for (std::size_t g = 0u; g != groups; ++g)
                        if (!grouped.groups[g].empty && side.group[g].size() >= 2u)
                            big.push_back(g);
                    std::vector<std::uint32_t> singles;
                    for (std::size_t g = 0u; g != groups; ++g)
                        if (!grouped.groups[g].empty && side.group[g].size() == 1u)
                            singles.push_back(side.group[g].front());
                    std::sort(singles.begin(), singles.end());
                    for (std::size_t k = 0u; k != big.size(); ++k)
                    {
                        std::vector<std::uint32_t> later = singles;
                        for (std::size_t m = k + 1u; m != big.size(); ++m)
                            later.insert(later.end(), side.group[big[m]].begin(),
                                         side.group[big[m]].end());
                        std::sort(later.begin(), later.end());
                        if (!later.empty())
                            emit_piece(items_of(side.group[big[k]]), items_of(later));
                    }
                    if (singles.size() >= 2u)
                        emit_piece(items_of(singles), {});
                }
                else
                {
                    // Allobubble rows form a bipartite clique without pairs inside one group
                    // Handle the free left tokens first, then each group
                    const auto &l = sides[part][0];
                    const auto &r = sides[part][1];
                    std::vector<std::uint32_t> free_left, others;
                    for (std::size_t g = 0u; g != groups; ++g)
                    {
                        if (grouped.groups[g].empty || l.group[g].empty())
                            continue;
                        if (r.group[g].empty())
                            free_left.insert(free_left.end(), l.group[g].begin(), l.group[g].end());
                    }
                    std::sort(free_left.begin(), free_left.end());
                    if (!free_left.empty() && !r.nonempty.empty())
                        emit_piece(items_of(free_left), items_of(r.nonempty));
                    for (std::size_t g = 0u; g != groups; ++g)
                    {
                        if (grouped.groups[g].empty || l.group[g].empty() || r.group[g].empty())
                            continue;
                        others.clear();
                        for (auto t : r.nonempty)
                            if (group_of(tokens[t].endpoint) != g)
                                others.push_back(t);
                        if (!others.empty())
                            emit_piece(items_of(l.group[g]), items_of(others));
                    }
                }
                if (emitted != item.count)
                    fail("TOPVIEW port clique exact cover count");
            }
            if (!local_factors)
            {
                std::vector<std::uint32_t> a1(1u), b1(1u);
                for (const auto &[a, b] : removed_pairs)
                {
                    const StrengthClass strength =
                        names.classify(ids[tokens[a].endpoint], ids[tokens[b].endpoint]);
                    a1[0] = a;
                    b1[0] = b;
                    put(PartitionAllFactorKind::Exclude, a1, b1, strength, 0u, 0u, 0u);
                }
            }
        }

        void emit_plain_clique_factor(const tv::TopViewRef &view, std::uint64_t clique_index,
                                      TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                      PartitionTopViewMergeCertificate &certificate,
                                      CliqueFactorWorkspace &workspace, bool local_factors,
                                      std::uint8_t topology_filter = tv::known_predicates)
        {
            constexpr std::uint8_t oriented_only =
                static_cast<std::uint8_t>(tv::predicate_superbubble | tv::predicate_ultrabubble);
            const auto cliques = view.cliques();
            auto exceptions = view.clique_exceptions();
            auto clique = cliques.at(clique_index);
            if (!(clique.topology_mask & topology_filter & ~oriented_only))
                return;
            if (view.signed_endpoints() && (clique.flags & tv::clique_two_sep_ports_flag) != 0u)
            {
                if (g_signed_render.on && topology_filter == tv::known_predicates)
                {
                    emit_port_clique_factor(view, clique_index, names, writer, certificate,
                                            workspace, local_factors);
                    return;
                }
            }
            std::uint8_t topology = static_cast<std::uint8_t>(
                clique.topology_mask & topology_filter & static_cast<std::uint8_t>(~oriented_only));
            std::uint8_t nontrivial =
                static_cast<std::uint8_t>(clique.nontrivial_mask & topology_filter &
                                          static_cast<std::uint8_t>(~oriented_only));
            if (topology == 0u || (nontrivial & static_cast<std::uint8_t>(~topology)) != 0u)
            {
                fail("TOPVIEW plain clique topology after orientation split");
            }

            auto &clique_names = workspace.clique_names;
            const bool signed_view = view.signed_endpoints();
            validated_plain_clique_names(view, clique_index, clique_names,
                                         signed_view ? &workspace.clique_signs : nullptr);
            if (!signed_view)
                workspace.clique_signs.clear();
            const std::uint64_t same_rank =
                signed_view ? merge_same_rank_exclusions(exceptions, clique, workspace) : 0u;
            const std::uint64_t all_pairs = choose_two(clique_names.size()) - same_rank;
            add(certificate.base_factor_occurrences, all_pairs,
                "TOPVIEW base occurrence count overflow");
            add(certificate.base_unique_pairs, all_pairs, "TOPVIEW base unique count overflow");

            if (local_factors && clique_names.size() <= 3u &&
                topology_filter == tv::known_predicates)
            {
                emit_small_clique_factor(exceptions, clique, topology, nontrivial, names, writer,
                                         certificate, workspace);
                return;
            }

            auto &grouped = workspace.grouped;
            group_by_profile(clique_names, names, grouped,
                             signed_view ? &workspace.clique_signs : nullptr);
            auto &groups = grouped.groups;

            auto &same_group_exception_counts = workspace.same_group_exception_counts;
            same_group_exception_counts.assign(grouped.active_groups, 0u);
            std::uint64_t allo_cross_exception_count = 0u;
            std::uint64_t empty_empty_exception_count = 0u;
            std::uint64_t empty_nonempty_exception_count = 0u;

            auto &exception_outputs = workspace.exception_outputs;
            exception_outputs.clear();
            exception_outputs.reserve(clique.exceptions_count);
            CoverPairs excluded_pairs;
            excluded_pairs.reserve(clique.exceptions_count);

            tv::CliqueExceptionRecord previous_exception{};
            for (std::uint32_t index = 0u; index != clique.exceptions_count; ++index)
            {
                const auto &exception = exceptions.at(clique.exceptions_begin + index);
                const std::uint8_t inherited =
                    exception.topology_override == tv::topology_mask_inherit
                        ? clique.topology_mask
                        : exception.topology_override;
                std::uint8_t effective = static_cast<std::uint8_t>(
                    inherited & topology_filter & static_cast<std::uint8_t>(~oriented_only));
                std::uint8_t effective_nontrivial =
                    static_cast<std::uint8_t>(exception.nontrivial_mask & topology_filter &
                                              static_cast<std::uint8_t>(~oriented_only));
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count || exception.flags != 0u ||
                    (inherited & static_cast<std::uint8_t>(~clique.topology_mask)) != 0u ||
                    (effective_nontrivial & static_cast<std::uint8_t>(~effective)) != 0u ||
                    (index != 0u &&
                     std::pair{previous_exception.first_index, previous_exception.second_index} >=
                         std::pair{exception.first_index, exception.second_index}))
                {
                    fail("TOPVIEW clique exception factor");
                }
                previous_exception = exception;
                excluded_pairs.emplace_back(exception.first_index, exception.second_index);

                const NameId first = clique_names.at(exception.first_index);
                const NameId second = clique_names.at(exception.second_index);
                const std::size_t first_group =
                    grouped.group_by_input_index.at(exception.first_index);
                const std::size_t second_group =
                    grouped.group_by_input_index.at(exception.second_index);
                const bool first_empty = groups[first_group].empty;
                const bool second_empty = groups[second_group].empty;
                if (first_empty || second_empty)
                {
                    if (first_empty && second_empty)
                    {
                        add(empty_empty_exception_count, 1u,
                            "TOPVIEW empty clique exception count overflow");
                    }
                    else
                    {
                        add(empty_nonempty_exception_count, 1u,
                            "TOPVIEW empty bipartite exception count overflow");
                    }
                }
                else if (first_group == second_group)
                {
                    add(same_group_exception_counts[first_group], 1u,
                        "TOPVIEW same-profile exception count overflow");
                }
                else
                {
                    add(allo_cross_exception_count, 1u,
                        "TOPVIEW allobubble cross exception count overflow");
                }
                // Signed cliques. The two sides of the same node never get a row
                if ((local_factors && effective == 0u) || first == second)
                    continue;
                exception_outputs.push_back(
                    {first, second, effective, effective_nontrivial, names.classify(first, second),
                     signed_view ? workspace.clique_signs.at(exception.first_index)
                                 : std::uint8_t{0u},
                     signed_view ? workspace.clique_signs.at(exception.second_index)
                                 : std::uint8_t{0u}});
            }

            auto push_clique_factor =
                [&](PartitionAllFactorKind kind, const std::vector<NameId> &left,
                    const std::vector<NameId> &right, StrengthClass strength, std::uint64_t count,
                    const std::vector<std::uint8_t> &left_signs = k_no_signs,
                    const std::vector<std::uint8_t> &right_signs = k_no_signs)
            {
                auto &row = workspace.row;
                row.kind = kind;
                row.left = left;
                row.right = right;
                row.left_signs = left_signs;
                row.right_signs = right_signs;
                row.strength = strength;
                row.topology_mask = topology;
                row.nontrivial_topology_mask = nontrivial;
                row.represented_pairs = count;
                writer.push_factor(row);
                add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                add_strength(certificate, strength, count);
            };

            const auto cover_item = [&](std::size_t input_index)
            {
                return CoverEndpoint{clique_names[input_index],
                                     signed_view ? workspace.clique_signs[input_index]
                                                 : std::uint8_t{0u},
                                     static_cast<std::uint32_t>(input_index)};
            };
            const auto push_cover = [&](const std::vector<CoverEndpoint> &left,
                                        const std::vector<CoverEndpoint> &right,
                                        StrengthClass strength, std::uint64_t count)
            {
                std::vector<NameId> l, r;
                std::vector<std::uint8_t> ls, rs;
                const auto emitted = emit_exact_cover(
                    left, right, excluded_pairs,
                    [&](PartitionAllFactorKind kind, const std::vector<CoverEndpoint> &a,
                        const std::vector<CoverEndpoint> &b, std::uint64_t c)
                    {
                        l.clear();
                        r.clear();
                        ls.clear();
                        rs.clear();
                        for (const auto &e : a)
                        {
                            l.push_back(e.id);
                            if (signed_view)
                                ls.push_back(e.sign);
                        }
                        for (const auto &e : b)
                        {
                            r.push_back(e.id);
                            if (signed_view)
                                rs.push_back(e.sign);
                        }
                        push_clique_factor(kind, l, r, strength, c, ls, rs);
                    });
                if (emitted != count)
                    fail("TOPVIEW clique exact cover count");
            };
            const auto group_items = [&](std::size_t group)
            {
                std::vector<CoverEndpoint> items;
                for (std::size_t i = 0u; i != clique_names.size(); ++i)
                    if (grouped.group_by_input_index[i] == group)
                        items.push_back(cover_item(i));
                return items;
            };

            auto &nonempty_names = workspace.nonempty_names;
            auto &empty_names = workspace.empty_names;
            nonempty_names.clear();
            empty_names.clear();
            auto &nonempty_signs = workspace.nonempty_signs;
            auto &empty_signs = workspace.empty_signs;
            nonempty_signs.clear();
            empty_signs.clear();
            nonempty_names.reserve(clique_names.size());
            for (std::size_t input_index = 0u; input_index != clique_names.size(); ++input_index)
            {
                const std::size_t group = grouped.group_by_input_index[input_index];
                if (groups[group].empty)
                {
                    empty_names.push_back(clique_names[input_index]);
                    if (signed_view)
                        empty_signs.push_back(workspace.clique_signs[input_index]);
                }
                else
                {
                    nonempty_names.push_back(clique_names[input_index]);
                    if (signed_view)
                        nonempty_signs.push_back(workspace.clique_signs[input_index]);
                }
            }

            std::uint64_t same_profile_pair_count = 0u;
            for (std::size_t group = 0u; group != grouped.active_groups; ++group)
            {
                if (groups[group].empty)
                    continue;
                const std::uint64_t maximum = choose_two(groups[group].names.size());
                add(same_profile_pair_count, maximum, "TOPVIEW same-profile pair count overflow");
                const std::uint64_t exceptions_in_group = same_group_exception_counts[group];
                if (exceptions_in_group > maximum)
                {
                    fail("TOPVIEW same-profile exception count exceeds group size");
                }
                const std::uint64_t count = maximum - exceptions_in_group;
                if (count == 0u)
                    continue;
                if (exceptions_in_group != 0u)
                {
                    push_cover(group_items(group), {}, StrengthClass::Iso, count);
                    continue;
                }
                static const std::vector<NameId> empty_group;
                push_clique_factor(PartitionAllFactorKind::Clique, groups[group].names, empty_group,
                                   StrengthClass::Iso, count, groups[group].signs);
            }

            if (empty_names.size() >= 2u)
            {
                const std::uint64_t maximum = choose_two(empty_names.size());
                if (empty_empty_exception_count > maximum)
                {
                    fail("TOPVIEW empty clique exception count exceeds group size");
                }
                const std::uint64_t count = maximum - empty_empty_exception_count;
                if (count != 0u && empty_empty_exception_count != 0u)
                {
                    std::vector<CoverEndpoint> items;
                    for (std::size_t i = 0u; i != clique_names.size(); ++i)
                        if (groups[grouped.group_by_input_index[i]].empty)
                            items.push_back(cover_item(i));
                    push_cover(items, {}, StrengthClass::Unknown, count);
                }
                else if (count != 0u)
                {
                    static const std::vector<NameId> empty_group;
                    push_clique_factor(PartitionAllFactorKind::Clique, empty_names, empty_group,
                                       StrengthClass::Unknown, count, empty_signs);
                }
            }

            if (!empty_names.empty() && !nonempty_names.empty())
            {
                const std::uint64_t maximum =
                    multiply_groups(empty_names.size(), nonempty_names.size());
                if (empty_nonempty_exception_count > maximum)
                {
                    fail("TOPVIEW empty/nonempty exception count exceeds group size");
                }
                const std::uint64_t count = maximum - empty_nonempty_exception_count;
                if (count != 0u && empty_nonempty_exception_count != 0u)
                {
                    std::vector<CoverEndpoint> empty_items, nonempty_items;
                    for (std::size_t i = 0u; i != clique_names.size(); ++i)
                        (groups[grouped.group_by_input_index[i]].empty ? empty_items
                                                                       : nonempty_items)
                            .push_back(cover_item(i));
                    push_cover(empty_items, nonempty_items, StrengthClass::Unknown, count);
                }
                else if (count != 0u)
                {
                    push_clique_factor(PartitionAllFactorKind::Bipartite, empty_names,
                                       nonempty_names, StrengthClass::Unknown, count, empty_signs,
                                       nonempty_signs);
                }
            }

            if (nonempty_names.size() >= 2u)
            {
                const std::uint64_t all_nonempty_pairs = choose_two(nonempty_names.size());
                if (same_profile_pair_count > all_nonempty_pairs ||
                    allo_cross_exception_count > all_nonempty_pairs - same_profile_pair_count)
                {
                    fail("TOPVIEW allobubble cross exception count exceeds group size");
                }
                const std::uint64_t allo_cross_pairs = all_nonempty_pairs - same_profile_pair_count;
                const std::uint64_t count = allo_cross_pairs - allo_cross_exception_count;
                if (count != 0u && count == all_nonempty_pairs)
                {
                    static const std::vector<NameId> empty_group;
                    push_clique_factor(PartitionAllFactorKind::Clique, nonempty_names, empty_group,
                                       StrengthClass::Allo, count, nonempty_signs);
                }
                else if (count != 0u)
                {
                    // Allobubble pairs join different groups. Pair big groups with later endpoints first, then the single ones
                    std::vector<std::size_t> size_of(grouped.active_groups, 0u);
                    for (std::size_t i = 0u; i != clique_names.size(); ++i)
                        ++size_of[grouped.group_by_input_index[i]];
                    std::vector<std::size_t> big;
                    for (std::size_t g = 0u; g != grouped.active_groups; ++g)
                        if (!groups[g].empty && size_of[g] >= 2u)
                            big.push_back(g);
                    std::vector<std::size_t> rank_of(grouped.active_groups, big.size());
                    for (std::size_t k = 0u; k != big.size(); ++k)
                        rank_of[big[k]] = k;
                    std::vector<CoverEndpoint> singles, later;
                    for (std::size_t i = 0u; i != clique_names.size(); ++i)
                    {
                        const auto g = grouped.group_by_input_index[i];
                        if (!groups[g].empty && size_of[g] == 1u)
                            singles.push_back(cover_item(i));
                    }
                    std::uint64_t emitted = 0u;
                    for (std::size_t k = 0u; k != big.size(); ++k)
                    {
                        later.clear();
                        for (std::size_t i = 0u; i != clique_names.size(); ++i)
                        {
                            const auto g = grouped.group_by_input_index[i];
                            if (groups[g].empty)
                                continue;
                            if (size_of[g] == 1u || rank_of[g] > k)
                                later.push_back(cover_item(i));
                        }
                        if (later.empty())
                            continue;
                        const auto piece = group_items(big[k]);
                        std::vector<NameId> l, r;
                        std::vector<std::uint8_t> ls, rs;
                        emitted += emit_exact_cover(
                            piece, later, excluded_pairs,
                            [&](PartitionAllFactorKind kind, const std::vector<CoverEndpoint> &a,
                                const std::vector<CoverEndpoint> &b, std::uint64_t c)
                            {
                                l.clear();
                                r.clear();
                                ls.clear();
                                rs.clear();
                                for (const auto &e : a)
                                {
                                    l.push_back(e.id);
                                    if (signed_view)
                                        ls.push_back(e.sign);
                                }
                                for (const auto &e : b)
                                {
                                    r.push_back(e.id);
                                    if (signed_view)
                                        rs.push_back(e.sign);
                                }
                                push_clique_factor(kind, l, r, StrengthClass::Allo, c, ls, rs);
                            });
                    }
                    if (singles.size() >= 2u)
                    {
                        std::vector<NameId> l, r;
                        std::vector<std::uint8_t> ls, rs;
                        emitted += emit_exact_cover(
                            singles, {}, excluded_pairs,
                            [&](PartitionAllFactorKind kind, const std::vector<CoverEndpoint> &a,
                                const std::vector<CoverEndpoint> &b, std::uint64_t c)
                            {
                                l.clear();
                                r.clear();
                                ls.clear();
                                rs.clear();
                                for (const auto &e : a)
                                {
                                    l.push_back(e.id);
                                    if (signed_view)
                                        ls.push_back(e.sign);
                                }
                                for (const auto &e : b)
                                {
                                    r.push_back(e.id);
                                    if (signed_view)
                                        rs.push_back(e.sign);
                                }
                                push_clique_factor(kind, l, r, StrengthClass::Allo, c, ls, rs);
                            });
                    }
                    if (emitted != count)
                        fail("TOPVIEW allobubble clique exact cover count");
                }
            }

            for (const auto &exception : exception_outputs)
            {
                auto &row = workspace.row;
                row.kind = exception.topology == 0u ? PartitionAllFactorKind::Exclude
                                                    : PartitionAllFactorKind::Exception;
                row.left.assign(1u, exception.first);
                row.right.assign(1u, exception.second);
                row.left_signs.clear();
                row.right_signs.clear();
                if (signed_view)
                {
                    row.left_signs.assign(1u, exception.first_sign);
                    row.right_signs.assign(1u, exception.second_sign);
                }
                row.strength = exception.strength;
                row.topology_mask = exception.topology;
                row.nontrivial_topology_mask = exception.nontrivial;
                row.represented_pairs = exception.topology == 0u ? 0u : 1u;
                writer.push_factor(row);
                if (exception.topology != 0u)
                {
                    add(certificate.final_rows, 1u, "TOPVIEW final row count overflow");
                    add_strength(certificate, exception.strength);
                }
            }
        }

        // A small S node with two edges gives one pair but can still have three endpoints.
        // Classify the pair once and keep only the groups the general code would write
        bool emit_native_series_factor(const tv::QuerySmallS3Factor &small, TopViewNamespace &names,
                                       PartitionAllStreamWriter &writer,
                                       PartitionTopViewMergeCertificate &certificate,
                                       CliqueFactorWorkspace &workspace)
        {
            constexpr std::uint8_t mask = tv::predicate_two_sep;
            constexpr std::uint8_t packed = mask | (mask << 4u);
            if (small.mask(0) != packed)
                return false;
            unsigned active = 3u;
            for (unsigned q = 0; q < 3u; ++q)
            {
                if (!small.mask(q + 1u))
                    continue;
                if (small.mask(q + 1u) != packed || active != 3u)
                    return false;
                active = q;
            }
            if (active == 3u)
                return false;
            const auto &ids = small.ranks;
            if (!(ids[0] < ids[1] && ids[1] < ids[2]) || ids[2] >= names.size())
                fail("native series factor rank binding");
            const unsigned a = active == 2u ? 1u : 0u;
            const unsigned b = active == 0u ? 1u : 2u;
            const unsigned c = 3u - a - b;
            const bool ea = names.empty_profile(ids[a]), eb = names.empty_profile(ids[b]);
            unsigned left = (1u << a) | (1u << b), right = 0u;
            auto kind = PartitionAllFactorKind::Clique;
            StrengthClass strength;
            if (ea && eb)
            {
                strength = StrengthClass::Unknown;
                if (names.empty_profile(ids[c]))
                {
                    left = 7u;
                    kind = PartitionAllFactorKind::CliqueExcept;
                }
            }
            else if (ea || eb)
            {
                strength = StrengthClass::Unknown;
                left = 1u << (ea ? a : b);
                right = 1u << (ea ? b : a);
                if (names.empty_profile(ids[c]))
                    left |= 1u << c;
                else
                    right |= 1u << c;
                kind = PartitionAllFactorKind::BipartiteExcept;
            }
            else if (names.same_profile(ids[a], ids[b]))
            {
                strength = StrengthClass::Iso;
                if (names.same_profile(ids[a], ids[c]))
                {
                    left = 7u;
                    kind = PartitionAllFactorKind::CliqueExcept;
                }
            }
            else
            {
                strength = StrengthClass::Allo;
                if (!names.empty_profile(ids[c]))
                {
                    left = 7u;
                    kind = PartitionAllFactorKind::CliqueExcept;
                }
            }
            // A three endpoint *_except row stands for one pair (a, b), so write just that pair
            if (kind == PartitionAllFactorKind::CliqueExcept ||
                kind == PartitionAllFactorKind::BipartiteExcept)
            {
                kind = PartitionAllFactorKind::Exception;
                left = 1u << a;
                right = 1u << b;
            }
            auto &row = workspace.row;
            row.left.clear();
            row.right.clear();
            for (unsigned i = 0; i < 3u; ++i)
            {
                if (left & (1u << i))
                    row.left.push_back(ids[i]);
                if (right & (1u << i))
                    row.right.push_back(ids[i]);
            }
            // In signed ALL output, a series factor is a separation pair, so use '.' signs
            row.left_signs.assign(g_signed_render.on ? row.left.size() : 0u, sign_dot);
            row.right_signs.assign(g_signed_render.on ? row.right.size() : 0u, sign_dot);
            row.kind = kind;
            row.strength = strength;
            row.topology_mask = row.nontrivial_topology_mask = mask;
            row.represented_pairs = 1u;
            writer.push_factor(row);
            add(certificate.final_rows, 1u, "native series final row count overflow");
            add_strength(certificate, strength, 1u);
            return true;
        }

        void emit_clique_range(const tv::TopViewRef &view, std::uint64_t general_begin,
                               std::uint64_t general_end, std::uint64_t small_begin,
                               std::uint64_t small_end, TopViewNamespace &names,
                               PartitionAllStreamWriter &writer,
                               PartitionTopViewMergeCertificate &certificate,
                               std::uint8_t topology_filter = tv::known_predicates)
        {
            // Keep reused scratch small. Bigger cliques use a temporary buffer
            constexpr std::uint32_t reusable_endpoint_limit = 64u;
            const bool local_factors = topology_filter == tv::known_predicates &&
                                       std::getenv("BF_DISABLE_LOCAL_CLIQUE_EMISSION") == nullptr;
            CliqueFactorWorkspace workspace;
            const auto cliques = view.cliques();
            const auto smalls = view.query_small_s3();
            std::uint64_t small_index = small_begin;
            const auto emit_query_s3 = [&]
            {
                auto small = smalls.at(small_index++);
                if (!(small.mask(0) & topology_filter))
                    return;
                // Signed `all` output skips small S node factors, because tree arcs already give these signed pairs
                if (g_signed_render.on && topology_filter == tv::known_predicates)
                    return;
                const auto packed_filter = std::uint32_t(topology_filter | (topology_filter << 4u));
                small.masks &= packed_filter * 0x01010101u;
                if (topology_filter != tv::known_predicates)
                {
                    for (unsigned q = 0; q < 3u; ++q)
                    {
                        const auto packed = small.mask(q + 1u);
                        if (!(packed & 15u))
                            continue;
                        const auto a = small.ranks[q == 2u ? 1u : 0u],
                                   b = small.ranks[q == 0u ? 1u : 2u];
                        const auto strength = names.classify(a, b);
                        writer.push({a, b, strength, static_cast<std::uint8_t>(packed & 15u),
                                     static_cast<std::uint8_t>(packed >> 4u),
                                     invalid_partition_profile_id, invalid_partition_profile_id,
                                     false, false});
                        add(certificate.base_factor_occurrences, 1u,
                            "ALL minimum small occurrences");
                        add(certificate.base_unique_pairs, 1u, "ALL minimum small pairs");
                        add(certificate.final_rows, 1u, "ALL minimum small rows");
                        add_strength(certificate, strength);
                    }
                    return;
                }
                add(certificate.base_factor_occurrences, 3u, "query S3 base occurrences");
                add(certificate.base_unique_pairs, 3u, "query S3 base pairs");
                if (local_factors &&
                    emit_native_series_factor(small, names, writer, certificate, workspace))
                    return;
                std::array<tv::CliqueExceptionRecord, 3> ex{};
                tv::CliqueFactorRecord c;
                c.endpoints_count = 3u;
                c.topology_mask = small.mask(0) & 15u;
                c.nontrivial_mask = small.mask(0) >> 4u;
                for (unsigned q = 0; q < 3u; ++q)
                    if (small.mask(q + 1u) != small.mask(0))
                    {
                        ex[c.exceptions_count++] = {
                            q == 2u ? 1u : 0u, q == 0u ? 1u : 2u,
                            static_cast<std::uint8_t>(small.mask(q + 1u) & 15u),
                            static_cast<std::uint8_t>(small.mask(q + 1u) >> 4u), 0u};
                    }
                workspace.clique_names.assign(small.ranks.begin(), small.ranks.end());
                workspace.clique_signs.assign(view.signed_endpoints() ? 3u : 0u, sign_dot);
                emit_small_clique_factor({ex.data(), c.exceptions_count}, c, c.topology_mask,
                                         c.nontrivial_mask, names, writer, certificate, workspace);
            };
            for (std::uint64_t index = general_begin; index != general_end; ++index)
            {
                // Merge the small and general clique lists in factor order, per index part
                const auto c = cliques.at(index);
                while (small_index < small_end)
                {
                    const auto ranks = smalls.at(small_index).ranks;
                    int comparison = 0;
                    for (unsigned v = 0; v < std::min(3u, c.endpoints_count); ++v)
                    {
                        const auto rank = clique_atom_rank(
                            view, view.clique_endpoints().at(c.endpoints_begin + v));
                        if (ranks[v] != rank)
                        {
                            comparison = ranks[v] < rank ? -1 : 1;
                            break;
                        }
                    }
                    if (!comparison)
                        comparison = c.endpoints_count == 3u ? 0 : c.endpoints_count > 3u ? -1 : 1;
                    if (!comparison)
                        fail("query S3 overlaps a general factor without reduction");
                    if (comparison > 0)
                        break;
                    emit_query_s3();
                }
                if (cliques.at(index).endpoints_count <= reusable_endpoint_limit)
                {
                    emit_plain_clique_factor(view, index, names, writer, certificate, workspace,
                                             local_factors, topology_filter);
                }
                else
                {
                    CliqueFactorWorkspace large_workspace;
                    emit_plain_clique_factor(view, index, names, writer, certificate,
                                             large_workspace, local_factors, topology_filter);
                }
            }
            while (small_index < small_end)
                emit_query_s3();
        }

        void emit_plain_clique_factors(const std::vector<tv::TopViewRef> &views,
                                       TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                       PartitionTopViewMergeCertificate &certificate,
                                       std::uint32_t workers,
                                       std::uint8_t topology_filter = tv::known_predicates)
        {
            const std::uint64_t batch_size =
                std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") ? 4u : 4096u;
            std::uint64_t total = 0u;
            for (const auto &view : views)
            {
                add(total, view.cliques().size, "factor batch count overflow");
                add(total, view.query_small_s3().size, "factor batch count overflow");
            }
            if (workers < 2u || total < batch_size * 2u ||
                std::getenv("BF_DISABLE_PARALLEL_FACTOR_OUTPUT"))
            {
                for (const auto &view : views)
                    emit_clique_range(view, 0u, view.cliques().size, 0u, view.query_small_s3().size,
                                      names, writer, certificate, topology_filter);
                return;
            }
            struct Batch
            {
                std::size_t shard;
                std::uint64_t g0, g1, s0, s1;
            };
            std::vector<Batch> batches;
            for (std::size_t shard = 0; shard < views.size(); ++shard)
            {
                const auto &view = views[shard];
                const auto general = view.cliques();
                const auto smalls = view.query_small_s3();
                // Find each split point by binary search, with no need to build a huge sorted list
                const auto compare = [&](std::uint64_t g, std::uint64_t s)
                {
                    const auto c = general.at(g);
                    const auto ranks = smalls.at(s).ranks;
                    for (unsigned v = 0; v < std::min(3u, c.endpoints_count); ++v)
                    {
                        const auto rank = clique_atom_rank(
                            view, view.clique_endpoints().at(c.endpoints_begin + v));
                        if (rank != ranks[v])
                            return rank < ranks[v] ? -1 : 1;
                    }
                    if (c.endpoints_count == 3u)
                        fail("query S3 overlaps general factor");
                    return c.endpoints_count < 3u ? -1 : 1;
                };
                const auto split = [&](std::uint64_t diagonal)
                {
                    std::uint64_t lo = diagonal > smalls.size ? diagonal - smalls.size : 0u;
                    std::uint64_t hi = std::min(diagonal, general.size);
                    while (lo <= hi)
                    {
                        const auto g = lo + (hi - lo) / 2u, s = diagonal - g;
                        if (g != 0u && s < smalls.size && compare(g - 1u, s) > 0)
                            hi = g - 1u;
                        else if (s != 0u && g < general.size && compare(g, s - 1u) < 0)
                            lo = g + 1u;
                        else
                            return std::pair<std::uint64_t, std::uint64_t>{g, s};
                    }
                    fail("factor merge partition");
                };
                std::uint64_t g = 0u, s = 0u;
                const auto count = general.size + smalls.size;
                for (std::uint64_t begin = 0u; begin < count;)
                {
                    const auto end = begin + std::min(batch_size, count - begin);
                    const auto boundary = split(end);
                    batches.push_back({shard, g, boundary.first, s, boundary.second});
                    g = boundary.first;
                    s = boundary.second;
                    begin = end;
                }
            }
            names.prepare_parallel_profiles();
            std::vector<PartitionTopViewMergeCertificate> partial(batches.size());
            writer.factor_batches(batches.size(), workers,
                                  [&](std::uint64_t index, PartitionAllStreamWriter &output)
                                  {
                                      const auto &b = batches[index];
                                      emit_clique_range(views[b.shard], b.g0, b.g1, b.s0, b.s1,
                                                        names, output, partial[index],
                                                        topology_filter);
                                  });
            for (const auto &c : partial)
            {
                for (auto field : {&PartitionTopViewMergeCertificate::base_factor_occurrences,
                                   &PartitionTopViewMergeCertificate::base_unique_pairs,
                                   &PartitionTopViewMergeCertificate::final_rows,
                                   &PartitionTopViewMergeCertificate::iso_rows,
                                   &PartitionTopViewMergeCertificate::allo_rows,
                                   &PartitionTopViewMergeCertificate::unknown_rows})
                    add(certificate.*field, c.*field, "factor batch merge counter overflow");
            }
        }

        class PairRunFactorizer
        {
          public:
            void push(const StructuralRow &row, StrengthClass strength,
                      PartitionAllStreamWriter &writer,
                      PartitionTopViewMergeCertificate &certificate)
            {
                if (g_signed_render.on)
                {
                    // For signed all output, collect the rows that share a first endpoint (see flush_signed)
                    if (!signed_rows_.empty() && row.key.first != signed_first_)
                        flush_signed(writer, certificate);
                    signed_first_ = row.key.first;
                    signed_rows_.push_back({row.key.second, row.signs, row.topology_mask,
                                            row.nontrivial_mask, strength});
                    return;
                }
                // For signed all output, superbubble rows with the same source and the same sides
                // form one bipartite group
                if (!active_ || row.key.first != first_ ||
                    row.key.first_reverse != first_reverse_ ||
                    row.key.second_reverse != second_reverse_ || row.signs != signs_ ||
                    row.topology_mask != topology_mask_ ||
                    row.nontrivial_mask != nontrivial_mask_ || strength != strength_)
                {
                    flush(writer, certificate);
                    active_ = true;
                    first_ = row.key.first;
                    first_reverse_ = row.key.first_reverse;
                    second_reverse_ = row.key.second_reverse;
                    signs_ = row.signs;
                    topology_mask_ = row.topology_mask;
                    nontrivial_mask_ = row.nontrivial_mask;
                    strength_ = strength;
                    seconds_.clear();
                }
                if (!seconds_.empty() && seconds_.back() >= row.key.second)
                {
                    fail("TOPVIEW pair-run order");
                }
                seconds_.push_back(row.key.second);
            }

            void flush(PartitionAllStreamWriter &writer,
                       PartitionTopViewMergeCertificate &certificate)
            {
                flush_signed(writer, certificate);
                if (!active_)
                    return;
                if (seconds_.empty())
                    fail("empty TOPVIEW pair run");
                if (seconds_.size() == 1u)
                {
                    PartitionAllRow single{first_,
                                           seconds_.front(),
                                           strength_,
                                           topology_mask_,
                                           nontrivial_mask_,
                                           invalid_partition_profile_id,
                                           invalid_partition_profile_id,
                                           first_reverse_,
                                           second_reverse_};
                    single.signs = signs_;
                    writer.push(single);
                }
                else
                {
                    PartitionAllFactorRow factor;
                    factor.kind = PartitionAllFactorKind::Bipartite;
                    factor.left = std::vector<NameId>{first_};
                    factor.right = seconds_;
                    factor.strength = strength_;
                    factor.topology_mask = topology_mask_;
                    factor.nontrivial_topology_mask = nontrivial_mask_;
                    factor.represented_pairs = static_cast<std::uint64_t>(seconds_.size());
                    factor.left_reverse = first_reverse_;
                    factor.right_reverse = second_reverse_;
                    if (g_signed_render.on)
                    {
                        factor.left_signs.assign(1u, first_sign_of(signs_));
                        factor.right_signs.assign(seconds_.size(), second_sign_of(signs_));
                    }
                    writer.push_factor(factor);
                }
                add(certificate.final_rows, seconds_.size(), "TOPVIEW final row count overflow");
                add_strength(certificate, strength_, seconds_.size());
                active_ = false;
                seconds_.clear();
            }

          private:
            // Signed ALL output. Rows with the same first endpoint are grouped by sign, classes and strength
            // A group of two or more rows becomes one bipartite row. Single rows stay pair rows
            struct SignedRow
            {
                NameId second;
                std::uint8_t code, topology, nontrivial;
                StrengthClass strength;
            };
            struct SignedGroup
            {
                std::uint8_t sign, topology, nontrivial;
                StrengthClass strength;
                std::uint32_t rows;
            };
            void flush_signed(PartitionAllStreamWriter &writer,
                              PartitionTopViewMergeCertificate &certificate)
            {
                if (signed_rows_.empty())
                    return;
                const auto represented = [](std::uint64_t count, std::uint8_t topology)
                {
                    return g_signed_render.derive_superbubble_mirrors &&
                                   (topology & tv::predicate_superbubble)
                               ? multiply_groups(count, 2u)
                               : count;
                };
                if (signed_rows_.size() == 1u)
                {
                    const auto &row = signed_rows_.front();
                    PartitionAllRow pair{signed_first_,
                                         row.second,
                                         row.strength,
                                         row.topology,
                                         row.nontrivial,
                                         invalid_partition_profile_id,
                                         invalid_partition_profile_id,
                                         false,
                                         false};
                    pair.signs = row.code;
                    writer.push(pair);
                    const auto count = represented(1u, row.topology);
                    add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                    add_strength(certificate, row.strength, count);
                    signed_rows_.clear();
                    return;
                }
                constexpr std::uint32_t single = std::numeric_limits<std::uint32_t>::max();
                groups_.clear();
                group_of_.assign(signed_rows_.size(), single);
                for (std::size_t i = 0; i != signed_rows_.size(); ++i)
                {
                    const auto &row = signed_rows_[i];
                    if (row.second < signed_first_)
                        continue;
                    const std::uint8_t sign = first_sign_of(row.code);
                    std::uint32_t g = 0u;
                    while (g != groups_.size() &&
                           !(groups_[g].sign == sign && groups_[g].topology == row.topology &&
                             groups_[g].nontrivial == row.nontrivial &&
                             groups_[g].strength == row.strength))
                        ++g;
                    if (g == groups_.size())
                        groups_.push_back({sign, row.topology, row.nontrivial, row.strength, 0u});
                    ++groups_[g].rows;
                    group_of_[i] = g;
                }
                for (std::uint32_t g = 0; g != groups_.size(); ++g)
                {
                    const auto &group = groups_[g];
                    if (group.rows < 2u)
                        continue;
                    auto &factor = factor_;
                    factor.kind = PartitionAllFactorKind::Bipartite;
                    factor.left.assign(1u, signed_first_);
                    factor.left_signs.assign(1u, group.sign);
                    factor.right.clear();
                    factor.right_signs.clear();
                    for (std::size_t i = 0; i != signed_rows_.size(); ++i)
                    {
                        if (group_of_[i] != g)
                            continue;
                        factor.right.push_back(signed_rows_[i].second);
                        factor.right_signs.push_back(second_sign_of(signed_rows_[i].code));
                    }
                    factor.strength = group.strength;
                    factor.topology_mask = group.topology;
                    factor.nontrivial_topology_mask = group.nontrivial;
                    factor.represented_pairs = group.rows;
                    writer.push_factor(factor);
                    const auto count = represented(group.rows, group.topology);
                    add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                    add_strength(certificate, group.strength, count);
                }
                for (std::size_t i = 0; i != signed_rows_.size(); ++i)
                {
                    const auto g = group_of_[i];
                    if (g != single && groups_[g].rows >= 2u)
                        continue;
                    const auto &row = signed_rows_[i];
                    PartitionAllRow pair{signed_first_,
                                         row.second,
                                         row.strength,
                                         row.topology,
                                         row.nontrivial,
                                         invalid_partition_profile_id,
                                         invalid_partition_profile_id,
                                         false,
                                         false};
                    pair.signs = row.code;
                    writer.push(pair);
                    const auto count = represented(1u, row.topology);
                    add(certificate.final_rows, count, "TOPVIEW final row count overflow");
                    add_strength(certificate, row.strength, count);
                }
                signed_rows_.clear();
            }

            bool active_ = false;
            NameId first_ = 0u;
            bool first_reverse_ = false;
            bool second_reverse_ = false;
            std::uint8_t signs_ = 0u;
            std::uint8_t topology_mask_ = 0u;
            std::uint8_t nontrivial_mask_ = 0u;
            StrengthClass strength_ = StrengthClass::Unknown;
            std::vector<NameId> seconds_;
            NameId signed_first_ = 0u;
            std::vector<SignedRow> signed_rows_;
            std::vector<SignedGroup> groups_;
            std::vector<std::uint32_t> group_of_;
            PartitionAllFactorRow factor_;
        };

        // Signed rows for one pair kept by the minimality check, one row per side combination.
        // Without signs there is one row with code 0. Returns the row count (at most 5)
        std::size_t physical_minimum_rows(
            const bf_private_minimality::SparseNativeMinimumJoin::PhysicalCursor *physical,
            NameId first, NameId second,
            std::array<StructuralRow, signed_endpoints::row_slots> &rows,
            const std::uint8_t *certified_combos = nullptr)
        {
            const PartitionAllOrientedKey key{first, second, false, false};
            const bool collector =
                certified_combos &&
                (*certified_combos & signed_endpoints::minimum_combos_present) != 0u;
            if (!physical)
            {
                // The pair is a 2 separation kept by the minimality check.
                // With signed endpoints its sides come from the minimality collector
                if (g_signed_render.on && !collector)
                    fail("certified minimum pair without collector sides");
                const std::uint8_t combos =
                    collector && g_signed_render.on ? *certified_combos & 15u : 0u;
                if (!combos)
                {
                    rows[0] = {key, tv::predicate_two_sep, tv::predicate_two_sep, 0u};
                    return 1u;
                }
                std::size_t count = 0u;
                for (unsigned q = 0u; q != 4u; ++q)
                    if (combos & (1u << q))
                        rows[count++] = {
                            key, tv::predicate_two_sep, tv::predicate_two_sep,
                            signed_endpoints::row_code((q & 2u) != 0u, (q & 1u) != 0u)};
                return count;
            }
            const auto &value = physical->value();
            if (!g_signed_render.on)
            {
                rows[0] = {key, value.topology_mask, value.nontrivial_topology_mask, 0u};
                return 1u;
            }
            const auto &sides = physical->sides();
            const bool two_sep = (value.topology_mask & tv::predicate_two_sep) != 0u;
            const bool two_sep_nontrivial =
                (value.nontrivial_topology_mask & tv::predicate_two_sep) != 0u;
            const std::uint8_t combos = !two_sep ? std::uint8_t{0u}
                                        : collector
                                            ? static_cast<std::uint8_t>(*certified_combos & 15u)
                                            : sides.two_sep_combos;
            std::size_t count = 0u;
            // Code 0 means a separation pair with no sign combination, or some other class (not expected)
            std::uint8_t sideless = static_cast<std::uint8_t>(
                value.topology_mask & ~(signed_predicates | tv::predicate_two_sep));
            std::uint8_t sideless_nontrivial = static_cast<std::uint8_t>(
                value.nontrivial_topology_mask & ~(signed_predicates | tv::predicate_two_sep));
            if (two_sep && !combos)
            {
                sideless |= tv::predicate_two_sep;
                if (two_sep_nontrivial)
                    sideless_nontrivial |= tv::predicate_two_sep;
            }
            if ((value.topology_mask & tv::predicate_snarl) != 0u && sides.snarl_present == 0u)
                fail("signed minimum snarl class without sides");
            if (sideless)
                rows[count++] = {key, sideless, sideless_nontrivial, 0u};
            for (unsigned q = 0u; q != 4u; ++q)
            {
                const unsigned bit = 1u << q;
                std::uint8_t t = 0u, n = 0u;
                if (combos & bit)
                {
                    t |= tv::predicate_two_sep;
                    if (two_sep_nontrivial)
                        n |= tv::predicate_two_sep;
                }
                if (value.topology_mask & tv::predicate_snarl)
                {
                    if (sides.snarl_present & bit)
                        t |= tv::predicate_snarl;
                    if (sides.snarl_nontrivial & bit)
                        n |= tv::predicate_snarl;
                }
                if (t)
                    rows[count++] = {key, t, n,
                                     signed_endpoints::row_code((q & 2u) != 0u, (q & 1u) != 0u)};
            }
            return count;
        }

        // Merges the minimal pairs with the snarl rows. Cliques are written elsewhere
        class AllMinimumBaseStream
        {
          public:
            AllMinimumBaseStream(const std::vector<tv::TopViewRef> &views,
                                 const bf_private_minimality::SparseNativeMinimumJoin *join,
                                 const std::vector<std::pair<NameId, NameId>> &selected,
                                 PartitionTopViewMergeCertificate &certificate, bool expanded,
                                 const std::vector<InputRange> *native_ranges = nullptr,
                                 std::size_t begin = 0,
                                 std::size_t end = std::numeric_limits<std::size_t>::max(),
                                 const std::vector<std::uint8_t> *certified_combos = nullptr)
                : native_(views, certificate, expanded, expanded, native_ranges,
                          tv::predicate_snarl),
                  selected_(selected), certified_combos_(certified_combos), position_(begin),
                  end_(end == std::numeric_limits<std::size_t>::max() ? selected.size() : end),
                  certificate_(certificate)
            {
                if (begin > end_ || end_ > selected.size())
                    fail("invalid certified minimum stream interval");
                if (certified_combos_ && certified_combos_->size() != selected.size())
                    fail("certified minimum combinations binding");
                if (join)
                    physical_.emplace(*join, selected, begin, end);
                advance();
            }
            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("ALL minimum base cursor at end");
                return current_;
            }
            void advance()
            {
                if (pending_index_ == pending_count_ && position_ != end_)
                {
                    const auto &pair = selected_[position_];
                    pending_count_ = physical_minimum_rows(
                        physical_ ? &*physical_ : nullptr, pair.first, pair.second, pending_,
                        certified_combos_ ? &(*certified_combos_)[position_] : nullptr);
                    pending_index_ = 0u;
                    if (physical_)
                        physical_->advance();
                    ++position_;
                }
                const bool have_physical = pending_index_ < pending_count_;
                if (native_.empty() && !have_physical)
                {
                    empty_ = true;
                    return;
                }
                const bool use_native =
                    !native_.empty() &&
                    (!have_physical || !row_less(pending_[pending_index_], native_.value()));
                if (use_native)
                {
                    current_ = native_.value();
                    native_.advance();
                }
                else
                    current_ = pending_[pending_index_];
                if (have_physical && same_row_key(pending_[pending_index_], current_))
                {
                    // For signed all output, keep only the separation pair bits here.
                    // Snarl bits and sides come from the snarls
                    const auto &physical = pending_[pending_index_];
                    const std::uint8_t keep = g_signed_render.on
                                                  ? static_cast<std::uint8_t>(~signed_predicates)
                                                  : std::uint8_t{0xffu};
                    current_.topology_mask |= physical.topology_mask & keep;
                    current_.nontrivial_mask |= physical.nontrivial_mask & keep;
                    // A signed pair can give several rows, so count it once, at its first row
                    if (!use_native && pending_index_ == 0u)
                        add(certificate_.base_unique_pairs, 1u, "ALL minimum physical pairs");
                    ++pending_index_;
                    add(certificate_.base_factor_occurrences, 1u,
                        "ALL minimum physical occurrences");
                }
                empty_ = false;
            }

          private:
            BaseStream native_;
            const std::vector<std::pair<NameId, NameId>> &selected_;
            const std::vector<std::uint8_t> *certified_combos_ = nullptr;
            std::size_t position_;
            std::size_t end_;
            std::optional<bf_private_minimality::SparseNativeMinimumJoin::PhysicalCursor> physical_;
            PartitionTopViewMergeCertificate &certificate_;
            std::array<StructuralRow, signed_endpoints::row_slots> pending_{};
            std::size_t pending_count_ = 0u, pending_index_ = 0u;
            StructuralRow current_{};
            bool empty_ = true;
        };

        // Signed minimality output for isobubbles and allobubbles.
        // Gives all classes of each selected pair, sorted by key and code
        class SignedMinimumPairStream
        {
          public:
            SignedMinimumPairStream(const bf_private_minimality::SparseNativeMinimumJoin &join,
                                    const std::vector<std::pair<NameId, NameId>> &selected,
                                    PartitionTopViewMergeCertificate &certificate,
                                    std::size_t begin, std::size_t end,
                                    const std::vector<std::uint8_t> *combos = nullptr)
                : selected_(selected), combos_(combos), position_(begin), end_(end),
                  certificate_(certificate)
            {
                if (begin > end || end > selected.size())
                    fail("signed minimum stream interval");
                if (combos_ && combos_->size() != selected.size())
                    fail("signed minimum combinations binding");
                if (begin != end)
                    physical_.emplace(join, selected, begin, end);
                advance();
            }
            bool empty() const noexcept { return empty_; }
            const StructuralRow &value() const
            {
                if (empty_)
                    fail("signed minimum cursor at end");
                return current_;
            }
            void advance()
            {
                if (index_ == count_)
                {
                    if (position_ == end_)
                    {
                        empty_ = true;
                        return;
                    }
                    const auto &pair = selected_[position_];
                    count_ = physical_minimum_rows(&*physical_, pair.first, pair.second, rows_,
                                                   combos_ ? &(*combos_)[position_] : nullptr);
                    index_ = 0u;
                    physical_->advance();
                    ++position_;
                    add(certificate_.base_factor_occurrences, count_, "signed minimum occurrences");
                    add(certificate_.base_unique_pairs, count_, "signed minimum pairs");
                }
                current_ = rows_[index_++];
                empty_ = false;
            }

          private:
            const std::vector<std::pair<NameId, NameId>> &selected_;
            const std::vector<std::uint8_t> *combos_ = nullptr;
            std::size_t position_ = 0u, end_ = 0u;
            std::optional<bf_private_minimality::SparseNativeMinimumJoin::PhysicalCursor> physical_;
            PartitionTopViewMergeCertificate &certificate_;
            std::array<StructuralRow, signed_endpoints::row_slots> rows_{};
            std::size_t count_ = 0u, index_ = 0u;
            StructuralRow current_{};
            bool empty_ = true;
        };

        // For signed `all` output. Rows of one pair stay together. Classes with the same sides
        // (and same direction for a superbubble) share a row. Code 0 ('.') means no sides
        template <bool Expanded, class Sink, class Base>
        void stream_signed_final_rows(Base &base, OrientedStream &oriented, TopViewNamespace &names,
                                      Sink &writer, PartitionTopViewMergeCertificate &certificate,
                                      std::uint64_t first_begin, std::uint64_t first_end)
        {
            PairRunFactorizer pair_runs;
            PartitionAllOrientedKey previous{};
            bool have_previous = false;
            std::array<std::uint8_t, signed_endpoints::row_slots> topology{}, nontrivial{};
            std::array<bool, signed_endpoints::row_slots> from_base{};
            const auto emit = [&](const PartitionAllOrientedKey &key, std::uint8_t code,
                                  std::uint8_t t, std::uint8_t n, StrengthClass strength)
            {
                if (!tv::valid_topology_masks(t, n))
                    fail("TOPVIEW signed final topology masks");
                if constexpr (Expanded)
                {
                    PartitionAllRow row{key.first,
                                        key.second,
                                        strength,
                                        t,
                                        n,
                                        invalid_partition_profile_id,
                                        invalid_partition_profile_id,
                                        false,
                                        false};
                    row.signs = code;
                    writer.push(row);
                    add(certificate.final_rows, 1u, "expanded final row count overflow");
                    add_strength(certificate, strength);
                }
                else
                {
                    pair_runs.push(StructuralRow{key, t, n, code}, strength, writer, certificate);
                }
            };
            while (!base.empty() || !oriented.empty())
            {
                PartitionAllOrientedKey key;
                if (base.empty())
                    key = oriented.value().key;
                else if (oriented.empty() || !(oriented.value().key < base.value().key))
                    key = base.value().key;
                else
                    key = oriented.value().key;
                topology.fill(0u);
                nontrivial.fill(0u);
                from_base.fill(false);
                while (!base.empty() && base.value().key == key)
                {
                    const StructuralRow row = base.value();
                    base.advance();
                    if (row.signs > 4u)
                        fail("TOPVIEW signed base row code");
                    topology[row.signs] |= row.topology_mask;
                    nontrivial[row.signs] |= row.nontrivial_mask;
                    from_base[row.signs] = true;
                }
                while (!oriented.empty() && oriented.value().key == key)
                {
                    const StructuralRow row = oriented.value();
                    oriented.advance();
                    if (!signed_endpoints::valid_row_signs(row.signs) ||
                        signed_endpoints::row_sides(row.signs) == 0u)
                        fail("TOPVIEW signed relation row code");
                    if (from_base[row.signs])
                        add(certificate.exact_key_merges, 1u, "TOPVIEW exact merge count overflow");
                    topology[row.signs] |= row.topology_mask;
                    nontrivial[row.signs] |= row.nontrivial_mask;
                }
                if (have_previous && !(previous < key))
                    fail("TOPVIEW final row order");
                if (key.first < first_begin || key.first >= first_end)
                    fail("TOPVIEW row outside first-endpoint partition");
                // A superbubble only row is keyed (source, sink), so first > second is allowed
                bool superbubble_only = true;
                for (std::uint8_t code = 0u; code != signed_endpoints::row_slots; ++code)
                    superbubble_only =
                        superbubble_only &&
                        (topology[code] == 0u || topology[code] == tv::predicate_superbubble);
                if (key.first_reverse || key.second_reverse || key.first == key.second ||
                    (key.first > key.second &&
                     (g_signed_render.derive_superbubble_mirrors || !superbubble_only)))
                    fail("TOPVIEW signed row key");
                if (topology[0] & signed_predicates)
                    fail("TOPVIEW sideless row carries a bubble class");
                const StrengthClass strength = names.classify(key.first, key.second);
                for (std::uint8_t code = 0u; code != signed_endpoints::row_slots; ++code)
                    if (topology[code])
                        emit(key, code, topology[code], nontrivial[code], strength);
                previous = key;
                have_previous = true;
            }
            if constexpr (!Expanded)
                pair_runs.flush(writer, certificate);
        }

        template <bool Expanded = false, class Sink = PartitionAllStreamWriter,
                  class Base = BaseStream>
        void stream_final_rows(Base &base, OrientedStream &oriented, TopViewNamespace &names,
                               Sink &writer, PartitionTopViewMergeCertificate &certificate,
                               std::uint64_t first_begin = 0u,
                               std::uint64_t first_end = std::uint64_t{1} << 32u)
        {
            if (g_signed_render.on)
            {
                stream_signed_final_rows<Expanded>(base, oriented, names, writer, certificate,
                                                   first_begin, first_end);
                return;
            }
            constexpr std::uint8_t oriented_only =
                static_cast<std::uint8_t>(tv::predicate_superbubble | tv::predicate_ultrabubble);
            PairRunFactorizer pair_runs;
            PartitionAllOrientedKey previous{};
            bool have_previous = false;
            while (!base.empty() || !oriented.empty())
            {
                StructuralRow row;
                const bool use_base = oriented.empty() ||
                                      (!base.empty() && !(oriented.value().key < base.value().key));
                if (use_base)
                {
                    row = base.value();
                    base.advance();
                    row.topology_mask = static_cast<std::uint8_t>(
                        row.topology_mask & static_cast<std::uint8_t>(~oriented_only));
                    row.nontrivial_mask = static_cast<std::uint8_t>(
                        row.nontrivial_mask & static_cast<std::uint8_t>(~oriented_only));
                    if (row.topology_mask == 0u)
                    {
                        fail("TOPVIEW base row became empty after orientation split");
                    }
                    if (!oriented.empty() && oriented.value().key == row.key)
                    {
                        row.topology_mask = static_cast<std::uint8_t>(
                            row.topology_mask | oriented.value().topology_mask);
                        row.nontrivial_mask = static_cast<std::uint8_t>(
                            row.nontrivial_mask | oriented.value().nontrivial_mask);
                        oriented.advance();
                        add(certificate.exact_key_merges, 1u, "TOPVIEW exact merge count overflow");
                    }
                }
                else
                {
                    row = oriented.value();
                    oriented.advance();
                }
                if (have_previous && !(previous < row.key))
                {
                    fail("TOPVIEW final row order");
                }
                if (row.key.first < first_begin || row.key.first >= first_end)
                    fail("TOPVIEW row outside first-endpoint partition");
                if (!tv::valid_topology_masks(row.topology_mask, row.nontrivial_mask))
                {
                    fail("TOPVIEW final topology masks");
                }
                const StrengthClass strength = names.classify(row.key.first, row.key.second);
                if constexpr (Expanded)
                {
                    writer.push({row.key.first, row.key.second, strength, row.topology_mask,
                                 row.nontrivial_mask, invalid_partition_profile_id,
                                 invalid_partition_profile_id, row.key.first_reverse,
                                 row.key.second_reverse});
                    add(certificate.final_rows, 1u, "expanded final row count overflow");
                    add_strength(certificate, strength);
                }
                else
                {
                    pair_runs.push(row, strength, writer, certificate);
                }
                previous = row.key;
                have_previous = true;
            }
            if constexpr (!Expanded)
                pair_runs.flush(writer, certificate);
        }

        void emit_partitioned_pair_rows(const std::vector<tv::TopViewRef> &views,
                                        TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                        PartitionTopViewMergeCertificate &certificate,
                                        std::uint32_t workers)
        {
            std::uint64_t rows = 0u;
            for (const auto &view : views)
            {
                add(rows, view.pair_factors().size, "pair partition count");
                add(rows, view.oriented_relations().size, "pair partition count");
            }
            const std::uint64_t width = std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") ? 4u : 4096u;
            if (workers < 2u || rows < width * 2u || std::getenv("BF_DISABLE_PARALLEL_PAIR_OUTPUT"))
            {
                BaseStream base(views, certificate, false, false);
                OrientedStream oriented(views, certificate);
                stream_final_rows(base, oriented, names, writer, certificate);
                return;
            }
            // Never split a batch in the middle of a factor run (same first endpoint).
            // Keep range data under 8 MiB, and avoid many empty batches for index parts with few rows
            constexpr std::uint64_t range_budget = 8u << 20u;
            const auto range_slots = range_budget / (2u * sizeof(InputRange));
            const auto shard_limited_batches =
                views.size() > range_slots ? 0u
                                           : range_slots / std::max<std::size_t>(1u, views.size());
            if (shard_limited_batches < 2u)
            {
                BaseStream base(views, certificate, false, false);
                OrientedStream oriented(views, certificate);
                stream_final_rows(base, oriented, names, writer, certificate);
                return;
            }
            const auto count = std::max<std::uint64_t>(
                1u,
                std::min<std::uint64_t>(std::min<std::uint64_t>((names.size() + width - 1u) / width,
                                                                std::uint64_t{workers} * 512u),
                                        shard_limited_batches));
            struct Batch
            {
                std::uint64_t begin, end;
                std::vector<InputRange> pairs, oriented;
            };
            std::vector<Batch> batches;
            batches.reserve(count);
            for (const auto &view : views)
            {
                count_base_catalogue(view, certificate, false);
                add(certificate.oriented_relations, view.oriented_relations().size,
                    "TOPVIEW relation count overflow");
            }
            for (std::uint64_t i = 0u; i < count; ++i)
            {
                Batch batch{names.size() * i / count, names.size() * (i + 1u) / count, {}, {}};
                for (std::size_t shard = 0u; shard < views.size(); ++shard)
                {
                    const auto &view = views[shard];
                    const auto split = [&](const auto &values)
                    {
                        if (i + 1u == count)
                            return values.size;
                        std::uint64_t low = 0u, high = values.size;
                        while (low < high)
                        {
                            const auto mid = low + (high - low) / 2u;
                            const auto rank = view.endpoint_rank(values.at(mid).first_atom);
                            if (rank < batch.end)
                                low = mid + 1u;
                            else
                                high = mid;
                        }
                        return low;
                    };
                    const auto pb = i ? batches.back().pairs[shard].second : 0u;
                    const auto ob = i ? batches.back().oriented[shard].second : 0u;
                    batch.pairs.emplace_back(pb, split(view.pair_factors()));
                    const auto oriented_split = [&]
                    {
                        const auto rows = oriented_row_count(view, shard);
                        if (i + 1u == count)
                            return rows;
                        std::uint64_t low = 0u, high = rows;
                        while (low < high)
                        {
                            const auto mid = low + (high - low) / 2u;
                            if (oriented_row_first(view, shard, mid) < batch.end)
                                low = mid + 1u;
                            else
                                high = mid;
                        }
                        return low;
                    };
                    batch.oriented.emplace_back(ob, oriented_split());
                }
                batches.push_back(std::move(batch));
            }
            names.prepare_parallel_profiles();
            std::vector<PartitionTopViewMergeCertificate> partial(count);
            writer.ordered_row_batches(count, workers,
                                       [&](std::uint64_t index, PartitionAllStreamWriter &output)
                                       {
                                           const auto &batch = batches[index];
                                           auto &c = partial[index];
                                           BaseStream base(views, c, false, false, &batch.pairs);
                                           OrientedStream oriented(views, c, &batch.oriented);
                                           stream_final_rows(base, oriented, names, output, c,
                                                             batch.begin, batch.end);
                                       });
            for (const auto &c : partial)
            {
                for (auto field : {&PartitionTopViewMergeCertificate::base_factor_occurrences,
                                   &PartitionTopViewMergeCertificate::base_unique_pairs,
                                   &PartitionTopViewMergeCertificate::oriented_unique_rows,
                                   &PartitionTopViewMergeCertificate::exact_key_merges,
                                   &PartitionTopViewMergeCertificate::final_rows,
                                   &PartitionTopViewMergeCertificate::iso_rows,
                                   &PartitionTopViewMergeCertificate::allo_rows,
                                   &PartitionTopViewMergeCertificate::unknown_rows})
                    add(certificate.*field, c.*field, "pair partition merge counter overflow");
                certificate.peak_factor_heap_entries =
                    std::max(certificate.peak_factor_heap_entries, c.peak_factor_heap_entries);
            }
        }

        // Split at first endpoint boundaries, so no sort or full output buffer is needed
        void emit_all_minimum_pair_rows(const std::vector<tv::TopViewRef> &views,
                                        const bf_private_minimality::SparseNativeMinimumJoin *join,
                                        const std::vector<std::pair<NameId, NameId>> &selected,
                                        TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                        PartitionTopViewMergeCertificate &certificate,
                                        std::uint32_t workers,
                                        const std::vector<std::uint8_t> *certified_combos = nullptr)
        {
            std::uint64_t rows = selected.size();
            for (const auto &view : views)
            {
                add(rows, view.pair_factors().size, "ALL minimum pair partition count");
                add(rows, view.oriented_relations().size, "ALL minimum relation partition count");
            }
            constexpr std::uint64_t range_budget = 8u << 20u;
            const auto batch_bytes =
                2u * sizeof(InputRange) * views.size() + 4u * sizeof(std::uint64_t);
            const auto max_batches = range_budget / batch_bytes;
            const bool testing_batches = std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") != nullptr;
            const auto width = testing_batches ? 4u : 4096u;
            const bool parallel = workers > 1u && rows >= (testing_batches ? 1u : 32768u) &&
                                  max_batches >= 2u &&
                                  !std::getenv("BF_DISABLE_PARALLEL_PAIR_OUTPUT");
            if (!parallel)
            {
                AllMinimumBaseStream base(views, join, selected, certificate, false, nullptr, 0u,
                                          std::numeric_limits<std::size_t>::max(),
                                          certified_combos);
                OrientedStream oriented(views, certificate, nullptr,
                                        tv::known_predicates & ~tv::predicate_two_sep);
                stream_final_rows(base, oriented, names, writer, certificate);
                return;
            }
            const auto count = std::max<std::uint64_t>(
                1u, std::min<std::uint64_t>(
                        max_batches, std::min<std::uint64_t>((names.size() + width - 1u) / width,
                                                             std::uint64_t(workers) * 512u)));
            std::cerr << "[minimality] output=all-native-union-batches batches=" << count
                      << " workers=" << workers << '\n';
            struct Batch
            {
                std::uint64_t begin, end;
                std::size_t selected_begin, selected_end;
                std::vector<InputRange> pairs, oriented;
            };
            std::vector<Batch> batches;
            batches.reserve(count);
            for (const auto &view : views)
            {
                count_base_catalogue(view, certificate, false);
                add(certificate.oriented_relations, view.oriented_relations().size,
                    "ALL minimum relation catalogue");
            }
            for (std::uint64_t i = 0; i < count; ++i)
            {
                Batch batch{
                    names.size() * i / count, names.size() * (i + 1u) / count, 0u, 0u, {}, {}};
                batch.selected_begin = i ? batches.back().selected_end : 0u;
                batch.selected_end = static_cast<std::size_t>(
                    std::lower_bound(selected.begin(), selected.end(), batch.end,
                                     [](const auto &pair, std::uint64_t rank)
                                     { return pair.first < rank; }) -
                    selected.begin());
                for (std::size_t shard = 0; shard < views.size(); ++shard)
                {
                    const auto &view = views[shard];
                    const auto split = [&](const auto &values)
                    {
                        std::uint64_t lo = 0, hi = values.size;
                        while (lo < hi)
                        {
                            const auto mid = lo + (hi - lo) / 2u;
                            if (view.endpoint_rank(values.at(mid).first_atom) < batch.end)
                                lo = mid + 1u;
                            else
                                hi = mid;
                        }
                        return lo;
                    };
                    batch.pairs.emplace_back(i ? batches.back().pairs[shard].second : 0u,
                                             split(view.pair_factors()));
                    const auto oriented_split = [&]
                    {
                        std::uint64_t lo = 0, hi = oriented_row_count(view, shard);
                        while (lo < hi)
                        {
                            const auto mid = lo + (hi - lo) / 2u;
                            if (oriented_row_first(view, shard, mid) < batch.end)
                                lo = mid + 1u;
                            else
                                hi = mid;
                        }
                        return lo;
                    };
                    batch.oriented.emplace_back(i ? batches.back().oriented[shard].second : 0u,
                                                oriented_split());
                }
                batches.push_back(std::move(batch));
            }
            names.prepare_parallel_profiles();
            std::vector<PartitionTopViewMergeCertificate> partial(count);
            writer.ordered_row_batches(
                count, workers,
                [&](std::uint64_t index, PartitionAllStreamWriter &output)
                {
                    const auto &batch = batches[index];
                    auto &c = partial[index];
                    AllMinimumBaseStream base(views, join, selected, c, false, &batch.pairs,
                                              batch.selected_begin, batch.selected_end,
                                              certified_combos);
                    OrientedStream oriented(views, c, &batch.oriented,
                                            tv::known_predicates & ~tv::predicate_two_sep);
                    stream_final_rows(base, oriented, names, output, c, batch.begin, batch.end);
                });
            for (const auto &c : partial)
            {
                for (auto field : {&PartitionTopViewMergeCertificate::base_factor_occurrences,
                                   &PartitionTopViewMergeCertificate::base_unique_pairs,
                                   &PartitionTopViewMergeCertificate::oriented_unique_rows,
                                   &PartitionTopViewMergeCertificate::exact_key_merges,
                                   &PartitionTopViewMergeCertificate::final_rows,
                                   &PartitionTopViewMergeCertificate::iso_rows,
                                   &PartitionTopViewMergeCertificate::allo_rows,
                                   &PartitionTopViewMergeCertificate::unknown_rows})
                    add(certificate.*field, c.*field, "ALL minimum batch merge counter");
                certificate.peak_factor_heap_entries =
                    std::max(certificate.peak_factor_heap_entries, c.peak_factor_heap_entries);
            }
        }

        // For the signed isobubble or allobubble minimum, write only the rows of the selected pairs
        void emit_minimum_selection_rows(const std::vector<tv::TopViewRef> &views,
                                         const bf_private_minimality::SparseNativeMinimumJoin &join,
                                         const std::vector<std::pair<NameId, NameId>> &selected,
                                         TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                         PartitionTopViewMergeCertificate &certificate,
                                         std::uint32_t workers,
                                         const std::vector<std::uint8_t> *combos = nullptr)
        {
            if (!g_signed_relations || g_signed_relations->size() != views.size())
                fail("signed minimum relations binding");
            SignedRelationTable restricted(views.size());
            for (std::size_t shard = 0u; shard != views.size(); ++shard)
            {
                for (const auto &row : (*g_signed_relations)[shard])
                {
                    const std::pair<NameId, NameId> bare{std::min(row.first, row.second),
                                                         std::max(row.first, row.second)};
                    if (std::binary_search(selected.begin(), selected.end(), bare))
                        restricted[shard].push_back(row);
                }
            }
            constexpr std::uint8_t relation_filter = tv::known_predicates & ~tv::predicate_two_sep;
            const bool testing_batches = std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") != nullptr;
            const std::uint64_t width = testing_batches ? 4u : 4096u;
            const bool parallel = workers > 1u &&
                                  selected.size() >= (testing_batches ? 1u : 32768u) &&
                                  !std::getenv("BF_DISABLE_PARALLEL_PAIR_OUTPUT");
            if (!parallel)
            {
                SignedMinimumPairStream base(join, selected, certificate, 0u, selected.size(),
                                             combos);
                OrientedStream oriented(views, certificate, nullptr, relation_filter, &restricted);
                stream_final_rows<true>(base, oriented, names, writer, certificate);
                return;
            }
            const auto count = std::max<std::uint64_t>(
                1u, std::min<std::uint64_t>((names.size() + width - 1u) / width,
                                            std::uint64_t(workers) * 512u));
            struct Batch
            {
                std::uint64_t begin, end;
                std::size_t selected_begin, selected_end;
                std::vector<InputRange> oriented;
            };
            std::vector<Batch> batches;
            batches.reserve(count);
            for (std::uint64_t i = 0; i < count; ++i)
            {
                Batch batch{names.size() * i / count, names.size() * (i + 1u) / count, 0u, 0u, {}};
                batch.selected_begin = i ? batches.back().selected_end : 0u;
                batch.selected_end = static_cast<std::size_t>(
                    std::lower_bound(selected.begin(), selected.end(), batch.end,
                                     [](const auto &pair, std::uint64_t rank)
                                     { return pair.first < rank; }) -
                    selected.begin());
                for (std::size_t shard = 0; shard < views.size(); ++shard)
                {
                    const auto &rows = restricted[shard];
                    const auto split = static_cast<std::uint64_t>(
                        std::lower_bound(rows.begin(), rows.end(), batch.end,
                                         [](const SignedRelationRow &row, std::uint64_t rank)
                                         { return row.first < rank; }) -
                        rows.begin());
                    batch.oriented.emplace_back(i ? batches.back().oriented[shard].second : 0u,
                                                split);
                }
                batches.push_back(std::move(batch));
            }
            for (const auto &view : views)
                add(certificate.oriented_relations, view.oriented_relations().size,
                    "minimum native oriented catalogue count");
            names.prepare_parallel_profiles();
            std::vector<PartitionTopViewMergeCertificate> partial(count);
            writer.ordered_row_batches(count, workers,
                                       [&](std::uint64_t index, PartitionAllStreamWriter &output)
                                       {
                                           const auto &batch = batches[index];
                                           auto &c = partial[index];
                                           SignedMinimumPairStream base(join, selected, c,
                                                                        batch.selected_begin,
                                                                        batch.selected_end, combos);
                                           OrientedStream oriented(views, c, &batch.oriented,
                                                                   relation_filter, &restricted);
                                           stream_final_rows<true>(base, oriented, names, output, c,
                                                                   batch.begin, batch.end);
                                       });
            for (const auto &c : partial)
            {
                for (auto field : {&PartitionTopViewMergeCertificate::base_factor_occurrences,
                                   &PartitionTopViewMergeCertificate::base_unique_pairs,
                                   &PartitionTopViewMergeCertificate::oriented_unique_rows,
                                   &PartitionTopViewMergeCertificate::exact_key_merges,
                                   &PartitionTopViewMergeCertificate::final_rows,
                                   &PartitionTopViewMergeCertificate::iso_rows,
                                   &PartitionTopViewMergeCertificate::allo_rows,
                                   &PartitionTopViewMergeCertificate::unknown_rows})
                    add(certificate.*field, c.*field, "signed minimum batch merge counter");
            }
        }

        void stream_factorized_rows(const std::vector<tv::TopViewRef> &views,
                                    TopViewNamespace &names, PartitionAllStreamWriter &writer,
                                    PartitionTopViewMergeCertificate &certificate,
                                    std::uint32_t workers)
        {
            ReloadPhaseTimer timer;
            if (bubblefinder::stats::query_expanded_pairs)
            {
                BaseStream base(views, certificate, true, true);
                OrientedStream oriented(views, certificate);
                stream_final_rows<true>(base, oriented, names, writer, certificate);
                bubblefinder::stats::query_expanded_pair_output_completed = true;
                timer.mark("explicit_pair_rows");
                return;
            }
            emit_partitioned_pair_rows(views, names, writer, certificate, workers);
            timer.mark("pair_and_oriented_rows");
            emit_plain_clique_factors(views, names, writer, certificate, workers);
            timer.mark("clique_rows");
        }

        // Same merge as the pair list export, but only counts pairs
        struct UniquePairCounter
        {
            CompactSelection selection;
            bool include_trivial;
            std::uint64_t count = 0;
            void push(const PartitionAllRow &row)
            {
                if ((include_trivial ? row.topology_mask : row.nontrivial_topology_mask) == 0)
                    return;
                if (selection == CompactSelection::Iso && row.strength != StrengthClass::Iso)
                    return;
                if (selection == CompactSelection::Allo && row.strength != StrengthClass::Allo)
                    return;
                if (selection == CompactSelection::Haplo && row.strength != StrengthClass::Iso &&
                    row.strength != StrengthClass::Allo)
                    return;
                add(count, 1, "unique pair count overflow");
            }
        };

        // Swap the combination set when the two endpoints swap. Keep the flag bits
        std::uint8_t transpose_minimum_combos(std::uint8_t value) noexcept
        {
            return static_cast<std::uint8_t>((value & 0xf0u) |
                                             signed_endpoints::transpose_combo_set(value & 15u));
        }

        struct NativeMinimumSelection
        {
            std::vector<std::pair<NameId, NameId>> pairs;
            bool deferred_union = false;
            // For signed output, the sign combinations of each pair, in pair order. Empty otherwise
            std::vector<std::uint8_t> combos;
        };

        PartitionTopViewStreamResult capture_presence_pairs(
            const std::vector<tv::TopViewRef> &views, GlobalNamesRef names, ProfileRef postings,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *authority);

        // The pairs kept by the minimality check, shared by the TSV writer and the exports.
        // They can be taken only once
        NativeMinimumSelection take_native_minimum_selection(
            const std::vector<tv::TopViewRef> &views, GlobalNamesRef names,
            std::uint64_t canonical_names,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *authority = nullptr,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *minimum_authority = nullptr,
            bool certified_physical_minimum = false)
        {
            using bf_private_minimality::Pair;
            // Reuse the table from global node id to name rank. A second copy can take several GiB
            std::vector<NameId> fallback_ranks;
            const auto source_authority = bf_private_minimality::canonical_authority();
            const auto *ranks = minimum_authority  ? minimum_authority
                                : authority        ? authority
                                : source_authority ? &*source_authority
                                                   : nullptr;
            if (ranks)
                ranks->materialize();
            auto handoff = bf_private_minimality::take_raw_candidates_after_join(ranks != nullptr);
            auto raw = std::move(handoff.pairs);
            std::vector<std::pair<NameId, NameId>> selected = std::move(handoff.pairs32);
            // Sign combos follow the input order of each pair, so swap them below when the rank order differs
            const bool signed_pairs = !handoff.combos.empty() || !handoff.combos32.empty();
            std::vector<std::uint8_t> combos = std::move(handoff.combos32);
            if (signed_pairs &&
                (combos.size() != selected.size() || handoff.combos.size() != raw.size()))
                fail("signed minimum combinations binding");
            selected.reserve(selected.size() + raw.size());
            if (signed_pairs)
                combos.reserve(selected.capacity());
            if (ranks && (ranks->graph_nodes() != names.count() ||
                          ranks->canonical_names() != canonical_names))
                fail("minimum canonical authority binding");
            if (!ranks)
                fallback_ranks.assign(names.count(), tv::invalid_id);
            for (const auto &view : views)
            {
                const auto atoms = view.atoms();
                for (std::uint64_t i = 0; i < atoms.size; ++i)
                {
                    const auto atom = atoms.at(i);
                    const auto rank = atom.canonical_name_rank;
                    const auto bind = [&](std::uint64_t value)
                    {
                        if (value >= names.count() || rank >= canonical_names)
                            fail("minimum raw/native namespace bounds");
                        if (ranks)
                        {
                            if (ranks->rank(value) != rank)
                                fail("minimum raw/native canonical authority mismatch");
                        }
                        else
                        {
                            if (fallback_ranks[value] != tv::invalid_id &&
                                fallback_ranks[value] != rank)
                                fail("minimum raw/native namespace alias mismatch");
                            fallback_ranks[value] = rank;
                        }
                    };
                    if (view.header().capabilities & tv::implicit_singleton_aliases_capability)
                        bind(atom.representative_global_raw);
                    else
                        for (auto j = view.alias_offsets().at(i);
                             j < view.alias_offsets().at(i + 1); ++j)
                            bind(view.alias_raws().at(j));
                }
            }
            const auto rank_of = [&](std::uint64_t value) -> NameId
            {
                if (value >= names.count())
                    fail("minimum raw endpoint bounds");
                const auto rank = ranks ? ranks->rank(value) : fallback_ranks[value];
                if (rank == tv::invalid_id || rank >= canonical_names)
                    fail("minimum raw endpoint absent from native namespace");
                if (certified_physical_minimum)
                {
                    const auto aliases = ranks->aliases(rank);
                    if (aliases.size != 1u || aliases.at(0u) != value)
                        fail("certified minimum canonical endpoint mismatch");
                }
                return rank;
            };
            std::size_t retained32 = 0;
            for (std::size_t i = 0; i != selected.size(); ++i)
            {
                const auto pair = selected[i];
                const auto a = rank_of(pair.first), b = rank_of(pair.second);
                if (a == b)
                    continue;
                if (signed_pairs)
                    combos[retained32] = a < b ? combos[i] : transpose_minimum_combos(combos[i]);
                selected[retained32++] = {std::min(a, b), std::max(a, b)};
            }
            selected.resize(retained32);
            if (signed_pairs)
                combos.resize(retained32);
            for (std::size_t i = 0; i != raw.size(); ++i)
            {
                const auto &pair = raw[i];
                const auto a = rank_of(pair.first), b = rank_of(pair.second);
                if (a == b)
                    continue;
                selected.emplace_back(std::min(a, b), std::max(a, b));
                if (signed_pairs)
                    combos.push_back(a < b ? handoff.combos[i]
                                           : transpose_minimum_combos(handoff.combos[i]));
            }
            std::vector<Pair>().swap(raw);
            std::vector<std::uint8_t>().swap(handoff.combos);
            std::vector<NameId>().swap(fallback_ranks);
            if (signed_pairs)
            {
                bf_private_minimality::sort_u32_pairs_with_payload(selected, combos);
                bf_private_minimality::unique_pairs_with_payload(selected, combos);
            }
            else
            {
                bf_private_minimality::sort_u32_pairs(selected);
                selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
            }
            // Free spare capacity before the join. The original pair buffers are already freed here
            if (handoff.deferred_union && selected.capacity() != selected.size())
                std::vector<std::pair<NameId, NameId>>(selected).swap(selected);
            if (combos.capacity() != combos.size())
                std::vector<std::uint8_t>(combos).swap(combos);
            return {std::move(selected), handoff.deferred_union, std::move(combos)};
        }

        // Exports sites for the all results. It expands groups into pairs on purpose,
        // while the TSV keeps them grouped
        template <class Consumer>
        void visit_all_minimum_rows(const std::vector<tv::TopViewRef> &views,
                                    GlobalNamesRef graph_names, TopViewNamespace &names,
                                    Consumer &&consume)
        {
            auto minimum = take_native_minimum_selection(views, graph_names, names.size());
            const auto &selected = minimum.pairs;
            bf_private_minimality::SparseNativeMinimumJoin join(views, true, true, &selected);
            PartitionTopViewMergeCertificate certificate;
            AllMinimumBaseStream base(views, &join, selected, certificate, true);
            OrientedStream oriented(views, certificate, nullptr,
                                    tv::known_predicates & ~tv::predicate_two_sep);
            struct Sink
            {
                Consumer &consume;
                void push(const PartitionAllRow &row) { consume(row); }
            } sink{consume};
            stream_final_rows<true>(base, oriented, names, sink, certificate);
        }

        PartitionTopViewStreamResult stream_bound_top_views_to_tsv(
            const std::vector<tv::TopViewRef> &views, GlobalNamesRef names, ProfileRef postings,
            const std::string &output_path, CompactSelection selection, bool include_trivial,
            std::uint32_t workers = 1u,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *authority = nullptr,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *minimum_authority = nullptr,
            bool certified_minimum = false, bool certified_physical_minimum = false)
        {
            validate_selection(selection);
            if (output_path.empty())
                fail("empty output path");
            if (names.count() == 0u || postings.counts().graph_nodes != names.count())
            {
                fail("in-memory TOPVIEW owner binding");
            }
            if (certified_physical_minimum &&
                (!minimum_authority || minimum_authority->graph_nodes() != names.count() ||
                 minimum_authority->canonical_names() != names.count() ||
                 !bf_private_minimality::query_enabled() || selection != CompactSelection::All ||
                 bubblefinder::stats::query_count_unique_pairs ||
                 g_presence_capture.consumer != nullptr))
                fail("certified physical minimum renderer requires injective ALL alone");
            if (certified_minimum && !certified_physical_minimum)
                fail("certified minimum renderer requires injective ALL alone");

            // The ALL TSV needs endpoint sides. Capture and counting use the data without signs
            for (const auto &view : views)
                if (!view.signed_endpoints())
                    fail(
                        "ALL TSV: TOPVIEW factors carry no endpoint sides; recompute them from the graph or .spqri");
            if (g_presence_capture.consumer != nullptr)
                return capture_presence_pairs(views, names, postings, authority);
            // The minimum ALL base stream excludes native SB facts, and its separately
            // emitted plain cliques carry only snarls. Thus every SB factor below is a
            // checked singleton-left PairRun factor, with canonical right endpoints.
            const bool derive_superbubble_mirrors =
                workers == 1u && selection == CompactSelection::All &&
                bf_private_minimality::query_enabled() &&
                !bubblefinder::stats::query_expanded_pairs &&
                !bubblefinder::stats::query_count_unique_pairs &&
                !std::getenv("BF_DIAGNOSTIC_SOURCE_MINIMUM_SEMANTICS") &&
                !std::getenv("BF_DIAGNOSTIC_FORCE_RELOAD_QUERY64") &&
                !std::getenv("BF_TEST_PARALLEL_FACTOR_OUTPUT") &&
                !std::getenv("BF_DISABLE_DERIVED_SB_MIRRORS");
            // Every row kept by the minimality check gets its sides, from the join or from the collector
            SignedRelationTable signed_relations;
            struct SignedBinding
            {
                bool bound = false;
                void release() noexcept
                {
                    if (bound)
                    {
                        g_signed_render = {};
                        g_signed_relations = nullptr;
                        bound = false;
                    }
                }
                ~SignedBinding() { release(); }
            } signed_binding;
            if (g_signed_relations || g_signed_render.on)
                fail("nested signed-endpoint query");
            signed_relations = build_signed_relations(views, derive_superbubble_mirrors);
            g_signed_render = {true, include_trivial, derive_superbubble_mirrors};
            g_signed_relations = &signed_relations;
            signed_binding.bound = true;

            PartitionTopViewStreamResult result;
            if (views.empty())
            {
                std::vector<std::uint64_t> order(names.count());
                std::iota(order.begin(), order.end(), std::uint64_t{0});
                std::sort(order.begin(), order.end(), [&](auto a, auto b)
                          { return rendered_less(names.name(a), names.name(b)); });
                std::uint64_t count = 0u;
                for (std::size_t i = 0u; i != order.size(); ++i)
                    if (i == 0u || names.name(order[i]) != names.name(order[i - 1u]))
                        ++count;
                result.merge.canonical_names = count;
                const auto write_empty = [&]
                {
                    result.writer = write_partition_all_streams_atomic_mapped(
                        {{selection, output_path}}, count,
                        [](NameId, std::string &) { fail("empty graph requested an endpoint"); },
                        include_trivial, [](PartitionAllStreamWriter &) {});
                };
                if (const std::string *side = requested_endpoint_haplotypes_path())
                {
                    if (*side == output_path)
                        fail("endpoint haplotypes side file aliases the TSV");
                    atomic_output::write_file(*side, "endpoint haplotypes TSV output",
                                              [&](std::FILE *output)
                                              {
                                                  write_empty();
                                                  write_endpoint_haplotypes_header(
                                                      output, postings.haplotype_names(),
                                                      postings.counts().eligible_groups);
                                              });
                }
                else
                {
                    write_empty();
                }
                validate_partition_top_view_merge_certificate(result.merge, result.writer);
                if (bubblefinder::stats::query_expanded_pairs)
                    bubblefinder::stats::query_expanded_pair_output_completed = true;
                if (bubblefinder::stats::query_count_unique_pairs)
                    bubblefinder::stats::query_unique_pairs_completed = true;
                return result;
            }
            result.merge.shards = views.size();
            ReloadPhaseTimer timer;
            TopViewNamespace namespace_view(views, names, postings, result.merge, authority,
                                            certified_minimum ? minimum_authority : nullptr);
            timer.mark("namespace");

            const std::vector<PartitionAllStreamSinkSpec> sinks = {{selection, output_path}};
            const PartitionAllNameAppender append_name = [&](NameId id, std::string &row)
            { namespace_view.append_name(id, row); };
            // Write the TSV, then endpoint_haplotypes.tsv if asked, and keep none if the TSV fails
            const auto write_tsv = [&](const PartitionAllRowStream &producer)
            {
                const PartitionAllRowStream selected_producer =
                    [&](PartitionAllStreamWriter &writer)
                {
                    if (derive_superbubble_mirrors)
                        writer.with_canonical_superbubble_mirrors(producer);
                    else
                        producer(writer);
                };
                const std::string *side = requested_endpoint_haplotypes_path();
                if (side == nullptr)
                    return write_partition_all_streams_atomic_mapped(
                        sinks, namespace_view.size(), append_name, include_trivial,
                        selected_producer);
                if (*side == output_path)
                    fail("endpoint haplotypes side file aliases the TSV");
                const auto *carrier_names = postings.haplotype_names();
                const std::uint64_t carriers = postings.counts().eligible_groups;
                PartitionAllStreamCertificate certificate;
                if (carriers == 0u)
                {
                    // No haplotypes. Write only the two header lines
                    atomic_output::write_file(
                        *side, "endpoint haplotypes TSV output",
                        [&](std::FILE *output)
                        {
                            certificate = write_partition_all_streams_atomic_mapped(
                                sinks, namespace_view.size(), append_name, include_trivial,
                                selected_producer);
                            write_endpoint_haplotypes_header(output, nullptr, 0u);
                        });
                    return certificate;
                }
                if (carrier_names == nullptr)
                    std::cerr << "[endpoint-haplotypes] carrier names unavailable for this source; "
                                 "writing unnamed:<idx>\n";
                atomic_output::write_file(
                    *side, "endpoint haplotypes TSV output",
                    [&](std::FILE *output)
                    {
                        PartitionAllEndpointSet endpoints(namespace_view.size());
                        certificate = write_partition_all_streams_atomic_mapped(
                            sinks, namespace_view.size(), append_name, include_trivial,
                            selected_producer,
                            &endpoints,
                            [&](const PartitionAllEndpointSet &written)
                            {
                                const auto begin = std::chrono::steady_clock::now();
                                write_endpoint_haplotypes_header(output, carrier_names, carriers);
                                const auto rows = namespace_view.write_endpoint_haplotypes(
                                    output, written, carriers);
                                if (std::fflush(output) != 0 || std::ferror(output) != 0)
                                    fail("endpoint haplotypes write");
                                std::cerr << "[endpoint-haplotypes] carriers=" << carriers
                                          << " rows=" << rows
                                          << " endpoint_set_bytes=" << written.bytes()
                                          << " bytes=" << std::ftell(output) << " seconds="
                                          << std::chrono::duration<double>(
                                                 std::chrono::steady_clock::now() - begin)
                                                 .count()
                                          << '\n';
                            });
                    });
                return certificate;
            };
            bool producer_called = false;
            if (bf_private_minimality::query_enabled())
            {
                auto minimum =
                    take_native_minimum_selection(views, names, namespace_view.size(), authority,
                                                  minimum_authority, certified_physical_minimum);
                const auto &selected = minimum.pairs;
                const bool collector_sides = !minimum.combos.empty();
                if (collector_sides && minimum.combos.size() != selected.size())
                    fail("signed minimum combinations binding");
                if (certified_physical_minimum && g_signed_render.on && !collector_sides &&
                    !selected.empty())
                    fail(
                        "certified physical minimum without 2sep sides (signed minimum collectors)");
                const std::vector<std::uint8_t> *certified_combos =
                    collector_sides ? &minimum.combos : nullptr;
                std::optional<bf_private_minimality::SparseNativeMinimumJoin> join;
                // Isobubble and allobubble rows show every class of a pair, so the join also handles signed snarls
                if (!certified_physical_minimum)
                    join.emplace(views, true, true, &selected, true, std::size_t{512} << 20u,
                                 selection != CompactSelection::All);
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
                if (certified_physical_minimum)
                    std::cerr
                        << "[diagnostic-memory] certified_minimum_physical_cursor=1 catalogue_elision="
                        << (certified_minimum ? 1 : 0) << '\n';
                if (std::getenv("BF_DIAGNOSTIC_SOURCE_MINIMUM_SEMANTICS"))
                {
                    // Test only, tiny inputs. Never expand cliques like this on real data
                    if (namespace_view.size() > 64u)
                        fail("minimum diagnostic oracle exceeds 64 names");
                    struct Rows
                    {
                        void push(const PartitionAllRow &row)
                        {
                            std::cerr << "[diagnostic-minimum-row] " << row.first << ' '
                                      << row.second << ' ' << unsigned(row.first_reverse) << ' '
                                      << unsigned(row.second_reverse) << ' '
                                      << unsigned(row.topology_mask) << ' '
                                      << unsigned(row.nontrivial_topology_mask) << ' '
                                      << unsigned(row.strength) << '\n';
                        }
                    } rows;
                    PartitionTopViewMergeCertificate diagnostic;
                    AllMinimumBaseStream base(
                        views, join ? &*join : nullptr, selected, diagnostic, true, nullptr, 0u,
                        std::numeric_limits<std::size_t>::max(), certified_combos);
                    OrientedStream oriented(views, diagnostic, nullptr,
                                            tv::known_predicates & ~tv::predicate_two_sep);
                    stream_final_rows<true>(base, oriented, namespace_view, rows, diagnostic);
                }
#endif
                if (selection == CompactSelection::All)
                {
                    result.writer = write_tsv(
                        [&](PartitionAllStreamWriter &writer)
                        {
                            if (producer_called)
                                fail("ALL minimum stream producer replay");
                            producer_called = true;
                            writer.use_canonical_endpoint_ranges_only();
                            const bool expanded = bubblefinder::stats::query_expanded_pairs;
                            if (expanded)
                            {
                                AllMinimumBaseStream base(views, join ? &*join : nullptr, selected,
                                                          result.merge, true, nullptr, 0u,
                                                          std::numeric_limits<std::size_t>::max(),
                                                          certified_combos);
                                OrientedStream oriented(views, result.merge, nullptr,
                                                        tv::known_predicates &
                                                            ~tv::predicate_two_sep);
                                stream_final_rows<true>(base, oriented, namespace_view, writer,
                                                        result.merge);
                            }
                            else
                            {
                                emit_all_minimum_pair_rows(views, join ? &*join : nullptr, selected,
                                                           namespace_view, writer, result.merge,
                                                           workers, certified_combos);
                                emit_plain_clique_factors(views, namespace_view, writer,
                                                          result.merge, workers,
                                                          tv::predicate_snarl);
                            }
                        });
                }
                else
                {
                    // With signed endpoints, isobubble and allobubble results hold the chosen pairs
                    // with all classes and sides, plus relation rows
                    const auto stream_workers = selected.size() < 32768u ? 1u : workers;
                    std::cerr << "[minimality] output=signed-sparse-join selected_pairs="
                              << selected.size() << " raw_union="
                              << (minimum.deferred_union ? "deferred" : "canonical") << '\n';
                    result.writer = write_tsv(
                        [&](PartitionAllStreamWriter &writer)
                        {
                            if (producer_called)
                                fail("minimum stream producer replay");
                            producer_called = true;
                            emit_minimum_selection_rows(views, *join, selected, namespace_view,
                                                        writer, result.merge, stream_workers,
                                                        certified_combos);
                        });
                }
                result.merge.minimum_projection = true;
                result.merge.selected_physical_pairs = selected.size();
                if (selection != CompactSelection::All)
                    for (const auto &view : views)
                        count_base_catalogue(view, result.merge, false);
                result.merge.final_rows = result.writer.input_pairs;
                result.merge.iso_rows = result.writer.iso_pairs;
                result.merge.allo_rows = result.writer.allo_pairs;
                result.merge.unknown_rows = result.writer.unknown_pairs;
                if (bubblefinder::stats::query_expanded_pairs)
                    bubblefinder::stats::query_expanded_pair_output_completed = true;
            }
            else
            {
                result.writer = write_tsv(
                    [&](PartitionAllStreamWriter &writer)
                    {
                        if (producer_called)
                            fail("TOPVIEW stream producer replay");
                        producer_called = true;
                        timer.mark("stream_prepare");
                        stream_factorized_rows(views, namespace_view, writer, result.merge,
                                               workers);
                        timer.mark("stream_rows_total");
                    });
            }
            timer.mark("writer_finish");
            if (!producer_called)
                fail("TOPVIEW stream producer not called");
            validate_partition_top_view_merge_certificate(result.merge, result.writer);
            {
                std::uint64_t stored_relation_rows = 0u;
                for (const auto &rows : signed_relations)
                    stored_relation_rows += rows.size();
                const auto &counters = signed_endpoints::counters();
                std::cerr << "[signed-endpoints] format=v2 convention=snarl_node_sides rows="
                          << result.writer.input_pairs
                          << " rendered=" << result.writer.rendered_pairs
                          << " unsigned_placeholder_rows="
                          << result.writer.unsigned_placeholder_rows
                          << " node_side_relation_rows=" << stored_relation_rows
                          << " canonical_pair_input_order_only="
                          << result.writer.canonical_pair_input_order_only
                          << " derived_superbubble_pairs="
                          << result.writer.derived_superbubble_pairs
                          << " kernel_same_node_pairs_dropped="
                          << counters.same_raw_pairs.load(std::memory_order_relaxed)
                          << " clique_double_sided_endpoints="
                          << counters.clique_double_sided.load(std::memory_order_relaxed)
                          << " unsigned_ub_sb_raw_pairs_folded_into_relations="
                          << counters.unsigned_snarl_facts.load(std::memory_order_relaxed)
                          << " two_sep_side_table_blocks="
                          << counters.side_table_blocks.load(std::memory_order_relaxed)
                          << " two_sep_sides_only_dp_blocks="
                          << counters.side_table_fallback_blocks.load(std::memory_order_relaxed)
                          << " sideless_two_sep_facts="
                          << counters.sideless_two_sep_facts.load(std::memory_order_relaxed)
                          << " p_adjacent_cycle_pairs="
                          << counters.p_adjacent_cycle_pairs.load(std::memory_order_relaxed)
                          << " side_only_exclusions="
                          << counters.side_only_exclusions.load(std::memory_order_relaxed) << '\n';
            }
            signed_binding.release();
            if (bubblefinder::stats::query_count_unique_pairs)
            {
                const auto count_begin = std::chrono::steady_clock::now();
                PartitionTopViewMergeCertificate counted;
                BaseStream base(views, counted, true, true);
                OrientedStream oriented(views, counted);
                UniquePairCounter sink{selection, include_trivial};
                stream_final_rows<true>(base, oriented, namespace_view, sink, counted);
                bubblefinder::stats::query_unique_pairs = sink.count;
                bubblefinder::stats::query_unique_count_ns =
                    static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   std::chrono::steady_clock::now() - count_begin)
                                                   .count());
                bubblefinder::stats::query_unique_pairs_completed = true;
            }
            return result;
        }

    }

    void validate_partition_top_view_merge_certificate(
        const PartitionTopViewMergeCertificate &certificate,
        const PartitionAllStreamCertificate &writer)
    {
        const bool has_selected_pairs =
            certificate.minimum_projection && certificate.selected_physical_pairs != 0u;
        const bool inconsistent_zero_atoms =
            certificate.atom_records == 0u &&
            (certificate.alias_raws != 0u || certificate.pair_factors != 0u ||
             certificate.clique_factors != 0u || certificate.clique_endpoints != 0u ||
             certificate.clique_exceptions != 0u || certificate.oriented_relations != 0u ||
             certificate.oriented_unique_rows != 0u || certificate.exact_key_merges != 0u ||
             certificate.profile_cache_misses != 0u || certificate.union_profiles != 0u ||
             certificate.peak_factor_heap_entries != 0u ||
             certificate.base_unique_pairs > certificate.selected_physical_pairs ||
             (!has_selected_pairs &&
              (certificate.base_factor_occurrences != 0u || certificate.base_unique_pairs != 0u ||
               certificate.final_rows != 0u)));
        if (certificate.reader_version != 1u ||
            (certificate.shards == 0u && certificate.atom_records != 0u) ||
            certificate.canonical_names == 0u || inconsistent_zero_atoms ||
            certificate.alias_raws < certificate.atom_records ||
            certificate.base_unique_pairs > certificate.base_factor_occurrences ||
            certificate.exact_key_merges > certificate.base_unique_pairs ||
            certificate.exact_key_merges > certificate.oriented_unique_rows ||
            certificate.iso_rows > certificate.final_rows ||
            certificate.allo_rows > certificate.final_rows - certificate.iso_rows ||
            certificate.unknown_rows !=
                certificate.final_rows - certificate.iso_rows - certificate.allo_rows ||
            certificate.profile_cache_misses > certificate.canonical_names ||
            certificate.union_profiles > certificate.profile_cache_misses ||
            writer.writer_version != 3u || writer.canonical_names != certificate.canonical_names ||
            writer.input_pairs != certificate.final_rows ||
            writer.iso_pairs != certificate.iso_rows ||
            writer.allo_pairs != certificate.allo_rows ||
            writer.unknown_pairs != certificate.unknown_rows)
        {
            fail("TOPVIEW merge certificate");
        }
    }

    namespace
    {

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

        bool query_logical_source(const spqr_partition_index::MappedPartitionViews &)
        {
            return false;
        }
        bool query_logical_source(const NativeQuerySource &)
        {
            return true;
        }
        bool query_logical_source(const spqr_partition_index::WidePartitionQuerySource &)
        {
            return true;
        }
        bool query_logical_source(const spqr_partition_index::WidePartitionQuerySource64 &)
        {
            return true;
        }

        template <class Source>
        inline constexpr bool query_edge64_source =
            std::is_same_v<Source, spqr_partition_index::WidePartitionQuerySource64>;

        bool prefer_mapped_wide_query(const spqr_partition_index::MappedOuterV4Index &index)
        {
            namespace spi = spqr_partition_index;
            // Check every complete header before choosing a reader, including later sections.
            const bool edge64_required =
                spi::wide_width::probe_complete_component_headers(index) ==
                spi::wide_width::Probe::edge64_required;
            if (edge64_required)
                return true;
            const auto *section = index.find_unique_section(spi::block_cut_section_type);
            if (!section)
                return false;
            const auto bytes = index.section_payload(*section);
            const auto manifest = spi::wide_query_detail::read(
                bytes, [&](std::istream &input)
                { return spi::BlockCutManifest::read(input, bytes.size); });
            const bool has_wide_blocks =
                std::any_of(manifest.blocks.begin(), manifest.blocks.end(), [](const auto &block)
                            { return (block.flags & spi::block_cut_wide_spqr_flag) != 0u; });
            if (has_wide_blocks)
            {
                std::vector<std::uint64_t> counts;
                counts.reserve(index.shards().size());
                for (const auto &shard : index.shards())
                    counts.push_back(shard.descriptor.counts.nodes);
                manifest.validate(index.global_counts().nodes, counts);
            }
            // Only the bool survives this call; the source reads its own manifest afterwards.
            return has_wide_blocks;
        }

        template <class Callback>
        decltype(auto)
        with_wide_query_source(const spqr_partition_index::MappedPartitionViews &mapped,
                               std::uint64_t trash_begin, bool prefer_mapped,
                               Callback &&callback,
                               bool validate_minimum_before_publication = false)
        {
            namespace spi = spqr_partition_index;
            // Mapped BFW rows avoid expanding the stored skeletons. Source validation still runs.
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            // Test hook that forces a small index through the 64 bit edge code. Not in normal builds
            const bool force_query64 = std::getenv("BF_DIAGNOSTIC_FORCE_RELOAD_QUERY64") != nullptr;
            if (force_query64)
                std::cerr << "[diagnostic-memory] forced_reload_query64=1\n";
#else
            constexpr bool force_query64 = false;
#endif
            if (force_query64 || prefer_mapped)
            {
                const spi::WidePartitionQuerySource64 source(mapped, trash_begin,
                                                             validate_minimum_before_publication);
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

        spqr_partition_index::ShardDescriptor
        query_shard_descriptor(const spqr_partition_index::MappedPartitionViews::ShardViews &shard)
        {
            return shard.shard->descriptor;
        }

        spqr_partition_index::ShardDescriptor query_shard_descriptor(const NativeQueryShard &shard)
        {
            return {0u, 0u, shard.topology.counts()};
        }

        spqr_partition_index::ShardDescriptor
        query_shard_descriptor(const spqr_partition_index::WidePartitionQuerySource::Shard &shard)
        {
            return {0u, 0u, shard.topology.counts()};
        }

        spqr_partition_index::ShardDescriptor
        query_shard_descriptor(const spqr_partition_index::WidePartitionQuerySource64::Shard &shard)
        {
            return {0u, 0u, shard.topology.counts()};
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

        template <class Source>
        PartitionTopViewStreamResult compute_structural_partition_spqr_to_tsv(
            const Source &, GlobalNamesRef, ProfileRef,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView &,
            const std::string &, CompactSelection, bool, std::uint32_t,
            std::chrono::steady_clock::time_point);

    }

    static PartitionTopViewStreamResult
    compute_bound_partition_spqr_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                        const std::string &output_path, CompactSelection selection,
                                        bool include_trivial, std::uint32_t workers,
                                        std::chrono::steady_clock::time_point begin)
    {
        namespace spi = spqr_partition_index;
        namespace tw = spi::top_view::writer;
        namespace sv = spi::spqr_view;
        const auto &outer = mapped.index();
        const auto *names_section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!names_section)
            fail("generic SPQR reload requires GLOBNAME");
        const auto postings = hp::bind_unique(outer);
        const auto names = bind_partition_strict_global_names(
            outer.section_payload(*names_section), postings, outer.global_counts().nodes);
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            fail("generic raw SPQR query cannot consume oriented shards");
        if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto profile = outer.section_payload(*section);
            if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                fail("generic raw SPQR query requires the raw graph profile");
        }
        if (names.count() != outer.global_counts().nodes ||
            postings.counts().graph_nodes != names.count() ||
            !postings.has_exact_payload_fingerprints() || !postings.has_canonical_name_union() ||
            !postings.topology_validated())
            fail("generic SPQR names/profiles binding");
        const auto node_count = names.count();
        if (node_count == 0u || node_count > std::numeric_limits<std::uint32_t>::max())
            fail("canonical namespace exceeds u32");

        const auto namespace_begin = std::chrono::steady_clock::now();
        std::unique_ptr<tw::CanonicalNameNamespaceStorage> authority;
        bool mapped_namespace = false;
        if (const auto *section = outer.find_unique_section(tw::canonical_names_section_type))
        {
            const auto payload = outer.section_payload(*section);
            authority = std::make_unique<tw::CanonicalNameNamespaceStorage>(
                payload.data, payload.size, node_count, postings.header().globname_fingerprint);
            mapped_namespace = true;
        }
        else
        {
            // Builds only the name order. Numeric names are sorted as text, stored names are read in place
            std::vector<std::uint64_t> order;
            order.reserve(node_count);
            if (!names.has_stored_names())
            {
                // Numeric names are base + index, so no full sort is needed, even with aliases
                const auto real_count = names.trash_begin();
                detail::append_numeric_name_order(names.numeric_base(), real_count, order);
                if (order.size() != real_count)
                    fail("numeric namespace coverage");
                if (real_count != node_count)
                {
                    const auto synthetic = names.name(real_count);
                    const auto where =
                        std::upper_bound(order.begin(), order.end(), synthetic,
                                         [&](const auto &name, std::uint64_t raw)
                                         { return rendered_less(name, names.name(raw)); }) -
                        order.begin();
                    // All aliases share one name, so keep them in index order, like a (name, index) sort
                    const auto aliases = node_count - real_count;
                    order.resize(node_count);
                    std::move_backward(order.begin() + where, order.begin() + real_count,
                                       order.end());
                    std::iota(order.begin() + where, order.begin() + where + aliases, real_count);
                }
            }
            else
            {
                order.resize(node_count);
                std::iota(order.begin(), order.end(), std::uint64_t{0});
                const auto less = [&](auto a, auto b)
                {
                    const auto x = names.name(a), y = names.name(b);
                    if (rendered_less(x, y))
                        return true;
                    if (rendered_less(y, x))
                        return false;
                    return a < b;
                };
                detail::sort_cached_name_order(
                    order, workers,
                    [&](auto raw)
                    {
                        std::array<char, 20> storage;
                        return detail::canonical_name_prefix(
                            rendered_name(names.name(raw), storage));
                    },
                    less);
            }
            if (order.size() != node_count)
                fail("canonical namespace coverage");
            std::vector<std::uint32_t> ranks(node_count);
            std::vector<std::uint64_t> offsets;
            offsets.reserve(node_count + 1u);
            for (std::uint64_t i = 0u; i != node_count; ++i)
            {
                if (i == 0u || names.name(order[i]) != names.name(order[i - 1u]))
                    offsets.push_back(i);
                ranks[order[i]] = static_cast<std::uint32_t>(offsets.size() - 1u);
            }
            const auto canonical_count = offsets.size();
            offsets.push_back(node_count);
            authority = std::make_unique<tw::CanonicalNameNamespaceStorage>(
                node_count, canonical_count, postings.header().globname_fingerprint,
                std::move(ranks), std::move(offsets), std::move(order));
        }
        const auto namespace_view = authority->view();
        const auto namespace_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - namespace_begin)
                .count();
        const std::vector<std::string> carrier_names = requested_endpoint_haplotypes_path()
                                                           ? mapped_haplotype_names(outer, postings)
                                                           : std::vector<std::string>{};
        const auto profiles = ProfileRef::borrow(
            postings, carrier_names.empty() && postings.counts().eligible_groups != 0u
                          ? nullptr
                          : &carrier_names);
        std::cerr << "[spqri-generic] names=" << (mapped_namespace ? "mapped" : "legacy-built")
                  << " seconds=" << namespace_seconds << '\n';
        // These queries check the minimality result before writing output,
        // but the separate snarl and ultrabubble readers don't
        const bool validate_minimum_before_publication =
            bf_private_minimality::query_enabled() &&
            !std::getenv("BF_DISABLE_WIDE_OWNER_S_MEMBERSHIPS");
        const bool prefer_mapped = prefer_mapped_wide_query(outer);
        if (prefer_mapped || spi::wide_query_detail::has_complete_components(outer))
        {
            return with_wide_query_source(
                mapped, names.trash_begin(), prefer_mapped,
                [&](const auto &source)
                {
                    return compute_structural_partition_spqr_to_tsv(
                        source, GlobalNamesRef::borrow(names), profiles, namespace_view,
                        output_path, selection, include_trivial, workers, begin);
                },
                validate_minimum_before_publication);
        }
        return compute_structural_partition_spqr_to_tsv(mapped, GlobalNamesRef::borrow(names),
                                                        profiles, namespace_view, output_path,
                                                        selection, include_trivial, workers, begin);
    }

    namespace
    {
        // Throws away each pair it gets. The walk still checks them, and the minimum collector keeps the results
        class CertifiedMinimumTwoSepSink final : public CanonicalTwoSepSink
        {
          public:
            void push(const CanonicalTwoSepOccurrence &) override {}
            void push_clique(const CanonicalTwoSepCliqueView &) override {}
        };

        template <class Source>
        PartitionTopViewStreamResult compute_structural_partition_spqr_to_tsv(
            const Source &mapped, GlobalNamesRef names, ProfileRef postings,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                &namespace_view,
            const std::string &output_path, CompactSelection selection, bool include_trivial,
            std::uint32_t workers, std::chrono::steady_clock::time_point begin)
        {
            namespace spi = spqr_partition_index;
            namespace tw = spi::top_view::writer;
            namespace sv = spi::spqr_view;
            bf_private_minimality::ScopedQuery minimum_query;
            const bool minimum_enabled = bf_private_minimality::query_enabled();
            const auto node_count = names.count();
            const bool injective_names = namespace_view.canonical_names() == node_count;
            // With unique names, each selected pair already has both 2 separation masks
            const bool certified_physical_minimum =
                query_edge64_source<Source> && injective_names && minimum_enabled &&
                selection == CompactSelection::All &&
                !bubblefinder::stats::query_count_unique_pairs &&
                g_presence_capture.consumer == nullptr &&
                !std::getenv("BF_DISABLE_CERTIFIED_MINIMUM_PHYSICAL_CURSOR");
            const bool certified_minimum = certified_physical_minimum &&
                                           bubblefinder::stats::query_expanded_pairs &&
                                           !std::getenv("BF_DISABLE_MINIMUM_CATALOGUE_ELISION");
            const bool rank_endpoints = (!query_logical_source(mapped) ||
                                         (query_edge64_source<Source> &&
                                          !std::getenv("BF_DISABLE_WIDE_QUERY_RANK_ENDPOINTS"))) &&
                                        injective_names && !explicit_final_rows_requested();
            std::vector<tv::TopViewData> products;
            std::vector<spi::ShardDescriptor> descriptors;
            products.reserve(mapped.shard_count());
            std::uint64_t visited_blocks = 0u, visited_tree_nodes = 0u;
            std::uint64_t global_component_base = 0u;
            double bind_seconds = 0.0;
            const auto requested_workers = workers;
            constexpr std::uint32_t reduction_workers = 2u;
            // Only for mapped indexes with unique names. One future per finished part, in a small queue
            const bool overlap_shards = requested_workers >= 8u && mapped.shard_count() >= 2u &&
                                        !query_logical_source(mapped) &&
                                        namespace_view.canonical_names() == node_count &&
                                        !explicit_final_rows_requested();
            std::future<tv::TopViewData> pending;
            const auto finish_pending = [&]
            {
                if (pending.valid())
                    products.push_back(pending.get());
            };
            for (std::uint64_t shard = 0u; shard != mapped.shard_count(); ++shard)
            {
                const auto bind_begin = std::chrono::steady_clock::now();
                // Optional, so a big shard can be freed before finalize_shard
                std::optional<std::decay_t<decltype(mapped.bind_shard(shard))>> bound_owner;
                bound_owner.emplace(mapped.bind_shard(shard));
                const auto &bound = *bound_owner;
                bind_seconds +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - bind_begin)
                        .count();
                const auto &topology = bound.topology;
                const auto shard_counts = topology.counts();
                const bool profile_shard =
                    query_materializes_wide(mapped) && shard_counts.edges >= (1u << 20u);
                if (profile_shard)
                    bfcore::profile_query_memory("reload_shard_bound", shard_counts.nodes,
                                                 shard_counts.edges);
                // Don't start reading the next index part early if it is giant (rough rule, not a memory limit)
                if (pending.valid() &&
                    (topology.counts().nodes < 100000u || topology.counts().nodes > 16000000u ||
                     pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready))
                    finish_pending();
                const auto workers =
                    pending.valid() ? requested_workers - reduction_workers : requested_workers;
                descriptors.push_back(query_shard_descriptor(bound));
                const auto blocks = topology.blocks();
                const bool parallel_policies = workers >= 3u;
                // Large trees run first, each split over all threads. Small blocks then reuse the same threads.
                // Don't nest the two pools, and don't give each thread a giant tree workspace
                bool split_small_blocks = workers >= 5u && blocks.size >= 10000u &&
                                          std::getenv("BF_TEST_INTRA_SPQR_SMALL") == nullptr &&
                                          std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr;
                std::vector<std::uint64_t> large_blocks;
                std::vector<std::uint8_t> is_large;
                if (split_small_blocks)
                {
                    is_large.resize(blocks.size);
                    std::uint64_t small_nodes = 0u, small_trees = 0u;
                    for (std::uint64_t b = 0; b < blocks.size; ++b)
                    {
                        const auto block = blocks.at(b);
                        if (block.node_end - block.node_begin < 3u ||
                            block.input_edge_end - block.input_edge_begin < 2u)
                            continue;
                        const auto tree = query_raw_tree(bound, block.block, b);
                        if (!tree)
                        {
                            split_small_blocks = false;
                            break;
                        }
                        if (query_tree_node_count(tree) >= 100000u)
                        {
                            is_large[b] = 1u;
                            large_blocks.push_back(b);
                        }
                        else
                        {
                            ++small_trees;
                            add(small_nodes, query_tree_node_count(tree), "small block node count");
                        }
                    }
                    split_small_blocks =
                        split_small_blocks && small_trees >= 10000u && small_nodes >= 1000000u;
                    if (!split_small_blocks)
                    {
                        std::vector<std::uint8_t>().swap(is_large);
                        std::vector<std::uint64_t>().swap(large_blocks);
                    }
                }
                // With -j1, the same kernels as with many workers run here, and state is freed between steps
                const bool sequential_phased =
                    workers == 1u && std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr;
                const bool intra_enabled = (workers >= 5u || sequential_phased) &&
                                           std::getenv("BF_DISABLE_INTRA_SPQR") == nullptr;
                const auto intra_workers = intra_enabled ? std::max(1u, (workers - 1u) / 2u) : 0u;
                const auto policy_lane_count = intra_enabled ? 1u + 2u * intra_workers : 3u;
                const bool parallel_two_sep_factors =
                    intra_enabled && workers > 1u && workers > policy_lane_count &&
                    std::getenv("BF_DISABLE_PARALLEL_TWOSEP_FACTORS") == nullptr;
                const auto lane_count = policy_lane_count + (parallel_two_sep_factors ? 1u : 0u);
                const auto cells = std::max<std::uint32_t>(
                    1u,
                    std::min<std::uint64_t>(
                        blocks.size, intra_enabled ? workers / lane_count
                                                   : (parallel_policies ? workers / 3u : workers)));
                tw::ShardWorkerBuffers facts(namespace_view, cells, lane_count);
                std::vector<spqr_topology::OwnedRawTopologyWorkspace> workspaces(
                    split_small_blocks ? lane_count : cells);
                // Only the 64 bit edge source needs 64 bit scratch space. Others use their usual pools
                std::vector<spqr_topology::query64::QueryOwnedRawWorkspace> wide_workspaces(
                    query_edge64_source<Source> ? workspaces.size() : 0u);
                if (split_small_blocks)
                {
                    if (cells != 1u || lane_count > workers)
                        fail("mixed block worker budget");
                    if constexpr (!query_edge64_source<Source>)
                        for (std::uint32_t worker = 1u; worker < lane_count; ++worker)
                            workspaces[worker].share_shard_cache_from(workspaces[0], topology);
                    if constexpr (query_edge64_source<Source>)
                        for (std::uint32_t worker = 1u; worker < lane_count; ++worker)
                            wide_workspaces[worker].share_shard_cache_from(wide_workspaces[0],
                                                                           topology);
                }
                const auto components = topology.components();
                for (std::uint64_t c = 0u; c != components.size; ++c)
                {
                    if constexpr (query_edge64_source<Source>)
                        spqr_topology::query64::emit_owned_query64_cut_snarl_component(
                            topology, components.at(c), global_component_base + c,
                            wide_workspaces[0], facts.at(0));
                    else
                        spqr_topology::emit_owned_cut_snarl_component(topology, components.at(c),
                                                                      global_component_base + c,
                                                                      workspaces[0], facts.at(0));
                }
                add(global_component_base, components.size, "global component count");
                std::atomic<std::uint64_t> next{0u}, tree_nodes{0u};
                std::atomic<bool> failed{false};
                std::exception_ptr error;
                std::mutex error_mutex;
                bool small_phase = false; // only changed after all phase workers are joined
                const auto run = [&](std::uint32_t worker)
                {
                    tw::QueryKnownPPairs reusable_known_p;
                    std::uint64_t local_tree_nodes = 0u;
                    try
                    {
                        // All passes on this block finish before the worker moves on
                        CertifiedMinimumTwoSepSink certified_sink;
                        spqr_topology::IntraRawOutputs outputs;
                        if (!small_phase && intra_enabled)
                        {
                            if (certified_minimum)
                                outputs.two_sep_factors = &certified_sink;
                            else if (parallel_two_sep_factors)
                                outputs.two_sep_factors = &facts.at_lane(worker, policy_lane_count);
                            for (std::uint32_t i = 0; i < intra_workers; ++i)
                            {
                                outputs.snarls.push_back(&facts.at_lane(worker, 1u + i));
                                auto &ub = facts.at_lane(worker, 1u + intra_workers + i);
                                outputs.ultrabubbles.push_back(&ub);
                                outputs.signed_ultrabubbles.push_back(&ub);
                            }
                        }
                        // Take blocks in batches to cut contention
                        const std::uint64_t batch_size = small_phase ? 64u : 1u;
                        std::uint64_t position = 0u, batch_end = 0u;
                        while (!failed.load(std::memory_order_relaxed))
                        {
                            const auto count = split_small_blocks && !small_phase
                                                   ? large_blocks.size()
                                                   : blocks.size;
                            if (position == batch_end)
                            {
                                position = next.fetch_add(batch_size, std::memory_order_relaxed);
                                if (position >= count)
                                    break;
                                batch_end = position + std::min(batch_size, count - position);
                            }
                            const auto current = position++;
                            const auto b = split_small_blocks && !small_phase
                                               ? large_blocks[current]
                                               : current;
                            if (small_phase && is_large[b])
                                continue;
                            const auto block = blocks.at(b);
                            decltype(query_raw_tree(bound, block.block, b)) raw_tree;
                            if (block.node_end - block.node_begin >= 3u &&
                                block.input_edge_end - block.input_edge_begin >= 2u)
                            {
                                raw_tree = query_raw_tree(bound, block.block, b);
                                if (!raw_tree)
                                    fail("index has snapshot-only SPQR; recreate it with "
                                         "the direct-navigation writer (no hidden reload rebuild)");
                                add(local_tree_nodes, query_tree_node_count(raw_tree),
                                    "worker tree node count");
                            }
                            auto &sink = small_phase ? facts.at_lane(0u, worker) : facts.at(worker);
                            // All separation pair cliques go into one array, so the last step never copies a huge array
                            auto &factor_sink = parallel_two_sep_factors && !small_phase
                                                    ? facts.at_lane(worker, policy_lane_count)
                                                    : sink;
                            if (shard > UINT32_MAX)
                                fail("global query shard identifier width");
                            const auto global_block = (shard << 32u) | block.block;
                            if constexpr (query_edge64_source<Source>)
                            {
                                const auto *owner = bound.owned_tree(block.block);
                                const auto *narrow = query_narrow_tree(raw_tree);
                                if (raw_tree && !owner && !narrow)
                                    fail("64-bit query raw tree lacks typed backing");
                                {
                                    auto &snarl = small_phase ? sink : facts.at_lane(worker, 1u);
                                    auto &ultra =
                                        small_phase
                                            ? sink
                                            : facts.at_lane(
                                                  worker, intra_enabled ? 1u + intra_workers : 2u);
                                    const bool has_tree = owner || narrow;
                                    const bool use_intra =
                                        has_tree && !small_phase && intra_enabled &&
                                        (sequential_phased ||
                                         query_tree_node_count(raw_tree) >= 100000u ||
                                         std::getenv("BF_TEST_INTRA_SPQR_SMALL") != nullptr);
                                    auto &wide_factors =
                                        certified_minimum
                                            ? static_cast<CanonicalTwoSepSink &>(certified_sink)
                                            : static_cast<CanonicalTwoSepSink &>(
                                                  use_intra ? sink : factor_sink);
                                    const auto block_certificate =
                                        spqr_topology::query64::run_owned_query64_raw_block(
                                            owner, topology, block, node_count, global_block,
                                            wide_workspaces[worker], wide_factors,
                                            has_tree ? snarl : sink, has_tree ? ultra : sink,
                                            has_tree ? &ultra : &sink,
                                            use_intra ? &outputs : nullptr,
                                            has_tree &&
                                                (query_tree_node_count(raw_tree) >= 100000u ||
                                                 std::getenv("BF_TEST_INTRA_SPQR_SMALL") !=
                                                     nullptr),
                                            narrow);
                                    if (minimum_enabled && has_tree)
                                    {
                                        const auto reader =
                                            query_wide_kernel_tree(bound, raw_tree, block.block);
                                        // For minimality with signed endpoints, use the side table kept for this block. It is freed right after
                                        auto &snarl_workspace = wide_workspaces[worker].snarl;
                                        const auto table =
                                            signed_endpoints::query64_minimum_sides()
                                                ? snarl_workspace.side_table(
                                                      block.block, reader.tree_node_count())
                                                : spqr_topology::SideTableView{};
                                        if (signed_endpoints::query64_minimum_sides() &&
                                            !table.valid())
                                            fail(
                                                "signed minimum: 64-bit query block side table missing");
                                        const bf_private_minimality::MinimumSideTable side_table{
                                            table.bytes, table.tree_nodes};
                                        std::vector<std::uint8_t> combos;
                                        auto pairs = bf_private_minimality::collect_minimum_pairs64(
                                            reader, topology, block, node_count, global_block,
                                            block_certificate.two_sep, false,
                                            table.valid() ? &side_table : nullptr,
                                            table.valid() ? &combos : nullptr);
                                        if (table.valid())
                                            snarl_workspace.release_side_table();
                                        bf_private_minimality::append_completed_pairs(
                                            global_block, std::move(pairs), std::move(combos));
                                    }
                                    // This path skips the known P pair shortcut on purpose,
                                    // so the plain factor fallback stays on
                                    continue;
                                }
                            }
                            else
                            {
                                const auto *tree = query_narrow_tree(raw_tree);
                                if (raw_tree && !tree)
                                    fail("query tree lacks typed dispatch");
                                std::unique_ptr<tw::QueryKnownPPairs> owned_known_p;
                                tw::QueryKnownPPairs *known_p = nullptr;
                                // Cheap checks first, so this path doesn't scan tree data for every small block
                                const bool direct_owner_j1 =
                                    sequential_phased && !query_logical_source(mapped) && tree &&
                                    namespace_view.canonical_names() == node_count &&
                                    tree->tree_node_count() >= 100000u &&
                                    tree->microtree_slots().size() == tree->tree_node_count() &&
                                    !tree->microtree_preorder().empty() &&
                                    tree->microtree_preorder().size() <= tree->tree_node_count() &&
                                    tree->tree_node_count() - tree->microtree_preorder().size() >=
                                        tree->tree_node_count() / 4u;
                                if (tree &&
                                    ((sequential_phased &&
                                      (direct_owner_j1 ||
                                       std::getenv("BF_EXPERIMENTAL_J1_PIPELINE"))) ||
                                     (parallel_policies &&
                                      !std::getenv("BF_DISABLE_PARALLEL_LOCAL_FACTORS"))) &&
                                    !std::getenv("BF_DISABLE_KNOWN_P_PAIRS"))
                                {
                                    if (small_phase || direct_owner_j1)
                                    {
                                        tw::prepare_known_p_pairs_into(
                                            *tree, topology, block, namespace_view, global_block,
                                            names.trash_begin(), 1u, false,
                                            !std::getenv("BF_DISABLE_QUERY_S3") &&
                                                !explicit_final_rows_requested(),
                                            reusable_known_p);
                                        known_p = &reusable_known_p;
                                    }
                                    else
                                    {
                                        owned_known_p = std::make_unique<tw::QueryKnownPPairs>(
                                            tw::prepare_known_p_pairs(
                                                *tree, topology, block, namespace_view,
                                                global_block, names.trash_begin(),
                                                parallel_policies &&
                                                        tree->tree_node_count() >= 100000u
                                                    ? workers
                                                    : 1u,
                                                parallel_policies,
                                                !std::getenv("BF_DISABLE_QUERY_S3") &&
                                                    !explicit_final_rows_requested()));
                                        known_p = owned_known_p.get();
                                    }
                                    if (small_phase)
                                        sink.bind_known_p(known_p);
                                    else
                                        for (unsigned lane = 0; lane < lane_count; ++lane)
                                            facts.at_lane(worker, lane).bind_known_p(known_p);
                                }
                                spqr_topology::OwnedRawBlockCertificate block_certificate;
                                if ((parallel_policies || sequential_phased) && tree)
                                {
                                    // Run the snarl and ultrabubble passes later on this worker, so they share one collector
                                    auto &snarl = small_phase ? sink : facts.at_lane(worker, 1u);
                                    auto &ultra =
                                        small_phase
                                            ? sink
                                            : facts.at_lane(
                                                  worker, intra_enabled ? 1u + intra_workers : 2u);
                                    const bool use_intra =
                                        !small_phase && intra_enabled &&
                                        (sequential_phased || tree->tree_node_count() >= 100000u ||
                                         std::getenv("BF_TEST_INTRA_SPQR_SMALL") != nullptr);
                                    block_certificate = spqr_topology::run_owned_parallel_raw_block(
                                        &*tree, topology, block, node_count, global_block,
                                        workspaces[worker], use_intra ? sink : factor_sink, snarl,
                                        ultra, &ultra, use_intra ? &outputs : nullptr,
                                        // Small blocks. Run the passes here, don't start two threads per tiny tree
                                        tree->tree_node_count() >= 100000u ||
                                            std::getenv("BF_TEST_INTRA_SPQR_SMALL") != nullptr);
                                }
                                else
                                {
                                    block_certificate = spqr_topology::run_owned_combined_raw_block(
                                        tree ? &*tree : nullptr, topology, block, node_count,
                                        global_block, workspaces[worker], factor_sink, sink, &sink);
                                }
                                if (tree && minimum_enabled)
                                {
                                    const bool signed_minimum =
                                        signed_endpoints::narrow_minimum_sides();
                                    const auto side_table =
                                        signed_minimum ? workspaces[worker].minimum_side_table(
                                                             block.block, tree->tree_node_count())
                                                       : spqr_topology::SideTableView{};
                                    bf_private_minimality::consume_completed_block(
                                        *tree, topology, block, node_count, global_block,
                                        block_certificate.two_sep, tree->compact_backed(),
                                        signed_minimum ? &side_table : nullptr);
                                    if (signed_minimum)
                                        workspaces[worker].release_minimum_side_table();
                                }
                                if (known_p)
                                {
                                    sink.finish_known_p(*known_p);
                                    if (tree->tree_node_count() >= 100000u)
                                        std::cerr
                                            << "[query-known-p] block=" << global_block
                                            << " owners=" << known_p->raw_poles.size()
                                            << " logical_pairs="
                                            << sink.counts().pair_factors +
                                                   (parallel_two_sep_factors
                                                        ? facts.at_lane(worker, policy_lane_count)
                                                              .counts()
                                                              .pair_factors
                                                        : 0u)
                                            << '\n';
                                    if (small_phase)
                                        sink.bind_known_p(nullptr);
                                    else
                                        for (unsigned lane = 0; lane < lane_count; ++lane)
                                            facts.at_lane(worker, lane).bind_known_p(nullptr);
                                }
                            }
                        }
                        tree_nodes.fetch_add(local_tree_nodes, std::memory_order_relaxed);
                    }
                    catch (...)
                    {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error)
                            error = std::current_exception();
                    }
                };
                const auto execute_phase = [&](std::uint32_t active_workers)
                {
                    next.store(0u, std::memory_order_relaxed);
                    std::vector<std::thread> pool;
                    try
                    {
                        for (std::uint32_t worker = 1u; worker != active_workers; ++worker)
                            pool.emplace_back(run, worker);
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
                    if (error)
                        std::rethrow_exception(error);
                };
                execute_phase(cells);
                if (split_small_blocks)
                {
                    small_phase = true;
                    execute_phase(lane_count);
                }
                visited_blocks += blocks.size;
                visited_tree_nodes += tree_nodes.load();
                // All producers are joined and the next index part makes new workspaces, so free these now
                workspaces.clear();
                wide_workspaces.clear();
                if (profile_shard)
                    bfcore::profile_query_memory("reload_callbacks_joined", shard_counts.nodes,
                                                 shard_counts.edges);
                // The joined buffers now hold every result, so free this part of the index before the final step
                bound_owner.reset();
                if (profile_shard)
                    bfcore::profile_query_memory("reload_shard_owner_released", shard_counts.nodes,
                                                 shard_counts.edges);
                // Wait for the previous finish step first. This keeps the part order, and only one runs at a time
                finish_pending();
                tw::ShardBinding binding;
                binding.query_rank_endpoints = rank_endpoints;
                binding.shard_index = shard;
                binding.shard_node_count = shard_counts.nodes;
                if (overlap_shards && shard + 1u < mapped.shard_count() &&
                    shard_counts.nodes >= 100000u && shard_counts.nodes <= 16000000u &&
                    facts.fits_overlap_payload(std::uint64_t{1} << 30u))
                {
                    pending =
                        std::async(std::launch::async,
                                   [namespace_view, binding, owned = std::move(facts)]() mutable
                                   {
                                       owned.prepare_directed_join(reduction_workers);
                                       return tw::finalize_shard(namespace_view, binding,
                                                                 std::move(owned).release(),
                                                                 reduction_workers);
                                   });
                }
                else
                {
                    facts.prepare_directed_join(requested_workers);
                    products.push_back(tw::finalize_shard(
                        namespace_view, binding, std::move(facts).release(), requested_workers));
                }
            }
            finish_pending();
            const bool logical_unbound = query_logical_source(mapped);
            auto finalized =
                logical_unbound
                    ? tw::finalize_logical_top_view_catalogue(descriptors, std::move(products))
                    : tw::finalize_top_view_catalogue(descriptors, std::move(products));
            const auto topology_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            std::cerr << "[spqr-query] source="
                      << (query_materializes_wide(mapped) ? "BFWSPQR+BLOCKCUT"
                          : logical_unbound               ? "native-SPQRVIEW+TOPOLOGY"
                                                          : "SPQRVIEW+TOPOLOGY")
                      << " persisted_bubble_sections_read=0 spqr_builds=0"
                      << " snapshot_reconstructions=0 skeleton_materializations="
                      << (query_materializes_wide(mapped) ? "wide-query" : "0")
                      << " traversal_plan_builds="
                      << (query_materializes_wide(mapped) ? "wide-query" : "0")
                      << " bind_seconds=" << bind_seconds << " blocks=" << visited_blocks
                      << " tree_nodes=" << visited_tree_nodes
                      << " topology_seconds=" << topology_seconds << '\n';
            std::vector<tv::TopViewRef> views;
            for (const auto &data : finalized)
                views.push_back(logical_unbound ? tv::TopViewRef::borrow_logical(data)
                                                : tv::TopViewRef::borrow(data));
            return stream_bound_top_views_to_tsv(
                views, names, postings, output_path, selection, include_trivial, workers,
                !logical_unbound || rank_endpoints ? &namespace_view : nullptr,
                minimum_enabled ? &namespace_view : nullptr, certified_minimum,
                certified_physical_minimum);
        }
#ifdef BF_PRIVATE_QUERY64_INSTANTIATION
        template PartitionTopViewStreamResult
        compute_structural_partition_spqr_to_tsv<spqr_partition_index::WidePartitionQuerySource64>(
            const spqr_partition_index::WidePartitionQuerySource64 &, GlobalNamesRef, ProfileRef,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView &,
            const std::string &, CompactSelection, bool, std::uint32_t,
            std::chrono::steady_clock::time_point);
#endif
    }

    PartitionTopViewStreamResult compute_partition_spqr_to_tsv(const std::string &path,
                                                               const std::string &output_path,
                                                               CompactSelection selection,
                                                               bool include_trivial,
                                                               std::uint32_t workers)
    {
        if (path.empty() || path == output_path || workers == 0u)
            fail("generic SPQR input/output/workers");
        const auto begin = std::chrono::steady_clock::now();
        spqr_partition_index::MappedPartitionViews mapped(path);
        return compute_bound_partition_spqr_to_tsv(mapped, output_path, selection, include_trivial,
                                                   workers, begin);
    }

    PartitionTopViewStreamResult
    compute_partition_spqr_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                  const std::string &output_path, CompactSelection selection,
                                  bool include_trivial, std::uint32_t workers)
    {
        ReloadPhaseTimer timer;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path || workers == 0u)
            fail("generic SPQR input/output/workers");
        const auto begin = std::chrono::steady_clock::now();
        return compute_bound_partition_spqr_to_tsv(mapped, output_path, selection, include_trivial,
                                                   workers, begin);
    }

    PartitionTopViewStreamResult
    compute_partition_spqr_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                  const std::string &output_path, CompactSelection selection,
                                  bool include_trivial, std::uint32_t workers)
    {
        if (!ready.valid() || workers == 0u)
            fail("native SPQR owner/workers");
        if (!ready.certificate().include_haplotypes)
            fail("native all/isobubbles/allobubbles requires prepared haplotype profiles");
        validate_selection(selection);
        const auto begin = std::chrono::steady_clock::now();
        return compute_structural_partition_spqr_to_tsv(
            NativeQuerySource{ready}, GlobalNamesRef::borrow(ready.graph_names()),
            ProfileRef::borrow(ready.profiles()), ready.canonical_names().view(), output_path,
            selection, include_trivial, workers, begin);
    }

    namespace
    {
        std::vector<tv::TopViewRef> borrow_prepared_top_views(
            const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
            const gfa_wide::Graph &names,
            const spqr_partition_index::haplotype_postings::PreparedProfileView &postings)
        {
            if (names.node_count() == 0u || postings.counts().graph_nodes != names.node_count())
            {
                fail("direct TOPVIEW owner binding");
            }
            if (top_views.empty())
                return {};
            const std::uint64_t canonical_names = top_views.front().canonical_name_count;
            const auto namespace_fingerprint = top_views.front().node_namespace_fingerprint;
            std::vector<tv::TopViewRef> views;
            views.reserve(top_views.size());
            for (std::uint64_t shard = 0u; shard != top_views.size(); ++shard)
            {
                const auto &data = top_views[static_cast<std::size_t>(shard)];
                if (data.shard_index != shard || data.global_node_count != names.node_count() ||
                    data.canonical_name_count != canonical_names ||
                    data.node_namespace_fingerprint != namespace_fingerprint)
                {
                    fail("direct TOPVIEW shard binding");
                }
                views.push_back(tv::TopViewRef::borrow(data));
            }
            return views;
        }
    }

    PartitionTopViewStreamResult stream_prepared_top_view_to_tsv(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        const std::string &output_path, CompactSelection selection, bool include_trivial,
        std::uint32_t workers)
    {
        validate_selection(selection);
        if (workers == 0u)
            fail("direct TOPVIEW worker count");
        const auto views = borrow_prepared_top_views(top_views, names, postings);
        // Reuse the same name table as reload, because rebuilding it would copy graph sized data
        const auto authority = bf_private_minimality::canonical_authority();
        const auto *direct_authority =
            authority && !std::getenv("BF_DISABLE_SOURCE_QUERY_DIRECT_AUTHORITY") ? &*authority
                                                                                  : nullptr;
        const bool elided = bf_private_minimality::source_minimum_catalogue_elision_enabled() &&
                            authority && authority->graph_nodes() == authority->canonical_names() &&
                            selection == CompactSelection::All;
        return stream_bound_top_views_to_tsv(views, GlobalNamesRef::borrow(names),
                                             ProfileRef::borrow(postings), output_path, selection,
                                             include_trivial, workers, direct_authority,
                                             elided ? &*authority : nullptr, elided, elided);
    }

    void visit_prepared_top_view_pairs(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        const PreparedPairConsumer &consume)
    {
        if (!consume)
            fail("empty prepared pair consumer");
        const auto views = borrow_prepared_top_views(top_views, graph, postings);
        require_bare_facts(views, "prepared pair visitor");
        if (views.empty())
            return;
        PartitionTopViewMergeCertificate certificate;
        certificate.shards = views.size();
        TopViewNamespace names(views, GlobalNamesRef::borrow(graph), ProfileRef::borrow(postings),
                               certificate);
        struct Sink
        {
            TopViewNamespace &names;
            const PreparedPairConsumer &consume;
            void push(const PartitionAllRow &row)
            {
                if (row.first >= names.size() || row.second >= names.size() ||
                    (row.first == row.second && row.first_reverse == row.second_reverse))
                    fail("prepared pair endpoint domain");
                if (!row.nontrivial_topology_mask)
                    return;
                std::array<char, 20> first_storage{}, second_storage{};
                consume(row, names.name(row.first, first_storage),
                        names.name(row.second, second_storage));
            }
        } sink{names, consume};
        BaseStream base(views, certificate, true, true);
        OrientedStream oriented(views, certificate);
        stream_final_rows<true>(base, oriented, names, sink, certificate);
    }

    void export_prepared_top_view_query_factors(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output)
    {
        export_prepared_top_view_query_factors(top_views, graph, postings, output, {});
    }

    void export_prepared_top_view_query_factors(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output, const PreparedQueryProfileConsumer &consume_profile)
    {
        if (!output)
            fail("stats factor output absent");
        const auto views = borrow_prepared_top_views(top_views, graph, postings);
        require_bare_facts(views, "query factor export");
        const auto put = [&](std::string_view s)
        {
            if (std::fwrite(s.data(), 1, s.size(), output) != s.size())
                fail("stats factor output write");
        };
        const auto number = [&](std::uint64_t n)
        {
            std::array<char, 20> buf{};
            const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), n);
            if (r.ec != std::errc{})
                fail("stats factor number");
            put({buf.data(), static_cast<std::size_t>(r.ptr - buf.data())});
        };
        const auto json_string = [&](std::string_view s)
        {
            put("\"");
            constexpr char hex[] = "0123456789abcdef";
            for (const unsigned char c : s)
            {
                if (c == '"' || c == '\\')
                {
                    const char x[2] = {'\\', static_cast<char>(c)};
                    put({x, 2});
                }
                else if (c < 32)
                {
                    const char x[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                    put({x, 6});
                }
                else
                {
                    const char x = static_cast<char>(c);
                    put({&x, 1});
                }
            }
            put("\"");
        };
        put("[\"header\",\"BFQF1\",false,{\"within_nonempty\":\"isobubbles\",\"between_nonempty\":\"allobubbles\",\"empty_incident\":\"unknown\"},{\"snarl\":1,\"superbubble\":2,\"ultrabubble\":4,\"2sep\":8}]\n");
        std::uint64_t vertices = 0, cliques = 0, pairs = 0, relations = 0;
        if (!views.empty())
        {
            PartitionTopViewMergeCertificate cert;
            cert.shards = views.size();
            TopViewNamespace names(views, GlobalNamesRef::borrow(graph),
                                   ProfileRef::borrow(postings), cert);
            names.visit_classified_vertices(
                [&](NameId rank, std::string_view name, std::uint32_t group)
                {
                    put("[\"vertex\",");
                    number(rank);
                    put(",");
                    json_string(name);
                    put(",");
                    number(group);
                    put("]\n");
                    ++vertices;
                },
                consume_profile);
            if (bf_private_minimality::query_enabled())
            {
                auto minimum = take_native_minimum_selection(views, GlobalNamesRef::borrow(graph),
                                                             names.size());
                bf_private_minimality::SparseNativeMinimumJoin join(views, true, true,
                                                                    &minimum.pairs);
                bf_private_minimality::SparseNativeMinimumJoin::PhysicalCursor physical(
                    join, minimum.pairs);
                while (!physical.empty())
                {
                    const auto row = physical.value();
                    if (row.nontrivial_topology_mask)
                    {
                        put("[\"pair\",");
                        number(row.first);
                        put(",");
                        number(row.second);
                        put(",");
                        number(row.nontrivial_topology_mask);
                        put("]\n");
                        ++pairs;
                    }
                    physical.advance();
                }
            }
            {
                const unsigned base_mask = bf_private_minimality::query_enabled()
                                               ? tv::predicate_snarl
                                               : (tv::predicate_two_sep | tv::predicate_snarl);
                std::vector<NameId> ids;
                for (const auto &view : views)
                {
                    for (std::uint64_t i = 0; i < view.cliques().size; ++i)
                    {
                        const auto c = view.cliques().at(i);
                        if (!(c.topology_mask & base_mask))
                            continue;
                        validated_plain_clique_names(view, i, ids);
                        // Building a cursor checks all exceptions (even zero ones) but doesn't list pairs
                        (void)BaseFactorCursor::clique(view, i);
                        put("[\"clique\",");
                        number(c.nontrivial_mask & base_mask);
                        put(",[");
                        for (std::size_t j = 0; j < ids.size(); ++j)
                        {
                            if (j)
                                put(",");
                            number(ids[j]);
                        }
                        put("],[");
                        for (std::uint64_t j = 0; j < c.exceptions_count; ++j)
                        {
                            const auto e = view.clique_exceptions().at(c.exceptions_begin + j);
                            if (j)
                                put(",");
                            put("[");
                            number(e.first_index);
                            put(",");
                            number(e.second_index);
                            put(",");
                            number(e.nontrivial_mask & base_mask);
                            put("]");
                        }
                        put("]]\n");
                        ++cliques;
                    }
                    for (std::uint64_t i = 0; i < view.query_small_s3().size; ++i)
                    {
                        const auto s = view.query_small_s3().at(i);
                        if (!(s.mask(0) & base_mask))
                            continue;
                        put("[\"clique\",");
                        number((s.mask(0) >> 4) & base_mask);
                        put(",[");
                        for (unsigned j = 0; j < 3; ++j)
                        {
                            if (j)
                                put(",");
                            number(s.ranks[j]);
                        }
                        put("],[");
                        for (unsigned j = 0; j < 3; ++j)
                        {
                            if (j)
                                put(",");
                            put("[");
                            number(j == 2 ? 1 : 0);
                            put(",");
                            number(j == 0 ? 1 : 2);
                            put(",");
                            number((s.mask(j + 1) >> 4) & base_mask);
                            put("]");
                        }
                        put("]]\n");
                        ++cliques;
                    }
                    auto cursor = BaseFactorCursor::pairs(view);
                    while (!cursor.empty())
                    {
                        const auto row = cursor.value();
                        if (!bf_private_minimality::query_enabled() ||
                            (row.nontrivial_mask & base_mask))
                        {
                            put("[\"pair\",");
                            number(row.key.first);
                            put(",");
                            number(row.key.second);
                            put(",");
                            number(row.nontrivial_mask & base_mask);
                            put("]\n");
                            ++pairs;
                        }
                        cursor.advance();
                    }
                }
                OrientedStream oriented(views, cert, nullptr,
                                        bf_private_minimality::query_enabled()
                                            ? (tv::known_predicates & ~tv::predicate_two_sep)
                                            : tv::known_predicates);
                while (!oriented.empty())
                {
                    const auto row = oriented.value();
                    put("[\"oriented\",");
                    number(row.key.first);
                    put(",");
                    number(row.key.second);
                    put(",");
                    number(row.key.first_reverse);
                    put(",");
                    number(row.key.second_reverse);
                    put(",");
                    number(row.nontrivial_mask);
                    put("]\n");
                    ++relations;
                    oriented.advance();
                }
            }
        }
        else if (consume_profile)
        {
            consume_profile(0u,
                            std::vector<std::uint64_t>(postings.counts().words_per_profile, 0u));
        }
        put("[\"footer\",");
        number(vertices);
        put(",");
        number(cliques);
        put(",");
        number(pairs);
        put(",");
        number(relations);
        put("]\n");
    }

    void export_prepared_top_view_query_sites(
        const std::vector<tv::TopViewData> &top_views, const gfa_wide::Graph &graph,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output)
    {
        if (!output)
            fail("stats site output absent");
        const auto views = borrow_prepared_top_views(top_views, graph, postings);
        require_bare_facts(views, "site export");
        const auto write = [&](std::string_view s)
        {
            if (std::fwrite(s.data(), 1, s.size(), output) != s.size())
                fail("stats site output write");
        };
        // Buffer output in 64 KiB chunks. The caller does the final flush and atomic write
        std::string buffer;
        buffer.reserve(65536);
        const auto put = [&](std::string_view s)
        {
            if (s.size() >= 65536)
            {
                if (!buffer.empty())
                {
                    write(buffer);
                    buffer.clear();
                }
                write(s);
            }
            else
            {
                if (buffer.size() + s.size() > 65536)
                {
                    write(buffer);
                    buffer.clear();
                }
                buffer.append(s.data(), s.size());
            }
        };
        const auto number = [&](std::uint64_t n)
        {
            std::array<char, 20> buf{};
            const auto r = std::to_chars(buf.data(), buf.data() + buf.size(), n);
            if (r.ec != std::errc{})
                fail("stats site number");
            put({buf.data(), static_cast<std::size_t>(r.ptr - buf.data())});
        };
        const auto json_string = [&](std::string_view s)
        {
            put("\"");
            constexpr char hex[] = "0123456789abcdef";
            for (const unsigned char c : s)
            {
                if (c == '"' || c == '\\')
                {
                    const char x[2] = {'\\', static_cast<char>(c)};
                    put({x, 2});
                }
                else if (c < 32)
                {
                    const char x[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                    put({x, 6});
                }
                else
                {
                    const char x = static_cast<char>(c);
                    put({&x, 1});
                }
            }
            put("\"");
        };
        put("[\"header\",\"BFQS1\",false]\n");
        std::uint64_t sites = 0, oriented_rows = 0;
        if (!views.empty())
        {
            PartitionTopViewMergeCertificate cert;
            cert.shards = views.size();
            TopViewNamespace names(views, GlobalNamesRef::borrow(graph),
                                   ProfileRef::borrow(postings), cert);
            struct Vertex
            {
                NameId rank;
                std::string name;
                std::uint32_t group;
            };
            std::vector<Vertex> vertices;
            names.visit_classified_vertices(
                [&](NameId rank, std::string_view name, std::uint32_t group)
                {
                    // Numeric names live in a temporary buffer, so copy them now
                    vertices.push_back({rank, std::string(name), group});
                });
            std::sort(vertices.begin(), vertices.end(),
                      [](const auto &a, const auto &b) { return a.name < b.name; });
            std::unordered_map<NameId, std::uint32_t> lex_rank;
            lex_rank.reserve(vertices.size());
            for (std::size_t i = 0; i < vertices.size(); ++i)
            {
                if (i > std::numeric_limits<std::uint32_t>::max())
                    fail("stats site namespace width");
                if (vertices[i].name.empty() || (i && vertices[i - 1].name == vertices[i].name) ||
                    !lex_rank.emplace(vertices[i].rank, static_cast<std::uint32_t>(i)).second)
                    fail("stats site duplicate/empty namespace name");
            }
            const auto lex = [&](NameId rank)
            {
                const auto it = lex_rank.find(rank);
                if (it == lex_rank.end())
                    fail("stats site unknown endpoint");
                return it->second;
            };
            using Key = std::pair<std::uint32_t, std::uint32_t>;
            struct Contribution
            {
                Key key;
                std::uint32_t packed;
            };
            struct Exception
            {
                Key key;
                std::uint8_t mask;
            };
            struct Clique
            {
                std::vector<std::uint32_t> endpoints;
                std::vector<Exception> exceptions;
                std::size_t first = 0, second = 1, exception = 0;
                std::uint8_t mask = 0;
                Contribution current{};

                bool advance()
                {
                    // If the clique's default mask is zero, only its stored exceptions matter
                    if (!mask)
                    {
                        while (exception < exceptions.size())
                        {
                            const auto e = exceptions[exception++];
                            if (e.mask)
                            {
                                current = {e.key, e.mask};
                                return true;
                            }
                        }
                        return false;
                    }
                    while (first + 1 < endpoints.size())
                    {
                        const Key key{endpoints[first], endpoints[second]};
                        auto effective = mask;
                        if (exception < exceptions.size())
                        {
                            const auto &e = exceptions[exception];
                            if (e.key < key)
                                fail("stats site exception cursor");
                            if (e.key == key)
                            {
                                effective = e.mask;
                                ++exception;
                            }
                        }
                        if (++second == endpoints.size())
                        {
                            ++first;
                            second = first + 1;
                        }
                        if (effective)
                        {
                            current = {key, effective};
                            return true;
                        }
                    }
                    if (exception != exceptions.size())
                        fail("stats site unconsumed exception");
                    return false;
                }
            };
            constexpr unsigned base_mask = tv::predicate_snarl | tv::predicate_two_sep;
            std::vector<Clique> cliques;
            std::vector<Contribution> explicit_rows;
            const auto explicit_row = [&](const StructuralRow &row, unsigned mask)
            {
                if (!mask)
                    return;
                const auto a = lex(row.key.first), b = lex(row.key.second);
                if (a == b)
                    fail("stats site self-collapsed native pair");
                // Keep the original order and strands in the state, because after sorting by name
                // a ++ pair looks the same either way
                const unsigned state = (row.key.first > row.key.second ? 4u : 0u) |
                                       (unsigned(row.key.first_reverse) << 1u) |
                                       unsigned(row.key.second_reverse);
                explicit_rows.push_back(
                    {{std::min(a, b), std::max(a, b)}, std::uint32_t(mask) << (4u * state)});
            };
            if (bf_private_minimality::query_enabled())
            {
                visit_all_minimum_rows(views, GlobalNamesRef::borrow(graph), names,
                                       [&](const PartitionAllRow &row)
                                       {
                                           explicit_row({partition_all_oriented_key(row),
                                                         row.topology_mask,
                                                         row.nontrivial_topology_mask},
                                                        row.nontrivial_topology_mask);
                                       });
            }
            else
            {
                std::vector<NameId> ids;
                for (const auto &view : views)
                {
                    for (std::uint64_t i = 0; i < view.cliques().size; ++i)
                    {
                        const auto c = view.cliques().at(i);
                        validated_plain_clique_names(view, i, ids);
                        // Checks every local exception, even zero ones, without expanding the clique
                        (void)BaseFactorCursor::clique(view, i);
                        Clique cursor;
                        cursor.mask = c.nontrivial_mask & base_mask;
                        cursor.endpoints.reserve(ids.size());
                        for (const auto id : ids)
                            cursor.endpoints.push_back(lex(id));
                        cursor.exceptions.reserve(c.exceptions_count);
                        for (std::uint64_t j = 0; j < c.exceptions_count; ++j)
                        {
                            const auto e = view.clique_exceptions().at(c.exceptions_begin + j);
                            const auto a = cursor.endpoints.at(e.first_index);
                            const auto b = cursor.endpoints.at(e.second_index);
                            cursor.exceptions.push_back(
                                {{std::min(a, b), std::max(a, b)},
                                 static_cast<std::uint8_t>(e.nontrivial_mask & base_mask)});
                        }
                        std::sort(cursor.endpoints.begin(), cursor.endpoints.end());
                        std::sort(cursor.exceptions.begin(), cursor.exceptions.end(),
                                  [](const auto &a, const auto &b) { return a.key < b.key; });
                        cliques.push_back(std::move(cursor));
                    }
                    // S nodes with three vertices give only three pairs, so expanding them is cheap
                    for (std::uint64_t i = 0; i < view.query_small_s3().size; ++i)
                    {
                        const auto s = view.query_small_s3().at(i);
                        if (!(s.ranks[0] < s.ranks[1] && s.ranks[1] < s.ranks[2]))
                            fail("stats site S3 endpoint order");
                        for (unsigned j = 0; j < 3; ++j)
                            (void)lex(s.ranks[j]);
                        for (unsigned j = 0; j < 4; ++j)
                        {
                            const auto mask = s.mask(j);
                            const unsigned topology = mask & 15u, nontrivial = mask >> 4u;
                            if ((!j && !topology) || (nontrivial & ~topology) ||
                                (topology && (!tv::valid_topology_masks(topology, nontrivial) ||
                                              !(topology & tv::predicate_two_sep))) ||
                                (j && (topology & ~(s.mask(0) & 15u))))
                                fail("stats site S3 masks");
                            if (!j)
                                continue;
                            const auto a = j == 3 ? 1u : 0u, b = j == 1 ? 1u : 2u;
                            explicit_row({{s.ranks[a], s.ranks[b], false, false},
                                          static_cast<std::uint8_t>(topology),
                                          static_cast<std::uint8_t>(nontrivial)},
                                         nontrivial & base_mask);
                        }
                    }
                    auto pairs = BaseFactorCursor::pairs(view);
                    while (!pairs.empty())
                    {
                        const auto row = pairs.value();
                        explicit_row(row, row.nontrivial_mask & base_mask);
                        pairs.advance();
                    }
                }
                OrientedStream oriented(views, cert);
                while (!oriented.empty())
                {
                    const auto row = oriented.value();
                    explicit_row(row, row.nontrivial_mask);
                    oriented.advance();
                }
            }
            std::sort(explicit_rows.begin(), explicit_rows.end(),
                      [](const auto &a, const auto &b) { return a.key < b.key; });
            struct HeapEntry
            {
                Key key;
                std::size_t cursor;
            };
            const auto greater = [](const HeapEntry &a, const HeapEntry &b)
            { return a.key > b.key; };
            std::priority_queue<HeapEntry, std::vector<HeapEntry>, decltype(greater)> heap(greater);
            for (std::size_t i = 0; i < cliques.size(); ++i)
                if (cliques[i].advance())
                    heap.push({cliques[i].current.key, i});
            std::size_t position = 0;
            const auto explicit_cursor = cliques.size();
            if (!explicit_rows.empty())
                heap.push({explicit_rows[0].key, explicit_cursor});
            while (!heap.empty())
            {
                const auto key = heap.top().key;
                std::uint32_t packed = 0;
                do
                {
                    const auto index = heap.top().cursor;
                    heap.pop();
                    if (index == explicit_cursor)
                    {
                        packed |= explicit_rows[position++].packed;
                        if (position < explicit_rows.size())
                            heap.push({explicit_rows[position].key, explicit_cursor});
                    }
                    else
                    {
                        auto &cursor = cliques[index];
                        packed |= cursor.current.packed;
                        if (cursor.advance())
                            heap.push({cursor.current.key, index});
                    }
                } while (!heap.empty() && heap.top().key == key);
                unsigned mask = 0, orientations = 0, occurrences = 0;
                for (unsigned state = 0; state < 8; ++state)
                {
                    const auto m = (packed >> (4u * state)) & 15u;
                    if (!m)
                        continue;
                    const auto ar = (state >> 1u) & 1u, br = state & 1u;
                    const auto orientation = state & 4u ? 2u * br + ar : 2u * ar + br;
                    if (orientations & (1u << orientation))
                        fail("duplicate native oriented pair");
                    orientations |= 1u << orientation;
                    mask |= m;
                    ++occurrences;
                }
                if (!occurrences)
                    fail("stats site empty merged pair");
                const auto &a = vertices.at(key.first);
                const auto &b = vertices.at(key.second);
                const auto hap = !a.group || !b.group ? "unknown"
                                 : a.group == b.group ? "isobubbles"
                                                      : "allobubbles";
                put("[\"site\",");
                json_string(a.name);
                put(",");
                json_string(b.name);
                put(",");
                number(mask);
                put(",");
                json_string(hap);
                put(",");
                number(occurrences);
                put("]\n");
                add(sites, 1u, "stats site count overflow");
                add(oriented_rows, occurrences, "stats site oriented row count overflow");
            }
        }
        put("[\"footer\",");
        number(sites);
        put(",");
        number(oriented_rows);
        put("]\n");
        if (!buffer.empty())
            write(buffer);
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

        // Development probe only and not a superbubble finder, so it can miss cases
        bool experimental_four_port_superbubbles(std::uint32_t threads)
        {
            // Unfinished, so always off
            return false;
        }

        void report_four_port_probe(const spqr_topology::FourPortSuperbubbleProbeSink &probe)
        {
            const auto &c = probe.counters();
            std::cerr << "[four-port-superbubble-probe] occurrences=" << c.total.occurrences
                      << " rejected=" << c.total.rejected
                      << " accepted_witnesses=" << c.total.accepted_witnesses
                      << " predicted_events=" << c.total.predicted_events
                      << " superseded_trivial=" << c.superseded_trivial
                      << " directed_mini_pairs=" << c.directed_mini_accepted
                      << " directed_mini_events=" << c.directed_mini_events << '\n';
            for (std::size_t i = 0; i < c.by_origin.size(); ++i)
            {
                const auto &origin = c.by_origin[i];
                std::cerr << "[four-port-superbubble-probe] origin=" << i
                          << " occurrences=" << origin.occurrences
                          << " rejected=" << origin.rejected
                          << " accepted_witnesses=" << origin.accepted_witnesses << '\n';
            }
            for (const auto &item : c.rejection_mask_histogram)
                std::cerr << "[four-port-superbubble-probe] rejection_mask=" << item.first
                          << " occurrences=" << item.second << '\n';
        }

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
                    // Both reverse complement cases give sorted(flip(source), target). Compare without building new strings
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
                    const auto first_raw = canonical.aliases(first).at(0u);
                    const auto second_raw = canonical.aliases(second).at(0u);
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
        ReloadPhaseTimer timer;
        if (path == output_path)
            fail("superbubble input/output path");
        const bool four_port = experimental_four_port_superbubbles(threads);
        RawSuperbubbleSink sink(include_trivial);
        spqr_topology::DirectedRawSuperbubbleSink &output = sink;
        std::uint64_t count = 0u;
        const auto consume_names = [&](const gfa_wide::Graph &graph)
        {
            count = write_raw_superbubble_pairs(std::move(sink.pairs),
                                                GlobalNamesRef::borrow(graph), output_path);
        };
        bool consumed = false;
        if (four_port)
        {
            spqr_topology::FourPortSuperbubbleProbeSink probe(output);
            probe.enable_experimental_directed_mini_channel();
            consumed =
                spqr_index::compute_gfa_ultrabubbles(path, threads, probe, consume_names, true);
            report_four_port_probe(probe);
        }
        else
        {
            consumed = spqr_index::compute_gfa_superbubbles(path, threads, output, consume_names);
        }
        if (four_port && !consumed)
            fail("four-port probe does not support this input width");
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
        const bool prefer_mapped = prefer_mapped_wide_query(outer);
        if (prefer_mapped || spi::wide_query_detail::has_complete_components(outer))
        {
            return with_wide_query_source(mapped, names.trash_begin(), prefer_mapped,
                                          [&](const auto &source)
                                          {
                                              return query_structural_ultrabubbles(
                                                  source, GlobalNamesRef::borrow(names),
                                                  output_path, include_trivial, threads);
                                          });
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
        const bool prefer_mapped = prefer_mapped_wide_query(outer);
        if (prefer_mapped || spi::wide_query_detail::has_complete_components(outer))
        {
            return with_wide_query_source(mapped, names.trash_begin(), prefer_mapped,
                                          [&](const auto &source)
                                          {
                                              return query_structural_snarls(
                                                  source, GlobalNamesRef::borrow(names),
                                                  output_path, include_trivial, threads);
                                          });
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

    namespace
    {
        std::uint64_t reload_four_port_superbubble_probe(const std::string &path,
                                                         const std::string &output_path,
                                                         bool include_trivial)
        {
            namespace spi = spqr_partition_index;
            namespace st = spqr_topology;
            spi::MappedPartitionViews mapped(path);
            const auto &outer = mapped.index();
            if (outer.find_unique_section(spi::oriented_shards_section_type))
                fail("four-port probe requires raw unoriented shards");
            if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
            {
                const auto profile = outer.section_payload(*section);
                if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                    fail("four-port probe requires raw graph profile");
            }
            const auto *section = outer.find_unique_section(spi::global_node_names_section_type);
            if (!section)
                fail("four-port probe requires GLOBNAME");
            const auto names =
                spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*section));
            if (names.count() != outer.global_counts().nodes)
                fail("four-port GLOBNAME count");
            // Check all needed sections before writing. If one is missing the run fails, nothing is rebuilt
            for (std::uint64_t shard = 0; shard < outer.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                if (bound.topology.csr_offsets().size != bound.topology.counts().nodes + 1u ||
                    bound.topology.csr_arcs().size != bound.topology.counts().edges * 2u)
                    fail("four-port probe requires complete raw CSR");
                for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                {
                    const auto block = bound.topology.blocks().at(i);
                    if (block.node_end - block.node_begin < 3u ||
                        block.input_edge_end - block.input_edge_begin < 2u)
                        continue;
                    const auto stored = bound.spqr.find_block(block.block);
                    if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                        stored.traversal_preorder().empty())
                        fail("four-port probe requires direct-navigation SPQR");
                }
            }
            RawSuperbubbleSink sink(include_trivial);
            st::DirectedRawSuperbubbleSink &output = sink;
            st::FourPortSuperbubbleProbeSink probe(output);
            probe.enable_experimental_directed_mini_channel();
            struct Discard final : st::RawTopologySink
            {
                void push_pair(const st::RawTopologyPair &) override {}
                void push_clique(const st::RawTopologyCliqueView &) override {}
            } discard;
            st::UltrabubbleBlockWorkspace workspace;
            std::uint64_t tree_nodes = 0u;
            for (std::uint64_t shard = 0; shard < outer.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                {
                    const auto block = bound.topology.blocks().at(i);
                    if (block.node_end - block.node_begin < 3u ||
                        block.input_edge_end - block.input_edge_begin < 2u)
                    {
                        st::run_non_tree_ultrabubble_kernel(bound.topology, block, workspace,
                                                            discard, &probe);
                    }
                    else
                    {
                        const auto tree = spi::spqr_view::BorrowedSpqrTree::bind(
                            bound.spqr.find_block(block.block));
                        const auto plan = st::build_spqr_traversal_plan(tree);
                        st::run_spqr_ultrabubble_kernel(tree, bound.topology, block, plan,
                                                        workspace, discard, &probe);
                        add(tree_nodes, tree.tree_node_count(), "four-port tree count");
                    }
                }
            }
            workspace = st::UltrabubbleBlockWorkspace{};
            report_four_port_probe(probe);
            std::cerr << "[four-port-superbubble-probe] source=SPQRVIEW+TOPOLOGY "
                         "spqr_builds=0 snapshot_reconstructions=0 tree_nodes="
                      << tree_nodes << '\n';
            return write_raw_superbubble_pairs(std::move(sink.pairs), GlobalNamesRef::borrow(names),
                                               output_path);
        }
    }

    template <class Visit>
    static std::optional<std::uint64_t> query_structural_superbubbles(
        GlobalNamesRef global_names,
        const spqr_partition_index::top_view::writer::CanonicalNameNamespaceStorage *ranked_names,
        RankedSuperbubbleSink *ranked_sink, const std::string &path, const std::string &output_path,
        bool include_trivial, ReloadPhaseTimer &timer, const Visit &visit)
    {
        RawSuperbubbleSink raw_sink(include_trivial);
        timer.mark("superbubble_namespace");
        spqr_topology::DirectedRawSuperbubbleSink &selected_sink =
            ranked_sink ? static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(*ranked_sink)
                        : static_cast<spqr_topology::DirectedRawSuperbubbleSink &>(raw_sink);
        spqr_topology::DirectedRawSuperbubbleSink &sink = selected_sink;
        visit(sink);
        timer.mark("superbubble_compute");
        const auto count =
            ranked_sink != nullptr
                ? write_ranked_superbubble_pairs(std::move(ranked_sink->pairs), global_names,
                                                 ranked_names->view(), output_path)
                : write_raw_superbubble_pairs(std::move(raw_sink.pairs), global_names, output_path);
        timer.mark("superbubble_output");
        return count;
    }

    static std::optional<std::uint64_t>
    try_reload_bound_spqr_superbubbles(const spqr_partition_index::MappedOuterV4Index &outer,
                                       const std::string &path, const std::string &output_path,
                                       std::uint32_t threads, bool include_trivial,
                                       ReloadPhaseTimer &timer)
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
            const auto *postings_section = bound.outer.find_unique_section(
                spqr_partition_index::haplotype_postings_section_type);
            if (names_index != nullptr && postings_section != nullptr)
            {
                const auto postings =
                    spqr_partition_index::haplotype_postings::bind_unique(bound.outer);
                if (postings.valid() && postings.counts().graph_nodes == bound.names.count() &&
                    postings.has_exact_payload_fingerprints() &&
                    postings.has_canonical_name_union() && postings.topology_validated())
                {
                    const auto payload = bound.outer.section_payload(*names_index);
                    ranked_names = std::make_unique<CanonicalNamesStorage>(
                        payload.data, payload.size, bound.names.count(),
                        postings.header().globname_fingerprint);
                    const bool all_numeric = !bound.names.has_stored_names() &&
                                             bound.names.trash_begin() == bound.names.count();
                    ranked_sink = std::make_unique<RankedSuperbubbleSink>(
                        global_names, ranked_names->view(), all_numeric, include_trivial);
                    std::cerr << "[superbubbles-spqr] source=DIRSPQR+TOPOLOGY "
                                 "output=ranked persisted_bubble_sections_read=0\n";
                }
            }
        }
        return query_structural_superbubbles(
            global_names, ranked_names.get(), ranked_sink.get(), path, output_path, include_trivial,
            timer,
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
        ReloadPhaseTimer timer;
        if (path == output_path)
            fail("superbubble input/output path");
        if (experimental_four_port_superbubbles(threads))
            return reload_four_port_superbubble_probe(path, output_path, include_trivial);
        spqr_partition_index::MappedOuterV4Index outer(path);
        return try_reload_bound_spqr_superbubbles(outer, path, output_path, threads,
                                                  include_trivial, timer);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_partition_index::MappedPartitionViews &mapped,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial)
    {
        ReloadPhaseTimer timer;
        if (!mapped.valid() || mapped.index().path().empty() ||
            mapped.index().path() == output_path)
            fail("superbubble input/output path");
        if (experimental_four_port_superbubbles(threads))
            fail("retained superbubbles do not support the experimental four-port route");
        return try_reload_bound_spqr_superbubbles(mapped.index(), mapped.index().path(),
                                                  output_path, threads, include_trivial, timer);
    }

    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_index::NativeStructuralReady &ready,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial)
    {
        ReloadPhaseTimer timer;
        if (!ready.valid() || threads == 0u)
            fail("native superbubble owner/workers");
        if (experimental_four_port_superbubbles(threads))
            fail("retained superbubbles do not support the experimental four-port route");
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
            global_names, &canonical, ranked_sink.get(), {}, output_path, include_trivial, timer,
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

    namespace
    {
        PartitionTopViewStreamResult capture_presence_pairs(
            const std::vector<tv::TopViewRef> &views, GlobalNamesRef names, ProfileRef postings,
            const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
                *authority)
        {
            // Same cursor as the explicit export, but no output file is opened
            PartitionTopViewStreamResult captured;
            g_presence_capture.delivered = 0u;
            g_presence_capture.completed = false;
            if (views.size() == 0u)
            {
                g_presence_capture.completed = true;
                return captured;
            }
            captured.merge.shards = views.size();
            TopViewNamespace namespace_view(views, names, postings, captured.merge, authority);
            struct Entry
            {
                NameId first = 0u;
                NameId second = 0u;
                std::uint8_t topology = 0u;
                std::uint8_t nontrivial = 0u;
            };
            struct Collect
            {
                std::vector<Entry> &entries;
                void push(const PartitionAllRow &row)
                {
                    if (row.first == row.second)
                        return; // one segment, no pair
                    const auto a = std::min(row.first, row.second);
                    const auto b = std::max(row.first, row.second);
                    entries.push_back({a, b, row.topology_mask, row.nontrivial_topology_mask});
                }
            };
            std::vector<Entry> entries;
            {
                BaseStream base(views, captured.merge, true, true);
                OrientedStream oriented(views, captured.merge);
                Collect sink{entries};
                stream_final_rows<true>(base, oriented, namespace_view, sink, captured.merge);
            }
            std::sort(entries.begin(), entries.end(), [](const Entry &x, const Entry &y)
                      { return x.first != y.first ? x.first < y.first : x.second < y.second; });
            struct Rendered
            {
                std::string first;
                std::string second;
                Entry entry;
            };
            std::vector<Rendered> rendered;
            for (std::size_t i = 0u; i != entries.size();)
            {
                Entry merged = entries[i];
                std::size_t j = i + 1u;
                for (; j != entries.size() && entries[j].first == merged.first &&
                       entries[j].second == merged.second;
                     ++j)
                {
                    merged.topology =
                        static_cast<std::uint8_t>(merged.topology | entries[j].topology);
                    merged.nontrivial =
                        static_cast<std::uint8_t>(merged.nontrivial | entries[j].nontrivial);
                }
                i = j;
                std::array<char, 20> storage_a{}, storage_b{};
                std::string a(namespace_view.name(merged.first, storage_a));
                std::string b(namespace_view.name(merged.second, storage_b));
                if (a == b)
                    fail("presence capture pair has one rendered name");
                if (b < a)
                    std::swap(a, b);
                rendered.push_back({std::move(a), std::move(b), merged});
            }
            std::vector<Entry>().swap(entries);
            std::sort(rendered.begin(), rendered.end(), [](const Rendered &x, const Rendered &y)
                      { return x.first != y.first ? x.first < y.first : x.second < y.second; });
            for (std::size_t i = 0u; i != rendered.size(); ++i)
            {
                const auto &row = rendered[i];
                if (i != 0u && rendered[i - 1u].first == row.first &&
                    rendered[i - 1u].second == row.second)
                    fail("presence capture renders two canonical pairs identically");
                PartitionPresencePair pair;
                pair.first = row.first;
                pair.second = row.second;
                pair.topology_mask = row.entry.topology;
                pair.nontrivial_topology_mask = row.entry.nontrivial;
                pair.strength = namespace_view.classify(row.entry.first, row.entry.second);
                namespace_view.presence_counts(row.entry.first, row.entry.second, pair.h_first,
                                               pair.h_second, pair.shared);
                g_presence_capture.consumer->push(pair);
                ++g_presence_capture.delivered;
            }
            g_presence_capture.completed = true;
            return captured;
        }
    }

    ScopedPartitionPresencePairCapture::ScopedPartitionPresencePairCapture(
        PartitionPresencePairConsumer &consumer)
    {
        if (g_presence_capture.consumer != nullptr)
            fail("nested presence-pair capture");
        g_presence_capture = {&consumer, 0u, false};
    }

    ScopedPartitionPresencePairCapture::~ScopedPartitionPresencePairCapture()
    {
        g_presence_capture.consumer = nullptr;
    }

    std::uint64_t ScopedPartitionPresencePairCapture::delivered() const noexcept
    {
        return g_presence_capture.delivered;
    }

    bool ScopedPartitionPresencePairCapture::completed() const noexcept
    {
        return g_presence_capture.completed;
    }

    // Runs the all, isobubbles and allobubbles queries straight from one mapped partitioned index.
    namespace
    {

        constexpr std::uint8_t allowed_topology_mask = static_cast<std::uint8_t>(
            TopologySnarl | TopologyTwoSep | TopologySuperbubble | TopologyUltrabubble);

        [[noreturn]] void strict_fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid partitioned strict reload: ") + detail);
        }

        std::uint8_t strict_topology_request_mask(CompactSelection selection)
        {
            validate_selection(selection);
            return selection == CompactSelection::All
                       ? spqr_topology::mapped_topology_supported_mask
                       : static_cast<std::uint8_t>(TopologyTwoSep);
        }

        bool has_split_work(const spqr_topology::AllTopologyCertificate &certificate) noexcept
        {
            const auto &traversal = certificate.split_tree_totals;
            const auto &metrics = certificate.metrics;
            return certificate.split_components != 0u || certificate.split_blocks != 0u ||
                   traversal.trees != 0u || traversal.tree_nodes != 0u ||
                   traversal.tree_arcs != 0u || traversal.postorder_visits != 0u ||
                   traversal.preorder_visits != 0u || traversal.reroot_edges != 0u ||
                   traversal.pair_factors != 0u || traversal.clique_factors != 0u ||
                   traversal.clique_endpoints != 0u || traversal.clique_exceptions != 0u ||
                   metrics.split_spqr_build_count != 0u || metrics.split_spqr_bind_count != 0u ||
                   metrics.split_tree_count != 0u ||
                   metrics.split_spqr_postorder_sweep_count != 0u ||
                   metrics.split_spqr_preorder_sweep_count != 0u;
        }

        bool
        has_raw_overlay_factors(const spqr_topology::AllTopologyCertificate &certificate) noexcept
        {
            const auto &metrics = certificate.metrics;
            return certificate.raw_tree_totals.pair_factors != 0u ||
                   certificate.raw_tree_totals.clique_factors != 0u ||
                   certificate.raw_tree_totals.clique_endpoints != 0u ||
                   certificate.raw_tree_totals.clique_exceptions != 0u ||
                   certificate.non_tree_totals.pair_factors != 0u ||
                   certificate.non_tree_totals.clique_factors != 0u ||
                   certificate.non_tree_totals.clique_endpoints != 0u ||
                   certificate.non_tree_totals.clique_exceptions != 0u ||
                   metrics.raw_pair_factor_count != 0u || metrics.raw_clique_factor_count != 0u ||
                   metrics.raw_clique_endpoint_count != 0u ||
                   metrics.raw_clique_exception_count != 0u;
        }

        void
        validate_strict_topology_scope(const spqr_topology::AllTopologyCertificate &certificate,
                                       CompactSelection selection)
        {
            const std::uint8_t expected = strict_topology_request_mask(selection);
            if (certificate.requested_topology_mask != expected)
            {
                strict_fail("strict topology request mask");
            }
            if (selection != CompactSelection::All &&
                (has_split_work(certificate) || has_raw_overlay_factors(certificate) ||
                 certificate.signed_ultrabubble_events != 0u ||
                 certificate.directed_superbubble_events != 0u))
            {
                strict_fail("isobubbles/allobubbles performed non-2sep topology work");
            }
        }

        std::uint8_t hex_nibble(char value)
        {
            if (value >= '0' && value <= '9')
            {
                return static_cast<std::uint8_t>(value - '0');
            }
            if (value >= 'a' && value <= 'f')
            {
                return static_cast<std::uint8_t>(value - 'a' + 10);
            }
            if (value >= 'A' && value <= 'F')
            {
                return static_cast<std::uint8_t>(value - 'A' + 10);
            }
            strict_fail("SHA-256 encoder returned non-hexadecimal output");
        }

        bool
        digest_matches_hex(const spqr_partition_index::haplotype_postings::Sha256Digest &expected,
                           const std::string &actual)
        {
            if (actual.size() != expected.size() * 2u)
            {
                strict_fail("SHA-256 encoder returned the wrong width");
            }
            for (std::size_t index = 0; index != expected.size(); ++index)
            {
                const std::uint8_t byte = static_cast<std::uint8_t>(
                    (hex_nibble(actual[index * 2u]) << 4u) | hex_nibble(actual[index * 2u + 1u]));
                if (byte != expected[index])
                    return false;
            }
            return true;
        }

        void
        validate_classifier_certificate_fields(const PartitionAllClassifierCertificate &certificate,
                                               std::size_t canonical_names,
                                               std::uint64_t emitted_rows)
        {
            validate_selection(certificate.selection);
            if (certificate.classifier_version != 2u || certificate.raw_nodes == 0u ||
                certificate.canonical_names != canonical_names ||
                certificate.pair_visit.unique_pairs != certificate.input_pairs ||
                certificate.topology_clique_queries != certificate.input_pairs ||
                certificate.emitted_pairs != emitted_rows ||
                certificate.iso_pairs > certificate.input_pairs ||
                certificate.allo_pairs > certificate.input_pairs ||
                certificate.unknown_pairs > certificate.input_pairs ||
                certificate.iso_pairs > certificate.input_pairs - certificate.allo_pairs ||
                certificate.unknown_pairs !=
                    certificate.input_pairs - certificate.iso_pairs - certificate.allo_pairs)
            {
                strict_fail("classifier certificate");
            }

            std::uint64_t expected_emitted = certificate.input_pairs;
            if (certificate.selection == CompactSelection::Iso)
            {
                expected_emitted = certificate.iso_pairs;
            }
            else if (certificate.selection == CompactSelection::Allo)
            {
                expected_emitted = certificate.allo_pairs;
            }
            else if (certificate.selection == CompactSelection::Haplo)
            {
                expected_emitted = certificate.iso_pairs + certificate.allo_pairs;
            }
            if (certificate.emitted_pairs != expected_emitted)
            {
                strict_fail("classifier selection count");
            }
        }

        struct StrictBindings
        {
            spqr_partition_index::haplotype_postings::View postings;
            spqr_partition_index::MappedGlobalNodeNamesView names;
            std::uint64_t raw_nodes = 0;
        };

        StrictBindings bind_strict_inputs(const spqr_partition_index::MappedPartitionViews &mapped)
        {
            if (!mapped.valid())
                strict_fail("outer-v4 mmap owner");
            const auto &outer = mapped.index();
            const std::uint64_t raw_nodes = outer.global_counts().nodes;
            if (raw_nodes == 0u)
                strict_fail("empty raw graph");

            const auto *names_section =
                outer.find_unique_section(spqr_partition_index::global_node_names_section_type);
            if (names_section == nullptr)
            {
                strict_fail("outer-v4 index has no GLOBNAME section");
            }
            const auto postings = spqr_partition_index::haplotype_postings::bind_unique(outer);
            const auto names = bind_partition_strict_global_names(
                outer.section_payload(*names_section), postings, raw_nodes);
            return {postings, names, raw_nodes};
        }

        spqr_topology::AllTopologyCertificate disabled_all_topology_certificate()
        {
            spqr_topology::AllTopologyCertificate certificate;
            certificate.orchestrator_version = 0u;
            certificate.two_sep_factors.adapter_version = 0u;
            certificate.raw_tree_totals.certificate_version = 0u;
            certificate.split_tree_totals.certificate_version = 0u;
            certificate.non_tree_totals.certificate_version = 0u;
            return certificate;
        }

        class StrictSignedUltrabubbleCapture final
            : public spqr_topology::MappedSignedUltrabubbleSink
        {
          public:
            explicit StrictSignedUltrabubbleCapture(
                std::vector<spqr_topology::SignedRawUltrabubbleEvent> &events) noexcept
                : events_(events)
            {
            }

            void push(const spqr_topology::MappedSignedUltrabubbleEvent &mapped) override
            {
                events_.push_back(mapped.event);
            }

          private:
            std::vector<spqr_topology::SignedRawUltrabubbleEvent> &events_;
        };

        class StrictDirectedSuperbubbleCapture final
            : public spqr_topology::MappedDirectedRawSuperbubbleSink
        {
          public:
            explicit StrictDirectedSuperbubbleCapture(
                std::vector<spqr_topology::DirectedRawSuperbubbleEvent> &events) noexcept
                : events_(events)
            {
            }

            void push(const spqr_topology::MappedDirectedRawSuperbubbleEvent &mapped) override
            {
                events_.push_back(mapped.event);
            }

          private:
            std::vector<spqr_topology::DirectedRawSuperbubbleEvent> &events_;
        };

        struct StrictCanonicalBuild
        {
            CanonicalPartitionTwoSep canonical;
            spqr_topology::AllTopologyCertificate all_topology =
                disabled_all_topology_certificate();
            std::vector<spqr_topology::SignedRawUltrabubbleEvent> signed_ultrabubbles;
            std::vector<spqr_topology::DirectedRawSuperbubbleEvent> directed_superbubbles;
            bool all_topology_route = false;
            bool oriented_events_captured = false;
            std::uint32_t effective_workers = 1u;
        };

        std::uint32_t bounded_workers(const spqr_partition_index::MappedPartitionViews &mapped,
                                      std::uint32_t requested)
        {
            if (requested == 0u)
                strict_fail("zero workers");
            const std::uint64_t shards = mapped.shard_count();
            if (shards == 0u)
                strict_fail("empty shard catalogue");
            return static_cast<std::uint32_t>(std::min<std::uint64_t>(requested, shards));
        }

        StrictCanonicalBuild
        build_strict_canonical(const spqr_partition_index::MappedPartitionViews &mapped,
                               const spqr_partition_index::MappedGlobalNodeNamesView &names,
                               std::uint64_t raw_nodes, CompactSelection selection,
                               std::uint32_t requested_workers, bool capture_oriented)
        {
            StrictCanonicalBuild result;
            validate_selection(selection);
            result.oriented_events_captured =
                capture_oriented && selection == CompactSelection::All;
            if (raw_nodes != mapped.index().global_counts().nodes)
            {
                strict_fail("strict raw node count changed after binding");
            }

            result.all_topology_route = true;
            result.effective_workers = bounded_workers(mapped, requested_workers);
            PartitionCanonicalTwoSepCollector universe;
            spqr_topology::AllTopologyWorkspace workspace(result.effective_workers);
            StrictSignedUltrabubbleCapture ultrabubble_capture(result.signed_ultrabubbles);
            StrictDirectedSuperbubbleCapture superbubble_capture(result.directed_superbubbles);
            spqr_topology::MappedTopologyRequest request;
            request.requested_topology_mask = strict_topology_request_mask(selection);
            request.two_sep_sink = &universe;
            if (result.oriented_events_captured)
            {
                request.ultrabubble_sink = &ultrabubble_capture;
                request.superbubble_sink = &superbubble_capture;
            }
            spqr_topology::AllTopologyResult collected =
                spqr_topology::collect_mapped_topologies(mapped, request, workspace);
            if (collected.certificate.orchestrator_version !=
                    spqr_topology::all_topology_orchestrator_version ||
                collected.certificate.workers != result.effective_workers ||
                collected.certificate.shards != mapped.shard_count())
            {
                strict_fail("all-topology orchestration certificate");
            }
            validate_strict_topology_scope(collected.certificate, selection);

            if ((result.oriented_events_captured &&
                 (result.signed_ultrabubbles.size() !=
                      collected.certificate.signed_ultrabubble_events ||
                  result.directed_superbubbles.size() !=
                      collected.certificate.directed_superbubble_events)) ||
                (!result.oriented_events_captured &&
                 (!result.signed_ultrabubbles.empty() || !result.directed_superbubbles.empty())))
            {
                strict_fail("strict oriented event capture counts");
            }

            universe.seal_raw(collected.certificate.two_sep_factors);
            universe.merge_raw_overlay(std::move(collected.topology_overlay));
            result.canonical = universe.finish(names);
            collected.certificate.metrics.record_universe_projection(
                result.canonical.overlay_certificate());
            collected.certificate.metrics.validate(selection == CompactSelection::All);
            result.all_topology = std::move(collected.certificate);
            return result;
        }

        bool same_counts(const spqr_partition_index::GlobalCounts &left,
                         const spqr_partition_index::GlobalCounts &right) noexcept
        {
            return left.nodes == right.nodes && left.edges == right.edges &&
                   left.components == right.components && left.blocks == right.blocks;
        }

        bool same_counts(const spqr_partition_index::ShardCounts &left,
                         const spqr_partition_index::ShardCounts &right) noexcept
        {
            return left.nodes == right.nodes && left.edges == right.edges &&
                   left.components == right.components && left.blocks == right.blocks;
        }

        void
        validate_reader_mapping_identity(const spqr_partition_index::Reader &reader,
                                         const spqr_partition_index::MappedPartitionViews &mapped)
        {
            if (!mapped.valid() ||
                !same_counts(reader.global_counts(), mapped.index().global_counts()) ||
                reader.shards().size() != mapped.index().shards().size() ||
                reader.sections().size() != mapped.index().sections().size())
            {
                strict_fail("Reader/mmap outer-v4 identity");
            }
            for (std::size_t index = 0; index != reader.shards().size(); ++index)
            {
                const auto &left = reader.shards()[index];
                const auto &right = mapped.index().shards()[index].descriptor;
                if (left.offset != right.offset || left.size != right.size ||
                    !same_counts(left.counts, right.counts))
                {
                    strict_fail("Reader/mmap shard identity");
                }
            }
            for (std::size_t index = 0; index != reader.sections().size(); ++index)
            {
                const auto &left = reader.sections()[index];
                const auto &right = mapped.index().sections()[index].descriptor;
                if (left.type != right.type || left.offset != right.offset ||
                    left.size != right.size)
                {
                    strict_fail("Reader/mmap section identity");
                }
            }
        }

        void validate_mapped_certificate(const PartitionStrictMappedCertificate &certificate,
                                         std::size_t canonical_names)
        {
            validate_selection(certificate.selection);
            validate_classifier_certificate_fields(certificate.classifier, canonical_names,
                                                   certificate.classifier.emitted_pairs);
            if (certificate.reload_version != 1u || certificate.requested_workers == 0u ||
                certificate.effective_workers == 0u || certificate.consumer_calls != 1u ||
                certificate.classifier.selection != CompactSelection::All ||
                !certificate.all_topology_route ||
                certificate.all_topology.orchestrator_version !=
                    spqr_topology::all_topology_orchestrator_version ||
                certificate.all_topology.workers != certificate.effective_workers ||
                certificate.overlay_merge.merge_version != 2u)
            {
                strict_fail("mapped strict callback certificate");
            }
            validate_strict_topology_scope(certificate.all_topology, certificate.selection);
        }

        class StreamWriterRowSink final : public PartitionAllRowSink
        {
          public:
            explicit StreamWriterRowSink(PartitionAllStreamWriter &writer) noexcept
                : writer_(writer)
            {
            }

            void push(const PartitionAllRow &row) override { writer_.push(row); }

          private:
            PartitionAllStreamWriter &writer_;
        };

        class StrictVectorRowSink final : public PartitionAllRowSink
        {
          public:
            explicit StrictVectorRowSink(std::vector<PartitionAllRow> &rows) noexcept : rows_(rows)
            {
            }

            void push(const PartitionAllRow &row) override { rows_.push_back(row); }

          private:
            std::vector<PartitionAllRow> &rows_;
        };

        std::string
        render_oriented_name(const spqr_partition_index::MappedGlobalNodeNamesView &names,
                             std::uint64_t raw)
        {
            if (raw >= names.count() || raw >= names.trash_begin())
            {
                strict_fail("oriented event raw endpoint");
            }
            const auto borrowed = names.name(raw);
            if (borrowed.is_string())
            {
                const std::string_view value = borrowed.string_view_value();
                if (value.empty())
                    strict_fail("empty oriented event name");
                return std::string(value);
            }
            std::array<char, 20> storage{};
            const auto encoded = std::to_chars(storage.data(), storage.data() + storage.size(),
                                               borrowed.numeric_value());
            if (encoded.ec != std::errc{})
            {
                strict_fail("numeric oriented event name");
            }
            return std::string(storage.data(), encoded.ptr);
        }

        NameId find_oriented_name(const std::vector<std::string> &names, const std::string &value)
        {
            const auto found = std::lower_bound(names.begin(), names.end(), value);
            if (found == names.end() || *found != value)
            {
                strict_fail("oriented event name was not interned");
            }
            const std::size_t index = static_cast<std::size_t>(found - names.begin());
            if (index > std::numeric_limits<NameId>::max())
            {
                strict_fail("oriented name id overflow");
            }
            return static_cast<NameId>(index);
        }

        StrengthClass strict_profile_strength(std::uint32_t first, std::uint32_t second) noexcept
        {
            if (first == 0u || second == 0u)
            {
                return StrengthClass::Unknown;
            }
            return first == second ? StrengthClass::Iso : StrengthClass::Allo;
        }

        struct StrictOrientedRows
        {
            std::vector<std::string> names;
            std::vector<NameId> bidirected_name_remap;
            PartitionAllOrientedOverlay overlay;
        };

        StrictOrientedRows build_strict_oriented_rows(const StrictCanonicalBuild &built,
                                                      const StrictBindings &bindings)
        {
            StrictOrientedRows result;
            const auto &bidirected_names = built.canonical.candidates().names;
            const std::size_t half_max = std::vector<std::uint64_t>{}.max_size() / 2u;
            if (built.directed_superbubbles.size() > half_max ||
                built.signed_ultrabubbles.size() > half_max - built.directed_superbubbles.size())
            {
                strict_fail("oriented event ordinal capacity");
            }
            std::vector<std::uint64_t> event_ordinals;
            event_ordinals.reserve(
                (built.directed_superbubbles.size() + built.signed_ultrabubbles.size()) * 2u);
            for (const auto &event : built.directed_superbubbles)
            {
                event_ordinals.push_back(event.source_global_raw_ordinal);
                event_ordinals.push_back(event.target_global_raw_ordinal);
            }
            for (const auto &event : built.signed_ultrabubbles)
            {
                event_ordinals.push_back(event.first_raw_ordinal);
                event_ordinals.push_back(event.second_raw_ordinal);
            }
            std::sort(event_ordinals.begin(), event_ordinals.end());
            event_ordinals.erase(std::unique(event_ordinals.begin(), event_ordinals.end()),
                                 event_ordinals.end());

            result.names = bidirected_names;
            if (event_ordinals.size() > result.names.max_size() - result.names.size())
            {
                strict_fail("oriented output name capacity");
            }
            result.names.reserve(result.names.size() + event_ordinals.size());
            for (const std::uint64_t raw : event_ordinals)
            {
                result.names.push_back(render_oriented_name(bindings.names, raw));
            }
            std::sort(result.names.begin(), result.names.end());
            result.names.erase(std::unique(result.names.begin(), result.names.end()),
                               result.names.end());

            std::vector<NameId> event_name_ids;
            event_name_ids.reserve(event_ordinals.size());
            for (const std::uint64_t raw : event_ordinals)
            {
                event_name_ids.push_back(
                    find_oriented_name(result.names, render_oriented_name(bindings.names, raw)));
            }
            const std::uint64_t maximum_names =
                static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u;
            if (result.names.size() > maximum_names)
            {
                strict_fail("oriented output name table exceeds NameId");
            }

            result.bidirected_name_remap.reserve(bidirected_names.size());
            for (const std::string &name : bidirected_names)
            {
                result.bidirected_name_remap.push_back(find_oriented_name(result.names, name));
            }

            std::vector<std::uint32_t> profiles(result.names.size(), invalid_partition_profile_id);
            std::vector<std::uint8_t> profile_bound(result.names.size(), 0u);
            const auto bind_profile = [&](NameId name, std::uint64_t raw)
            {
                if (raw >= bindings.raw_nodes)
                {
                    strict_fail("oriented haplotype postings raw endpoint");
                }
                const std::uint32_t profile = bindings.postings.profile_id(raw);
                if (profile_bound[name] != 0u && profiles[name] != profile)
                {
                    strict_fail(
                        "aliased oriented names have different haplotype postings profiles");
                }
                profiles[name] = profile;
                profile_bound[name] = 1u;
                return profile;
            };

            for (std::size_t old_name = 0u; old_name != bidirected_names.size(); ++old_name)
            {
                const NameId mapped = result.bidirected_name_remap[old_name];
                const CanonicalRawOrdinalSpan ordinals =
                    built.canonical.raw_ordinals(static_cast<NameId>(old_name));
                if (ordinals.size == 0u)
                {
                    strict_fail("bidirected name has no raw profile binding");
                }
                for (std::uint64_t index = 0u; index != ordinals.size; ++index)
                {
                    (void)bind_profile(mapped, ordinals.at(index));
                }
            }

            const auto endpoint = [&](std::uint64_t raw)
            {
                const auto found =
                    std::lower_bound(event_ordinals.begin(), event_ordinals.end(), raw);
                if (found == event_ordinals.end() || *found != raw)
                {
                    strict_fail("oriented event ordinal was not interned");
                }
                const std::size_t index = static_cast<std::size_t>(found - event_ordinals.begin());
                const NameId name = event_name_ids.at(index);
                const std::uint32_t profile = bind_profile(name, raw);
                return std::pair<NameId, std::uint32_t>{name, profile};
            };

            std::vector<PartitionAllRow> superbubbles;
            superbubbles.reserve(built.directed_superbubbles.size());
            constexpr std::uint8_t superbubble_mask =
                static_cast<std::uint8_t>(TopologySuperbubble);
            for (const auto &event : built.directed_superbubbles)
            {
                const auto source = endpoint(event.source_global_raw_ordinal);
                const auto target = endpoint(event.target_global_raw_ordinal);
                PartitionAllRow row;
                row.first = source.first;
                row.second = target.first;
                row.strength = strict_profile_strength(source.second, target.second);
                row.topology_mask = superbubble_mask;
                row.nontrivial_topology_mask = event.nontrivial ? superbubble_mask : 0u;
                row.first_profile = source.second;
                row.second_profile = target.second;
                row.first_reverse = event.source_reverse;
                row.second_reverse = event.target_reverse;
                superbubbles.push_back(row);
            }

            std::vector<PartitionAllRow> ultrabubbles;
            ultrabubbles.reserve(built.signed_ultrabubbles.size());
            for (const auto &event : built.signed_ultrabubbles)
            {
                const auto first = endpoint(event.first_raw_ordinal);
                const auto second = endpoint(event.second_raw_ordinal);
                PartitionAllRow row;
                row.first = first.first;
                row.second = second.first;
                row.strength = strict_profile_strength(first.second, second.second);
                row.topology_mask = event.topology_mask;
                row.nontrivial_topology_mask = event.nontrivial_topology_mask;
                row.first_profile = first.second;
                row.second_profile = second.second;
                const PartitionUltrabubbleHandleOrientation orientation =
                    partition_ultrabubble_sides_to_handle_orientation(event.first_sign,
                                                                      event.second_sign);
                row.first_reverse = orientation.first_reverse;
                row.second_reverse = orientation.second_reverse;
                ultrabubbles.push_back(row);
            }

            result.overlay = reduce_partition_all_oriented_events(std::move(superbubbles),
                                                                  std::move(ultrabubbles));
            if (result.overlay.certificate.input_superbubble_events !=
                    built.directed_superbubbles.size() ||
                result.overlay.certificate.input_ultrabubble_events !=
                    built.signed_ultrabubbles.size())
            {
                strict_fail("oriented overlay input event counts");
            }
            return result;
        }

        void
        validate_strict_stream_certificate_impl(const PartitionStrictStreamCertificate &certificate)
        {
            if (certificate.reload_version != 4u)
            {
                strict_fail("strict TOPVIEW stream certificate version");
            }
            validate_selection(certificate.selection);
            const auto &writer = certificate.writer;
            if (!certificate.all_topology_route || certificate.requested_workers == 0u ||
                certificate.effective_workers == 0u ||
                certificate.effective_workers > certificate.requested_workers ||
                writer.writer_version != 3u || writer.sinks.size() != 1u ||
                writer.sinks.front().selection != certificate.selection)
            {
                strict_fail("strict TOPVIEW stream certificate");
            }
            validate_partition_top_view_merge_certificate(certificate.top_view, writer);

            // Version 4 does not use the classifier counts. They must be zero
            if (certificate.classifier.input_pairs != 0u ||
                certificate.classifier.emitted_pairs != 0u ||
                certificate.oriented_overlay.input_superbubble_events != 0u ||
                certificate.oriented_overlay.input_ultrabubble_events != 0u ||
                certificate.oriented_overlay.emitted_rows != 0u ||
                certificate.oriented_merge.bidirected_input_rows != 0u ||
                certificate.oriented_merge.oriented_overlay_rows != 0u ||
                certificate.oriented_merge.emitted_rows != 0u)
            {
                strict_fail("mixed legacy/TOPVIEW stream certificate");
            }
        }

        template <class Consumer>
        PartitionStrictMappedCertificate
        reload_partition_strict_mapped_impl(const spqr_partition_index::Reader &reader,
                                            const std::string &outer_v4_path, std::uint32_t workers,
                                            CompactSelection selection, bool capture_oriented,
                                            Consumer &&consumer)
        {
            validate_selection(selection);
            if (outer_v4_path.empty() || workers == 0u)
            {
                strict_fail("mapped strict callback arguments");
            }

            spqr_partition_index::MappedPartitionViews mapped(outer_v4_path);
            validate_reader_mapping_identity(reader, mapped);
            const StrictBindings bindings = bind_strict_inputs(mapped);
            StrictCanonicalBuild built = build_strict_canonical(
                mapped, bindings.names, bindings.raw_nodes, selection, workers, capture_oriented);

            PartitionStrictMappedCertificate certificate;
            certificate.selection = selection;
            certificate.all_topology_route = built.all_topology_route;
            certificate.requested_workers = workers;
            certificate.effective_workers = built.effective_workers;
            certificate.overlay_merge = built.canonical.overlay_certificate();
            certificate.all_topology = built.all_topology;

            // All checks are done before the callback, and it runs once and can't be replayed
            certificate.consumer_calls = 1u;
            certificate.classifier = consumer(built, bindings);
            validate_mapped_certificate(certificate, built.canonical.candidates().names.size());
            return certificate;
        }

    }

    void validate_partition_strict_stream_certificate(
        const PartitionStrictStreamCertificate &certificate)
    {
        validate_strict_stream_certificate_impl(certificate);
    }

    spqr_partition_index::MappedGlobalNodeNamesView bind_partition_strict_global_names(
        spqr_partition_index::MappedOuterV4Index::ByteSpan payload,
        const spqr_partition_index::haplotype_postings::View &postings,
        std::uint64_t expected_graph_nodes)
    {
        if (payload.data == nullptr || payload.size == 0u ||
            payload.size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            strict_fail("GLOBNAME payload");
        }
        if (!postings.valid() || postings.counts().graph_nodes != expected_graph_nodes ||
            !postings.has_exact_payload_fingerprints() || !postings.has_canonical_name_union() ||
            !postings.topology_validated())
        {
            strict_fail("haplotype postings binding");
        }

        auto names = spqr_partition_index::MappedGlobalNodeNamesView::bind_shallow(payload);
        if (!names.valid() || names.count() != expected_graph_nodes ||
            names.trash_begin() > names.count())
        {
            strict_fail("GLOBNAME node binding");
        }

        const std::string_view bytes(reinterpret_cast<const char *>(payload.data),
                                     static_cast<std::size_t>(payload.size));
        const std::string digest = bfcore::sha256_hex(bytes);
        if (!digest_matches_hex(postings.header().globname_fingerprint, digest))
        {
            strict_fail("GLOBNAME payload fingerprint does not match haplotype postings");
        }
        return names;
    }

    bool try_write_empty_partition_haplotype_selection(const std::string &index_path,
                                                       const std::string &output_path,
                                                       CompactSelection selection)
    {
        if (selection != CompactSelection::Iso && selection != CompactSelection::Allo &&
            selection != CompactSelection::Haplo)
            return false;
        if (index_path.empty() || output_path.empty() || index_path == output_path)
            strict_fail("empty haplotype projection paths");
        namespace spi = spqr_partition_index;
        spi::MappedOuterV4Index outer(index_path);
        const auto postings = spi::haplotype_postings::bind_unique(outer);
        // bind_unique already checked the encoding, so a zero row count does not mean empty
        if (postings.encoding() != spi::haplotype_postings::Encoding::empty_implicit_zero)
            return false;
        const auto *names_section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!names_section)
            strict_fail("generic SPQR reload requires GLOBNAME");
        const auto names = bind_partition_strict_global_names(
            outer.section_payload(*names_section), postings, outer.global_counts().nodes);
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            strict_fail("generic raw SPQR query cannot consume oriented shards");
        if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto profile = outer.section_payload(*section);
            if (profile.size != 3u || std::memcmp(profile.data, "raw", 3u) != 0)
                strict_fail("generic raw SPQR query requires the raw graph profile");
        }
        if (names.count() == 0u || names.count() > std::numeric_limits<std::uint32_t>::max())
            strict_fail("canonical namespace exceeds u32");
        write_empty_haplotype_selection_atomic(selection, output_path);
        std::cerr << "[spqri-empty-support] projection=iso-or-allo "
                     "source=validated-haplotype postings structural_query_skipped=1\n";
        return true;
    }

    PartitionStrictStreamCertificate
    reload_partition_strict_to_tsv(const std::string &outer_v4_path, const std::string &output_path,
                                   CompactSelection selection, bool include_trivial,
                                   std::uint32_t workers)
    {
        validate_selection(selection);
        if (outer_v4_path.empty() || output_path.empty() || outer_v4_path == output_path)
        {
            strict_fail("strict TOPVIEW stream paths");
        }
        if (workers == 0u)
            strict_fail("zero workers");

        // Bubbles are never read from the index. Recompute them from the mapped trees
        PartitionTopViewStreamResult streamed = compute_partition_spqr_to_tsv(
            outer_v4_path, output_path, selection, include_trivial, workers);

        PartitionStrictStreamCertificate certificate;
        certificate.selection = selection;
        certificate.all_topology_route = true;
        certificate.requested_workers = workers;
        certificate.effective_workers = workers;
        certificate.writer = std::move(streamed.writer);
        certificate.top_view = std::move(streamed.merge);
        validate_partition_strict_stream_certificate(certificate);
        return certificate;
    }

}
