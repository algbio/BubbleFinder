// Minimality check behind --minimality on, which keeps a pair of bubble ends only when the region between them is
// not just a chain of smaller bubbles. spqri-project also writes a smaller copy of an index with only the data this
// check reads, so these queries read less.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "util/minimality.hpp"
#include "util/all_topology.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/query_memory_profile.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/index_haplotypes.hpp"
#include "util/top_view.hpp"
#include "util/safe_files.hpp"

// Finds the minimal pairs (see --minimality) block by block.
namespace bf_private_minimality
{
    namespace
    {
        std::atomic<bool> enabled{false};
        std::atomic<bool> source_catalogue_elision{false};
        // True when this query turned on tracking of endpoint sides (plus or minus)
        bool signed_query_scopes = false;
        std::mutex mutex;
        std::set<std::uint64_t> completed;
        std::vector<Pair> raw_pairs;
        std::vector<RawPair32> raw_pairs32;
        // Filled only for signed minimum queries. Sign combinations in the same order as raw_pairs
        std::vector<std::uint8_t> raw_combos;
        std::vector<std::uint8_t> raw_combos32;
        bool signed_pairs = false;
        bool sealed = false;
        bool active = false;
        std::thread::id owner_thread;
        std::optional<spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView>
            borrowed_authority;
    }
    bool query_enabled() noexcept
    {
        return enabled.load(std::memory_order_relaxed);
    }
    bool source_minimum_catalogue_elision_enabled() noexcept
    {
        return source_catalogue_elision.load(std::memory_order_relaxed);
    }
    ScopedSourceMinimumCatalogue::ScopedSourceMinimumCatalogue(bool allowed)
    {
        const auto *option = std::getenv("BF_EXPERIMENTAL_SOURCE_MINIMUM_C0_ELISION");
        enabled_ = allowed && query_enabled() && option && option[0] == '1';
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || source_catalogue_elision.load(std::memory_order_relaxed))
            throw std::logic_error("source minimum catalogue scope binding");
        source_catalogue_elision.store(true, std::memory_order_relaxed);
    }
    ScopedSourceMinimumCatalogue::~ScopedSourceMinimumCatalogue()
    {
        if (enabled_)
            source_catalogue_elision.store(false, std::memory_order_relaxed);
    }
    void configure_query(bool value)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (active)
            throw std::logic_error("minimum query already started");
        enabled.store(value, std::memory_order_relaxed);
    }
    ScopedQuery::ScopedQuery() : enabled_(query_enabled())
    {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex);
        if (active)
        {
            if (owner_thread == std::this_thread::get_id())
            {
                enabled_ = false;
                return;
            }
            throw std::logic_error("concurrent minimum queries are not supported");
        }
        if (!completed.empty() || !raw_pairs.empty() || !raw_pairs32.empty() ||
            !raw_combos.empty() || !raw_combos32.empty())
            throw std::logic_error("minimum query state was not released");
        active = true;
        signed_pairs = false;
        owner_thread = std::this_thread::get_id();
        sealed = false;
        // Unless only bare facts are asked for, collectors add the sides of each 2 separation pair
        signed_query_scopes = !haplobubble::signed_endpoints::bare_facts_requested();
        if (signed_query_scopes)
        {
            haplobubble::signed_endpoints::g_query64_minimum_side_scopes.fetch_add(
                1u, std::memory_order_acq_rel);
            haplobubble::signed_endpoints::g_narrow_minimum_side_scopes.fetch_add(
                1u, std::memory_order_acq_rel);
        }
    }
    ScopedQuery::~ScopedQuery()
    {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex);
        std::set<std::uint64_t>().swap(completed);
        std::vector<Pair>().swap(raw_pairs);
        std::vector<RawPair32>().swap(raw_pairs32);
        std::vector<std::uint8_t>().swap(raw_combos);
        std::vector<std::uint8_t>().swap(raw_combos32);
        signed_pairs = false;
        if (signed_query_scopes)
        {
            haplobubble::signed_endpoints::g_query64_minimum_side_scopes.fetch_sub(
                1u, std::memory_order_acq_rel);
            haplobubble::signed_endpoints::g_narrow_minimum_side_scopes.fetch_sub(
                1u, std::memory_order_acq_rel);
        }
        signed_query_scopes = false;
        active = false;
        source_catalogue_elision.store(false, std::memory_order_relaxed);
        owner_thread = {};
        borrowed_authority.reset();
        sealed = false;
    }
    ScopedCanonicalAuthority::ScopedCanonicalAuthority(
        const spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView
            &authority)
        : enabled_(query_enabled())
    {
        if (!enabled_)
            return;
        // TSV readers scan names in rank order, so build the name tables now
        authority.materialize();
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || borrowed_authority)
            throw std::logic_error("minimum canonical authority lifetime");
        borrowed_authority = authority;
    }
    ScopedCanonicalAuthority::~ScopedCanonicalAuthority()
    {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex);
        borrowed_authority.reset();
    }
    std::optional<spqr_partition_index::top_view::writer::ValidatedCanonicalNameNamespaceView>
    canonical_authority()
    {
        std::lock_guard<std::mutex> lock(mutex);
        return borrowed_authority;
    }
    namespace
    {
        template <class P>
        void append_block(std::vector<P> &pairs, std::vector<std::uint8_t> &combos,
                          std::vector<P> &&retained, std::vector<std::uint8_t> &&retained_combos)
        {
            if (!retained_combos.empty() && retained_combos.size() != retained.size())
                throw std::logic_error("signed minimum pair/combination binding");
            const bool sided = !retained_combos.empty();
            if (sided && !signed_pairs)
            {
                signed_pairs = true;
                raw_combos.assign(raw_pairs.size(), 0u);
                raw_combos32.assign(raw_pairs32.size(), 0u);
            }
            const auto previous = pairs.size();
            if (pairs.empty())
                pairs = std::move(retained);
            else
                pairs.insert(pairs.end(), retained.begin(), retained.end());
            if (!signed_pairs)
                return;
            if (!sided)
                combos.resize(pairs.size(), 0u);
            else if (combos.empty() && previous == 0u)
                combos = std::move(retained_combos);
            else
                combos.insert(combos.end(), retained_combos.begin(), retained_combos.end());
        }
    }
    void append_completed_pairs(std::uint64_t global_block, std::vector<Pair> retained,
                                std::vector<std::uint8_t> combos)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || sealed || !completed.insert(global_block).second)
            throw std::logic_error("duplicate/late physical minimum block");
        append_block(raw_pairs, raw_combos, std::move(retained), std::move(combos));
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
            std::fprintf(
                stderr,
                "[diagnostic-memory] minimum_raw_witness_bytes=16 occurrences=%zu capacity_bytes=%zu\n",
                raw_pairs.size(), raw_pairs.capacity() * sizeof(Pair));
#endif
    }
    void append_completed_pairs32(std::uint64_t global_block, std::vector<RawPair32> retained,
                                  std::vector<std::uint8_t> combos)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || sealed || !completed.insert(global_block).second)
            throw std::logic_error("duplicate/late physical minimum block");
        append_block(raw_pairs32, raw_combos32, std::move(retained), std::move(combos));
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
            std::fprintf(
                stderr,
                "[diagnostic-memory] minimum_raw_witness_bytes=8 occurrences=%zu capacity_bytes=%zu\n",
                raw_pairs32.size(), raw_pairs32.capacity() * sizeof(RawPair32));
#endif
    }
    void
    consume_completed_block(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                            const spqr_partition_index::topology_view::MappedTopologyView &topology,
                            const spqr_partition_index::topology_view::TopologyBlockRecord &block,
                            std::uint64_t raw_nodes, std::uint64_t global_block,
                            const haplobubble::TwoSepBlockCertificate &certificate,
                            bool prepared_plan_only,
                            const haplobubble::spqr_topology::SideTableView *side_table)
    {
        if (!query_enabled())
            return;
        haplobubble::OuterProjectionStorage storage;
        const auto projection =
            haplobubble::make_outer_raw_projection(topology, block, raw_nodes, storage);
        if (block.input_edge_begin > block.input_edge_end ||
            block.input_edge_end > topology.block_input_endpoints().size)
            throw std::invalid_argument("minimum physical input edge range");
        const auto physical_lookup = [&](std::size_t index) -> Pair
        {
            const auto edge = topology.block_input_endpoints().at(block.input_edge_begin + index);
            const auto a = projection.to_raw_global(projection.state, edge.source);
            const auto b = projection.to_raw_global(projection.state, edge.target);
            return {std::min(a, b), std::max(a, b)};
        };
        const auto physical = PhysicalInputEdgeView::borrow(
            block.input_edge_end - block.input_edge_begin, physical_lookup);
        // No copy of the edge table. Each real edge still checks its own input pair
        const auto binding = "serial-region-block-" + std::to_string(global_block);
        std::vector<Pair> retained;
        std::vector<std::uint8_t> combos;
        const bool signed_minimum = haplobubble::signed_endpoints::narrow_minimum_sides();
        if (signed_minimum && (!side_table || !side_table->valid() ||
                               side_table->tree_nodes != tree.tree_node_count()))
            throw std::logic_error("signed minimum: block side table missing");
        // Gives the side of a real edge end in the block, from the edge direction in the topology data
        struct RealSide
        {
            const spqr_partition_index::topology_view::MappedTopologyView *topology;
            std::uint64_t begin;
            static std::uint8_t at(const void *state, std::uint64_t edge, std::uint32_t local)
            {
                const auto &self = *static_cast<const RealSide *>(state);
                const auto index = self.begin + edge;
                const auto endpoints = self.topology->block_input_endpoints().at(index);
                return topology_real_side(self.topology->block_input_orientations().at(index),
                                          endpoints.source, endpoints.target, local);
            }
        } real_side_state{&topology, block.input_edge_begin};
        if (tree.compact_backed())
        {
            // Uses ids local to the block. Allowed only if local ids map one to one to graph ids
            const auto local_lookup = [&](std::size_t index) -> Pair
            {
                const auto edge =
                    topology.block_input_endpoints().at(block.input_edge_begin + index);
                return {edge.source, edge.target};
            };
            const auto local_physical = BlockLocalPhysicalInputEdgeView::borrow(
                physical, local_lookup, projection, global_block);
            // Shares the existing compressed tree, so it is not rebuilt or freed twice
            CompactMinimumSides compact_sides;
            if (signed_minimum)
                compact_sides = {
                    {side_table->bytes, side_table->tree_nodes}, &real_side_state, &RealSide::at};
            auto minimum = bind_compact_native_minimum(
                tree.compact_owner()->private_minimum_plan_lease(), projection, physical,
                global_block, binding, false, nullptr, &certificate, true, true, prepared_plan_only,
                true, true, false, &local_physical, true, tree.compact_owner(),
                signed_minimum ? &compact_sides : nullptr);
            retained = signed_minimum ? minimum.take_unordered_retained_pairs(combos)
                                      : minimum.take_unordered_retained_pairs();
            if (block.input_edge_end - block.input_edge_begin >= (1u << 20u))
                bfcore::profile_query_memory("minimum_pairs_taken", tree.tree_node_count(),
                                             retained.size());
        }
        else
        {
            NarrowMinimumSides normalized_sides;
            if (signed_minimum)
                normalized_sides = {
                    {side_table->bytes, side_table->tree_nodes}, &real_side_state, &RealSide::at};
            auto minimum = bind_normalized_raw_sp_after_native_pass(
                haplobubble::borrow_generic_spqr_tree(tree), projection, physical, global_block,
                binding, certificate, {},
                // Private test switch. Keep the node id checks, but skip the lazy cache
                RigidAdmissionPolicy::NativeFamilyRelative, true, false, true,
                signed_minimum ? &normalized_sides : nullptr);
            retained = signed_minimum ? minimum.take_unordered_retained_pairs(combos)
                                      : minimum.take_unordered_retained_pairs();
        }
        const bool profile_memory = block.input_edge_end - block.input_edge_begin >= (1u << 20u);
        if (profile_memory)
            bfcore::profile_query_memory("minimum_binder_released", tree.tree_node_count(),
                                         retained.size());
        append_completed_pairs(global_block, std::move(retained), std::move(combos));
        if (profile_memory)
        {
            std::lock_guard<std::mutex> lock(mutex);
            bfcore::profile_query_columns("minimum_raw_pairs",
                                          {{"raw_pair_bytes", bfcore::capacity_bytes(raw_pairs)},
                                           {"raw_combo_bytes", bfcore::capacity_bytes(raw_combos)},
                                           {"raw_pairs", raw_pairs.size()}});
        }
    }
    RawPairHandoff take_raw_candidates_after_join(bool has_rank_authority)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!active || !query_enabled() || sealed)
            throw std::logic_error("minimum query unbound/replayed");
        sealed = true;
        // All producers are done and later calls fail, so free the big completed set now
        std::set<std::uint64_t>().swap(completed);
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        // Test only. Hash the pair order at the join, before any sort
        if (std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
        {
            std::uint64_t digest = 1469598103934665603ull;
            const auto mix = [&](std::uint64_t value)
            {
                for (unsigned byte = 0; byte < 8u; ++byte)
                {
                    digest ^= (value >> (8u * byte)) & 0xffu;
                    digest *= 1099511628211ull;
                }
            };
            for (const auto &pair : raw_pairs)
            {
                mix(pair.first);
                mix(pair.second);
            }
            mix(~std::uint64_t{0});
            for (const auto &pair : raw_pairs32)
            {
                mix(pair.first);
                mix(pair.second);
            }
            std::fprintf(
                stderr,
                "[diagnostic-memory] minimum_raw_sequence occurrences64=%zu occurrences32=%zu fnv1a64=%016llx\n",
                raw_pairs.size(), raw_pairs32.size(), static_cast<unsigned long long>(digest));
        }
#endif
        const auto kind = has_rank_authority ? u32_pair_sort_kind(raw_pairs) : PairSortKind::Detect;
        const auto kind32 =
            has_rank_authority ? u32_pair_sort_kind(raw_pairs32) : PairSortKind::Detect;
        const bool defer_wide = has_rank_authority && kind == PairSortKind::Radix32;
        const bool defer_compact = has_rank_authority && kind32 == PairSortKind::Radix32;
        const bool deferred = defer_wide || defer_compact;
        // All pairs are known here, and dropping repeats before mapping gives the same result.
        // So delay it only when it needs extra memory
        if (signed_pairs)
        {
            if (raw_combos.size() != raw_pairs.size() || raw_combos32.size() != raw_pairs32.size())
                throw std::logic_error("signed minimum combinations lost their pairs");
            if (!defer_wide)
            {
                sort_u32_pairs_with_payload(raw_pairs, raw_combos, kind);
                unique_pairs_with_payload(raw_pairs, raw_combos);
            }
            if (!defer_compact)
            {
                sort_u32_pairs_with_payload(raw_pairs32, raw_combos32, kind32);
                unique_pairs_with_payload(raw_pairs32, raw_combos32);
            }
            return {std::move(raw_pairs), deferred, std::move(raw_pairs32), std::move(raw_combos),
                    std::move(raw_combos32)};
        }
        if (!defer_wide)
        {
            sort_u32_pairs(raw_pairs, kind);
            raw_pairs.erase(std::unique(raw_pairs.begin(), raw_pairs.end()), raw_pairs.end());
        }
        if (!defer_compact)
        {
            sort_u32_pairs(raw_pairs32, kind32);
            raw_pairs32.erase(std::unique(raw_pairs32.begin(), raw_pairs32.end()),
                              raw_pairs32.end());
        }
        return {std::move(raw_pairs), deferred, std::move(raw_pairs32)};
    }
}

// Builds a smaller copy of the index for `all --minimality on`, leaving out two big sections
// it does not need.
namespace bfcore::spqri_projection
{
    namespace
    {
        namespace pi = spqr_partition_index;
        namespace hp = pi::haplotype_postings;
        namespace sv = pi::spqr_view;
        namespace tv = pi::topology_view;
        namespace nw = pi::top_view::writer;
        namespace dv = pi::split_view;
        constexpr std::uint64_t outer_header_bytes = 72;
        // Keep the same offset inside each 4 KiB page so arrays stay aligned. Adds at most 4095 bytes per gap
        constexpr std::uint64_t copy_alignment = 4096;

        [[noreturn]] void fail(const std::string &message)
        {
            throw std::runtime_error(message);
        }

        std::string type_name(const pi::SectionType &type)
        {
            const auto end = std::find(type.begin(), type.end(), '\0');
            return {type.begin(), end};
        }

        std::string json_string(std::string_view value)
        {
            constexpr char hex[] = "0123456789abcdef";
            std::string result = "\"";
            for (const unsigned char byte : value)
            {
                if (byte == '"' || byte == '\\')
                {
                    result += '\\';
                    result += static_cast<char>(byte);
                }
                else if (byte < 32)
                {
                    result += "\\u00";
                    result += hex[byte >> 4];
                    result += hex[byte & 15];
                }
                else
                    result += static_cast<char>(byte);
            }
            return result + '"';
        }

        bool valid_sha256(const std::string &value)
        {
            return value.size() == 64 &&
                   std::all_of(value.begin(), value.end(), [](char c)
                               { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
        }

        std::string digest_hex(const hp::Sha256Digest &value)
        {
            const auto hex = bfcore::sha256_hex_chars(value);
            return {hex.data(), hex.size()};
        }

        struct SourceStamp
        {
            struct stat value
            {
            };
            explicit SourceStamp(const std::string &path)
            {
                if (::stat(path.c_str(), &value) != 0 || !S_ISREG(value.st_mode))
                    fail("input must be a readable regular file: " + path);
            }
            void require_unchanged(const std::string &path) const
            {
                const SourceStamp now(path);
                const auto &other = now.value;
                if (value.st_dev != other.st_dev || value.st_ino != other.st_ino ||
                    value.st_size != other.st_size ||
                    value.st_mtim.tv_sec != other.st_mtim.tv_sec ||
                    value.st_mtim.tv_nsec != other.st_mtim.tv_nsec ||
                    value.st_ctim.tv_sec != other.st_ctim.tv_sec ||
                    value.st_ctim.tv_nsec != other.st_ctim.tv_nsec)
                    fail("source changed during projection");
            }
        };

        void require_new_output(const std::string &path)
        {
            struct stat value
            {
            };
            if (::lstat(path.c_str(), &value) == 0 || errno != ENOENT)
                fail("output already exists or cannot be inspected: " + path);
        }

        class StagedOutput
        {
          public:
            explicit StagedOutput(const std::string &output) : path_(output + ".project.XXXXXX")
            {
                const int descriptor = ::mkstemp(path_.data());
                if (descriptor < 0)
                    fail("cannot create output sibling: " + output);
                ::close(descriptor);
            }
            ~StagedOutput() { ::unlink(path_.c_str()); }
            const std::string &path() const noexcept { return path_; }
            void publish(const std::string &output)
            {
                // a hard link never overwrites, even if someone creates the file after the check
                if (::link(path_.c_str(), output.c_str()) != 0)
                    fail("cannot publish new output without replacing an existing file: " + output +
                         ": " + std::strerror(errno));
            }

          private:
            std::string path_;
        };

        struct Payload
        {
            std::uint64_t offset = 0, bytes = 0, ordinal = 0, output_offset = 0;
            bool shard = false, omitted = false;
            std::string sha256;
        };

        bool omitted_type(const pi::SectionType &type)
        {
            return type == pi::global_haplotypes_section_type || type == dv::dir_spqr_section_type;
        }

        bool supported_type(const pi::SectionType &type)
        {
            return type == pi::global_node_names_section_type ||
                   type == pi::global_haplotypes_section_type ||
                   type == pi::haplotype_postings_section_type ||
                   type == nw::canonical_names_section_type ||
                   type == pi::graph_profile_section_type ||
                   type == pi::wide_graph_component_section_type ||
                   type == pi::residual_graph_edges_section_type ||
                   type == pi::block_cut_section_type ||
                   type == pi::block_cut_degrees_section_type ||
                   type == pi::source_carrier_metadata_section_type ||
                   type == sv::spqr_view_section_type || type == tv::topology_section_type ||
                   type == dv::dir_spqr_section_type;
        }

        const pi::MappedOuterV4Index::MappedSection &
        require_section(const pi::MappedOuterV4Index &outer, const pi::SectionType &type)
        {
            const auto *section = outer.find_unique_section(type);
            if (!section)
                fail("required section is missing: " + type_name(type));
            return *section;
        }

        std::string_view rendered_name(const pi::BorrowedGlobalNodeName &name,
                                       std::array<char, 32> &storage)
        {
            if (name.is_string())
                return name.string_view_value();
            const auto converted = std::to_chars(storage.data(), storage.data() + storage.size(),
                                                 name.numeric_value());
            if (converted.ec != std::errc{})
                fail("cannot render global node name");
            return {storage.data(), static_cast<std::size_t>(converted.ptr - storage.data())};
        }

        void validate_names(const pi::MappedOuterV4Index &outer, const hp::View &postings,
                            bool deep)
        {
            const auto bytes =
                outer.section_payload(require_section(outer, pi::global_node_names_section_type));
            const auto names = pi::MappedGlobalNodeNamesView::bind_shallow(bytes);
            if (names.count() != outer.global_counts().nodes)
                fail("GLOBNAME node count differs");
            const auto index =
                outer.section_payload(require_section(outer, nw::canonical_names_section_type));
            const nw::CanonicalNameNamespaceStorage authority(
                index.data, index.size, names.count(), postings.header().globname_fingerprint);
            const auto view = authority.view();
            if (postings.encoding() != hp::Encoding::empty_implicit_zero &&
                view.canonical_names() != postings.counts().canonical_names)
                fail("NAMESIDX/haplotype postings canonical name count differs");
            if (!deep)
                return;
            std::uint64_t visited = 0;
            std::optional<pi::BorrowedGlobalNodeName> previous;
            for (std::uint64_t rank = 0; rank != view.canonical_names(); ++rank)
            {
                const auto aliases = view.aliases(static_cast<std::uint32_t>(rank));
                if (aliases.size == 0)
                    fail("NAMESIDX contains an empty name class");
                const auto representative = names.name(aliases.at(0));
                if (previous)
                {
                    std::array<char, 32> first{}, second{};
                    if (!(rendered_name(*previous, first) < rendered_name(representative, second)))
                        fail("NAMESIDX canonical names are not strictly sorted");
                }
                for (std::uint64_t i = 0; i != aliases.size; ++i)
                {
                    const auto raw = aliases.at(i);
                    if (raw >= names.count() || view.rank(raw) != rank ||
                        names.name(raw) != representative || (i != 0 && aliases.at(i - 1) >= raw))
                        fail("NAMESIDX alias/rank/name binding differs");
                    if (postings.profile_id(raw) != postings.profile_id(aliases.at(0)))
                        fail("haplotype postings profiles differ for identical names");
                    ++visited;
                }
                previous = representative;
            }
            if (visited != names.count())
                fail("NAMESIDX does not cover global nodes");
        }

        void validate_retained(const pi::MappedPartitionViews &mapped, bool derived)
        {
            const auto &outer = mapped.index();
            if (!derived && outer.find_unique_section(provenance_section_type))
                fail("input is already a derived projection");
            if (outer.global_counts().nodes == 0 || outer.global_counts().nodes > UINT32_MAX)
                fail("all-minimal projection requires a nonempty u32 canonical namespace");
            // A missing profile section is fine, but if present it must hold "raw"
            if (const auto *section = outer.find_unique_section(pi::graph_profile_section_type))
            {
                const auto raw = outer.section_payload(*section);
                if (raw.size != 3 || std::memcmp(raw.data, "raw", 3) != 0)
                    fail("all-minimal projection requires the RAW graph profile");
            }
            const auto postings = hp::bind_unique(outer);
            if (postings.counts().graph_nodes != outer.global_counts().nodes ||
                !postings.has_exact_payload_fingerprints() ||
                !postings.has_canonical_name_union() || !postings.topology_validated())
                fail("haplotype postings lacks the exact canonical RAW query receipts");
            if (postings.has_globhaps() &&
                postings.header().globhaps_version != hp::explicit_globhaps_v2_version &&
                postings.header().globhaps_version != hp::explicit_globhaps_v4_version)
                fail("only explicit GFA GLOBHAPS v2/v4 evidence is supported");
            const auto *haplotypes = outer.find_unique_section(pi::global_haplotypes_section_type);
            if ((!derived && postings.has_globhaps() != (haplotypes != nullptr)) ||
                (derived && haplotypes != nullptr))
                fail("GLOBHAPS/haplotype postings presence differs");
            // Only the original gets the full check, because copies made from it are identical
            if (!derived)
                postings.validate_deep();
            validate_names(outer, postings, !derived);

            std::uint64_t spqr_count = 0, topology_count = 0;
            for (const auto &section : outer.sections())
            {
                const auto type = section.descriptor.type;
                if (type == sv::spqr_view_section_type)
                    ++spqr_count;
                if (type == tv::topology_section_type)
                    ++topology_count;
                if (type == provenance_section_type || type == padding_section_type)
                {
                    if (!derived)
                        fail("input is already a derived projection");
                }
                else if (!supported_type(type))
                {
                    fail("unsupported input section: " + type_name(type));
                }
                if (derived && omitted_type(type))
                    fail("derived index retains an omitted section");
            }
            if (spqr_count != outer.shard_count() || topology_count != outer.shard_count())
                fail("one SPQRVIEW and TOPOLOGY section is required per shard");
            for (std::uint64_t shard = 0; shard != outer.shard_count(); ++shard)
            {
                if (outer.shard(shard).payload_size != 0)
                    fail(
                        "nonempty legacy shard payloads are unsupported by all-minimal projection");
                (void)mapped.bind_shard(shard);
            }
            // These global sections must appear once. Sections of each index part may repeat
            for (const auto &type :
                 {pi::global_node_names_section_type, pi::global_haplotypes_section_type,
                  pi::haplotype_postings_section_type, nw::canonical_names_section_type,
                  pi::graph_profile_section_type, pi::residual_graph_edges_section_type,
                  pi::block_cut_section_type, pi::block_cut_degrees_section_type,
                  pi::source_carrier_metadata_section_type})
                (void)outer.find_unique_section(type);
        }

        std::vector<Payload> payloads(const pi::MappedOuterV4Index &outer)
        {
            std::vector<Payload> result;
            for (std::uint64_t i = 0; i != outer.shard_count(); ++i)
            {
                const auto &d = outer.shard(i).descriptor;
                result.push_back({d.offset, d.size, i, 0, true, false, {}});
            }
            for (std::uint64_t i = 0; i != outer.section_count(); ++i)
            {
                const auto &d = outer.section(i).descriptor;
                result.push_back({d.offset, d.size, i, 0, false, omitted_type(d.type), {}});
            }
            std::stable_sort(
                result.begin(), result.end(), [](const auto &a, const auto &b)
                { return a.offset < b.offset || (a.offset == b.offset && a.bytes < b.bytes); });
            return result;
        }

        std::string hash_source(const std::string &path, std::uint64_t size,
                                std::vector<Payload> &ranges)
        {
            // Read the source once. The section hashes are computed from this same read
            std::ifstream input(path, std::ios::binary);
            if (!input)
                fail("cannot open source for hashing");
            std::array<char, 1u << 20> buffer{};
            bfcore::Sha256 whole;
            std::optional<bfcore::Sha256> current;
            std::size_t index = 0;
            for (std::uint64_t offset = 0; offset != size;)
            {
                const auto count = std::min<std::uint64_t>(buffer.size(), size - offset);
                input.read(buffer.data(), static_cast<std::streamsize>(count));
                if (!input)
                    fail("source was truncated during hashing");
                whole.update({buffer.data(), static_cast<std::size_t>(count)});
                const auto end = offset + count;
                while (index != ranges.size() && ranges[index].offset <= end)
                {
                    auto &range = ranges[index];
                    if (!current)
                        current.emplace();
                    const auto begin = std::max(offset, range.offset);
                    const auto stop = std::min(end, range.offset + range.bytes);
                    if (stop > begin)
                        current->update({buffer.data() + (begin - offset),
                                         static_cast<std::size_t>(stop - begin)});
                    if (range.offset + range.bytes > end)
                        break;
                    range.sha256 = current->finish_hex();
                    current.reset();
                    ++index;
                }
                offset = end;
            }
            if (index != ranges.size() || input.peek() != std::char_traits<char>::eof())
                fail("source size changed during hashing");
            return whole.finish_hex();
        }

        struct Patch
        {
            std::uint64_t offset, shard;
        };

        std::string provenance(const pi::MappedOuterV4Index &outer,
                               const std::vector<Payload> &ranges, const std::string &source,
                               const Report &report)
        {
            std::ostringstream out;
            out << "{\"schema\":\"bubblefinder-spqri-all-minimal-projection/1\","
                << "\"profile\":\"all-minimal\",\"derived_copy\":true,"
                << "\"supported_query\":\"all --minimality on\","
                << "\"original_archive_required_for_other_capabilities\":true,"
                << "\"source\":{\"path\":" << json_string(source)
                << ",\"bytes\":" << report.source_bytes
                << ",\"sha256\":" << json_string(report.source_sha256) << "},"
                << "\"omitted_payload_bytes\":" << report.omitted_payload_bytes
                << ",\"relocation\":\"only SPQRVIEW/TOPOLOGY shard_offset; "
                   "other retained payload bytes unchanged; PROJPAD preserves modulo-4096 alignment\","
                << "\"payloads\":[";
            bool comma = false;
            for (const auto &range : ranges)
            {
                if (comma)
                    out << ',';
                comma = true;
                const auto type = range.shard
                                      ? std::string("shard")
                                      : type_name(outer.section(range.ordinal).descriptor.type);
                out << "{\"type\":" << json_string(type) << ",\"ordinal\":" << range.ordinal
                    << ",\"source_offset\":" << range.offset << ",\"bytes\":" << range.bytes
                    << ",\"source_sha256\":" << json_string(range.sha256)
                    << ",\"omitted\":" << (range.omitted ? "true" : "false");
                if (!range.omitted)
                    out << ",\"output_offset\":" << range.output_offset;
                out << '}';
            }
            return out.str() + "]}";
        }

        void usage()
        {
            std::cout
                << "Usage: BubbleFinder spqri-project --input ORIGINAL.spqri "
                   "--output DERIVED.spqri --profile all-minimal [--source-sha256 HEX]\n"
                   "Create a separate exact derived copy for indexed ALL --minimality on.\n"
                   "Accepts outer-v4 RAW explicit GFA indexes with NAMESIDX and empty legacy shards.\n"
                   "Omits GLOBHAPS and DIRSPQR; retains haplotype postings and generic structural views.\n"
                   "The original archive remains required for other capabilities. Existing outputs\n"
                   "are never replaced. ALLMINPR embeds source/section SHA-256 provenance;\n"
                   "the same JSON is printed to stdout. Copy I/O uses 1 MiB buffers.\n";
        }

    }

    Report project_all_minimal(const std::string &input, const std::string &output,
                               const std::string &expected_source_sha256)
    {
        if (input.empty() || output.empty())
            fail("input and output are required");
        if (!expected_source_sha256.empty() && !valid_sha256(expected_source_sha256))
            fail("--source-sha256 must be 64 lowercase hexadecimal characters");
        require_new_output(output);
        const SourceStamp stamp(input);
        const pi::Reader reader(input);
        const pi::MappedPartitionViews mapped(input);
        const auto &outer = mapped.index();
        validate_retained(mapped, false);
        auto ranges = payloads(outer);
        Report report;
        report.source_bytes = outer.file_size();
        report.source_sha256 = hash_source(input, report.source_bytes, ranges);
        if (!expected_source_sha256.empty() && report.source_sha256 != expected_source_sha256)
            fail("source SHA-256 differs from --source-sha256");
        const auto postings = hp::bind_unique(outer);
        for (const auto &range : ranges)
        {
            if (range.shard)
                continue;
            const auto type = outer.section(range.ordinal).descriptor.type;
            if (type == pi::global_node_names_section_type &&
                range.sha256 != digest_hex(postings.header().globname_fingerprint))
                fail("GLOBNAME fingerprint differs from haplotype postings");
            if (type == pi::global_haplotypes_section_type &&
                range.sha256 != digest_hex(postings.header().globhaps_fingerprint))
                fail("GLOBHAPS fingerprint differs from haplotype postings");
        }
        stamp.require_unchanged(input);

        StagedOutput stage(output);
        pi::Writer writer(stage.path(), outer.global_counts());
        std::uint64_t cursor = outer_header_bytes;
        std::vector<Patch> patches;
        for (auto &range : ranges)
        {
            if (range.omitted)
            {
                report.omitted_payload_bytes += range.bytes;
                continue;
            }
            const auto padding =
                (range.offset % copy_alignment + copy_alignment - cursor % copy_alignment) %
                copy_alignment;
            if (padding != 0)
            {
                writer.add_section(padding_section_type,
                                   std::vector<std::uint8_t>(static_cast<std::size_t>(padding), 0));
                cursor += padding;
            }
            range.output_offset = cursor;
            if (range.shard)
            {
                if (range.ordinal != writer.shards().size())
                    fail("source shard order is unsupported");
                writer.copy_empty_shard(reader, range.ordinal);
                if (writer.shards().back().offset != cursor)
                    fail("copied shard position differs");
            }
            else
            {
                const auto &section = outer.section(range.ordinal);
                writer.add_section(section.descriptor.type, [&](std::ostream &out)
                                   { reader.copy_section(range.ordinal, out); });
                if (section.descriptor.type == sv::spqr_view_section_type ||
                    section.descriptor.type == tv::topology_section_type)
                {
                    const auto bytes = outer.section_payload(section);
                    // Both header types store shard_index and shard_offset at the same offset
                    const auto header_offset =
                        pi::MappedOuterV4Index::read_u32(bytes, 12, "view preamble");
                    const auto shard =
                        pi::MappedOuterV4Index::read_u64(bytes, header_offset + 24, "view shard");
                    patches.push_back(
                        {cursor + header_offset + offsetof(sv::SpqrViewHeaderDisk, shard_offset),
                         shard});
                }
            }
            cursor += range.bytes;
        }
        for (const auto &patch : patches)
        {
            if (patch.shard >= writer.shards().size())
                fail("view shard index is out of range");
            const auto offset = writer.shards()[static_cast<std::size_t>(patch.shard)].offset;
            writer.patch(patch.offset, &offset, sizeof(offset));
        }
        report.provenance_json = provenance(
            outer, ranges, std::filesystem::absolute(input).lexically_normal().string(), report);
        writer.add_section(provenance_section_type,
                           [&](std::ostream &out) { out << report.provenance_json; });
        writer.finish();
        // reopen and check the new file before it gets its final name
        const pi::Reader verified_reader(stage.path());
        const pi::MappedPartitionViews verified(stage.path());
        validate_retained(verified, true);
        report.output_bytes = verified.index().file_size();
        stamp.require_unchanged(input);
        stage.publish(output);
        return report;
    }

    int maybe_run_cli(int argc, char **argv)
    {
        if (argc < 2 || !argv[1] || std::strcmp(argv[1], "spqri-project") != 0)
            return -1;
        try
        {
            std::string input, output, profile, expected;
            std::set<std::string> seen;
            for (int i = 2; i < argc; ++i)
            {
                const std::string option(argv[i]);
                if (option == "--help" || option == "-h")
                {
                    usage();
                    return 0;
                }
                if (option != "--input" && option != "--output" && option != "--profile" &&
                    option != "--source-sha256")
                    fail("unknown option: " + option);
                if (!seen.insert(option).second)
                    fail("duplicate option: " + option);
                if (++i == argc)
                    fail("missing value for " + option);
                const std::string value(argv[i]);
                if (option == "--input")
                    input = value;
                if (option == "--output")
                    output = value;
                if (option == "--profile")
                    profile = value;
                if (option == "--source-sha256")
                    expected = value;
            }
            if (profile != "all-minimal")
                fail("--profile all-minimal is required");
            const auto result = project_all_minimal(input, output, expected);
            std::cout << result.provenance_json << '\n';
            std::cerr << "[spqri-project] profile=all-minimal source_bytes=" << result.source_bytes
                      << " output_bytes=" << result.output_bytes
                      << " omitted_payload_bytes=" << result.omitted_payload_bytes << '\n';
            return 0;
        }
        catch (const std::exception &error)
        {
            std::cerr << "spqri-project: " << error.what() << '\n';
            return 2;
        }
    }

}
