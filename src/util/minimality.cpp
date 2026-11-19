// Collects minimal bubble pairs from each block for the query.
// Keeps each pair and its possible end signs until all blocks finish.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "util/minimality.hpp"
#include "util/all_topology.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/query_memory_profile.hpp"
#include "util/spqr_partition_index.hpp"

namespace bf_private_minimality
{
    namespace
    {
        std::atomic<bool> enabled{false};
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
    }
    bool query_enabled() noexcept
    {
        return enabled.load(std::memory_order_relaxed);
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
        // Keep the end signs for each pair in the query
        haplobubble::signed_endpoints::g_query64_minimum_side_scopes.fetch_add(
            1u, std::memory_order_acq_rel);
        haplobubble::signed_endpoints::g_narrow_minimum_side_scopes.fetch_add(
            1u, std::memory_order_acq_rel);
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
        haplobubble::signed_endpoints::g_query64_minimum_side_scopes.fetch_sub(
            1u, std::memory_order_acq_rel);
        haplobubble::signed_endpoints::g_narrow_minimum_side_scopes.fetch_sub(
            1u, std::memory_order_acq_rel);
        active = false;
        owner_thread = {};
        sealed = false;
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
