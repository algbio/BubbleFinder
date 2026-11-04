// Minimality check behind --minimality on, which keeps a pair of bubble ends only when the region between them is
// not just a chain of smaller bubbles. spqri-project also writes a smaller copy of an index with only the data this
// check reads, so these queries read less.

#include <atomic>
#include <mutex>
#include <set>

#include "util/minimality.hpp"
#include "util/spqr_partition_views.hpp"

// Finds the minimal pairs (see --minimality) block by block.
namespace bf_private_minimality
{
    namespace
    {
        std::atomic<bool> enabled{false};
        std::mutex mutex;
        std::set<std::uint64_t> completed;
        std::vector<Pair> raw_pairs;
        bool sealed = false;
    }
    bool query_enabled() noexcept
    {
        return enabled.load(std::memory_order_relaxed);
    }
    void configure_query(bool value)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!completed.empty() || sealed)
            throw std::logic_error("minimum query already started");
        enabled.store(value, std::memory_order_relaxed);
    }
    void
    consume_completed_block(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                            const spqr_partition_index::topology_view::MappedTopologyView &topology,
                            const spqr_partition_index::topology_view::TopologyBlockRecord &block,
                            std::uint64_t raw_nodes, std::uint64_t global_block,
                            const haplobubble::TwoSepBlockCertificate &certificate)
    {
        if (!query_enabled())
            return;
        haplobubble::OuterProjectionStorage storage;
        const auto projection =
            haplobubble::make_outer_raw_projection(topology, block, raw_nodes, storage);
        std::vector<Pair> physical;
        physical.reserve(block.input_edge_end - block.input_edge_begin);
        for (auto i = block.input_edge_begin; i < block.input_edge_end; ++i)
        {
            const auto edge = topology.block_input_endpoints().at(i);
            const auto a = projection.to_raw_global(projection.state, edge.source);
            const auto b = projection.to_raw_global(projection.state, edge.target);
            physical.emplace_back(std::min(a, b), std::max(a, b));
        }
        const auto binding = "private-full-query-block-" + std::to_string(global_block);
        std::vector<Pair> retained;
        if (tree.compact_backed())
        {
            auto minimum = bind_compact_native_minimum(
                tree.compact_owner()->private_minimum_plan_lease(), projection, physical,
                global_block, binding, false, nullptr, &certificate, true);
            retained = minimum.retained_pairs();
        }
        else
        {
            auto minimum = bind_normalized_raw_sp_after_native_pass(
                haplobubble::borrow_generic_spqr_tree(tree), projection, physical, global_block,
                binding, certificate, {}, RigidAdmissionPolicy::NativeFamilyRelative, true);
            retained = minimum.retained_pairs();
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (sealed || !completed.insert(global_block).second)
            throw std::logic_error("duplicate/late physical minimum block");
        raw_pairs.insert(raw_pairs.end(), retained.begin(), retained.end());
    }
    std::vector<Pair> take_raw_pairs_after_join()
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!query_enabled() || sealed)
            throw std::logic_error("minimum query unbound/replayed");
        sealed = true;
        std::sort(raw_pairs.begin(), raw_pairs.end());
        raw_pairs.erase(std::unique(raw_pairs.begin(), raw_pairs.end()), raw_pairs.end());
        return std::move(raw_pairs);
    }
}
