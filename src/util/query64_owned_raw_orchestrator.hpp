#include "util/spqr64_index_reader.hpp"
// Runs the snarl and ultrabubble passes for a whole query and adds up their counts
#pragma once
#include "util/all_topology.hpp"
#include "spqr64_bubbles.hpp"
#include "query64_outer_projection.hpp"
#include <future>
#include <limits>
#include <optional>

namespace haplobubble::spqr_topology::query64
{
    namespace storage64 = spqr_partition_index::query64;
    namespace factor64 = ::haplobubble::query64;
    namespace topology64 = spqr_partition_index::topology_view;

    struct QueryOwnedRawWorkspace
    {
        SnarlWorkspace snarl;
        UltrabubbleBlockWorkspace ultrabubble;
        spqr_rust::TwinPoleValidationScratch twins;
        factor64::TwoSepInternalFactorScratch factors;
        void share_shard_cache_from(QueryOwnedRawWorkspace &owner,
                                    const topology64::QueryMappedTopologyView64 &topology)
        {
            ultrabubble.share_shard_cache_from(owner.ultrabubble, topology);
        }
    };
    inline void query64_counter_add(std::uint64_t &total, std::uint64_t value)
    {
        if (value > UINT64_MAX - total)
            throw std::overflow_error("64-bit query raw certificate overflow");
        total += value;
    }
    inline bool query64_same_coverage(const SpqrTopologyCertificate &a,
                                      const SpqrTopologyCertificate &b)
    {
        return a.certificate_version == b.certificate_version && a.reserved == b.reserved &&
               a.trees == b.trees && a.tree_nodes == b.tree_nodes && a.tree_arcs == b.tree_arcs &&
               a.postorder_visits == b.postorder_visits && a.preorder_visits == b.preorder_visits &&
               a.reroot_edges == b.reroot_edges;
    }
    inline OwnedRawComponentCertificate emit_owned_query64_cut_snarl_component(
        const topology64::QueryMappedTopologyView64 &topology,
        const topology64::TopologyComponentRecord &component, std::uint64_t global_component,
        QueryOwnedRawWorkspace &workspace, RawTopologySink &output)
    {
        OwnedRawComponentCertificate result;
        result.global_component = global_component;
        result.cut =
            emit_cut_snarl_factors(topology, component, global_component, workspace.snarl, output);
        if (result.cut.certificate_version != spqr_topology_certificate_version ||
            result.cut.reserved || result.cut.trees || result.cut.tree_nodes ||
            result.cut.tree_arcs || result.cut.postorder_visits || result.cut.preorder_visits ||
            result.cut.reroot_edges)
            throw std::logic_error("64-bit query CUT certificate");
        return result;
    }

    // Free a giant block's scratch after its walk. Keep small buffers for reuse
    inline void release_giant_c0_scratch(QueryOwnedRawWorkspace &workspace)
    {
        constexpr std::size_t keep = std::size_t{1} << 20u;
        if (workspace.twins.parentState.capacity() >= keep ||
            workspace.twins.parentPath.capacity() >= keep ||
            workspace.twins.seen.capacity() >= keep)
            workspace.twins = spqr_rust::TwinPoleValidationScratch{};
        auto &f = workspace.factors;
        if (f.projected_.capacity() >= keep || f.projected_scratch_.capacity() >= keep ||
            f.local_to_sorted_.capacity() >= keep || f.endpoints_.capacity() >= keep ||
            f.exclusions_.capacity() >= keep || f.exclusion_scratch_.capacity() >= keep ||
            f.side_incident_.capacity() >= keep || f.ports_.capacity() >= keep)
            f = factor64::TwoSepInternalFactorScratch{};
    }

    // Helpers that read the SPQR tree when computing signed separation pair sides
    inline std::uint8_t query64_side_node_type(const void *tree, std::uint32_t node)
    {
        return static_cast<const storage64::KernelTreeReader *>(tree)->node_type(node);
    }
    inline std::uint32_t query64_side_parent(const void *tree, std::uint32_t node)
    {
        return static_cast<const storage64::KernelTreeReader *>(tree)->raw_parent(node);
    }

    // The tree and topology must stay alive and unchanged until all tasks finish.
    // With c0_after_kernels, factor_output must not be shared with a snarl or ultrabubble output
    inline OwnedRawBlockCertificate run_owned_query64_raw_block(
        const storage64::Tree *owner, const topology64::QueryMappedTopologyView64 &topology,
        const topology64::TopologyBlockRecord &block, std::uint64_t raw_nodes,
        std::uint64_t global_block, QueryOwnedRawWorkspace &workspace,
        CanonicalTwoSepSink &factor_output, RawTopologySink &snarl_output,
        RawTopologySink &ub_topology_output, SignedRawUltrabubbleSink *ub_output,
        const IntraRawOutputs *intra = nullptr, bool concurrent_policies = false,
        const spqr_partition_index::spqr_view::BorrowedSpqrTree *borrowed = nullptr,
        const storage64::KernelTreeReader *compact = nullptr, bool c0_after_kernels = false)
    {
        if (!topology.valid() || !raw_nodes || block.node_end < block.node_begin ||
            block.input_edge_end < block.input_edge_begin)
            throw std::invalid_argument("64-bit query owned block binding");
        const bool nontrivial = block.node_end - block.node_begin >= 3 &&
                                block.input_edge_end - block.input_edge_begin >= 2;
        OwnedRawBlockCertificate result;
        result.global_block = global_block;
        result.two_sep.block = global_block;
        if (unsigned(owner != nullptr) + unsigned(borrowed != nullptr) +
                unsigned(compact != nullptr) >
            1u)
            throw std::invalid_argument("64-bit query ambiguous tree backing");
        if (!owner && !borrowed && !compact)
        {
            if (nontrivial)
                throw std::invalid_argument("64-bit query nontrivial block lacks tree");
            // Two node blocks with several edges give the same two pole snarls
            // as the other code does
            if (block.node_end - block.node_begin == 2 &&
                block.input_edge_end - block.input_edge_begin >= 2)
                workspace.snarl.emit_native_two_pole_block(topology, block, snarl_output);
            result.non_tree = run_non_tree_ultrabubble_kernel(
                topology, block, workspace.ultrabubble, ub_topology_output, ub_output);
            if (ub_output)
                result.accepted_ultrabubble_events = result.non_tree.pair_factors;
            return result;
        }
        const auto reader = compact ? compact->private_reader()
                            : owner ? storage64::KernelTreeReader::bind_owned(*owner)
                                    : storage64::KernelTreeReader::bind_borrowed(*borrowed);
        if (!nontrivial || reader.block() != block.block ||
            reader.input_edge_count() != block.input_edge_end - block.input_edge_begin)
            throw std::invalid_argument("64-bit query owned tree/topology binding");
        result.tree_backed = 1;
        std::optional<SpqrTraversalPlan> plan;
        plan.emplace(storage64::build_kernel_traversal_plan(reader));
        const auto plan_nodes = plan->tree_node_count(), plan_arcs = plan->tree_arc_count();
        std::optional<SpqrSubtreeSchedule> schedule;
        if (intra)
        {
            if (intra->snarls.empty() || intra->snarls.size() > UINT32_MAX ||
                intra->ultrabubbles.size() != intra->snarls.size() ||
                intra->signed_ultrabubbles.size() != intra->snarls.size())
                throw std::invalid_argument("64-bit query owned lane counts");
            schedule.emplace(storage64::make_kernel_subtree_schedule(
                reader, *plan, static_cast<std::uint32_t>(intra->snarls.size())));
        }
        const auto snarl_task = [&]
        {
            if (intra)
                return run_parallel_spqr_snarl_kernel(reader, topology, block, *plan, *schedule,
                                                      workspace.snarl, intra->snarls);
            return run_spqr_snarl_kernel(reader, topology, block, *plan, workspace.snarl,
                                         snarl_output);
        };
        const auto ub_task = [&]
        {
            if (intra)
                return run_parallel_spqr_ultrabubble_kernel(
                    reader, topology, block, *plan, *schedule, workspace.ultrabubble,
                    intra->ultrabubbles, intra->signed_ultrabubbles);
            return run_spqr_ultrabubble_kernel(reader, topology, block, *plan,
                                               workspace.ultrabubble, ub_topology_output,
                                               ub_output);
        };
        const bool concurrent = concurrent_policies && !(intra && intra->snarls.size() == 1);
        // The first pass needs the snarl side table, so blocks that print sides run snarls first
        const bool sided =
            !signed_endpoints::query64_minimum_sides() &&
            (factor_output.wants_signed_endpoints() ||
             (intra && intra->two_sep_factors && intra->two_sep_factors->wants_signed_endpoints()));
        // With minimality on and signed endpoints, the side table is read after this block, so keep it
        const bool keep_sides = signed_endpoints::query64_minimum_sides();
        const bool side_table = sided || keep_sides;
        workspace.snarl.request_side_table(side_table);
        const bool kernels_first =
            (c0_after_kernels || sided) && !concurrent &&
            (sided || std::getenv("BF_DISABLE_QUERY64_C0_AFTER_KERNELS") == nullptr);
        // Declared after the shared state, so on an exception the tasks finish before that state goes away
        std::future<SpqrTopologyCertificate> snarl_future, ub_future;
        SpqrTopologyCertificate snarl{}, ub{};
        bool snarl_joined = false;
        if (concurrent)
        {
            snarl_future = std::async(std::launch::async, snarl_task);
            ub_future = std::async(std::launch::async, ub_task);
            if (sided)
            {
                snarl = snarl_future.get();
                snarl_joined = true;
            }
        }
        else if (kernels_first)
        {
            snarl = snarl_task();
            ub = ub_task();
            // Only the solvers use the traversal plan and schedule. Free them before the next walk allocates
            schedule.reset();
            plan.reset();
        }
        ::haplobubble::query64::QueryOuterProjectionStorage projection_storage;
        auto projection = ::haplobubble::query64::make_query64_outer_raw_projection(
            topology, block, raw_nodes, projection_storage);
        auto &factors = intra && intra->two_sep_factors ? *intra->two_sep_factors : factor_output;
        ::haplobubble::TwoSepSideState sides;
        if (sided)
        {
            sides.table = workspace.snarl.side_table(block.block, plan_nodes);
            if (!sides.table.valid())
                throw std::logic_error(
                    "64-bit query signed 2sep sides: snarl side table incomplete");
            sides.tree = &reader;
            sides.node_type = &query64_side_node_type;
            sides.parent = &query64_side_parent;
            projection.sides = &sides;
            signed_endpoints::counters().side_table_blocks.fetch_add(1u, std::memory_order_relaxed);
        }
        // 32 bit values are read as 64 bit without a copy.
        // The tree must stay alive until visit() returns
        ::haplobubble::GenericSpqrTreeView narrow_factors{};
        if (borrowed)
            narrow_factors = ::haplobubble::borrow_generic_spqr_tree(*borrowed);
        const auto factor_view = compact ? factor64::borrow_compact_generic_spqr_tree(reader)
                                 : owner
                                     ? factor64::borrow_owned_generic_spqr_tree(*owner)
                                     : factor64::borrow_narrow_generic_spqr_tree(narrow_factors);
        result.two_sep = factor64::CanonicalTwoSepFactorView::bind(factor_view, global_block)
                             .visit(projection, factors, workspace.twins, workspace.factors);
        release_giant_c0_scratch(workspace);
        if (sided && !keep_sides)
            workspace.snarl.release_side_table();
        if (concurrent)
        {
            if (!snarl_joined)
                snarl = snarl_future.get();
            ub = ub_future.get();
        }
        else if (!kernels_first)
        {
            snarl = snarl_task();
            ub = ub_task();
        }
        if (!query64_same_coverage(snarl, ub) || snarl.trees != 1 ||
            snarl.tree_nodes != plan_nodes || snarl.tree_arcs != plan_arcs ||
            snarl.postorder_visits != plan_nodes || snarl.preorder_visits != plan_nodes ||
            snarl.reroot_edges != plan_arcs || result.two_sep.tree_nodes != plan_nodes ||
            result.two_sep.expected_tree_edges != plan_arcs ||
            result.two_sep.emitted_occurrences != plan_arcs || ub.clique_factors ||
            ub.clique_endpoints || ub.clique_exceptions)
            throw std::logic_error("64-bit query owned traversal/factor coverage");
        result.traversal = snarl;
        query64_counter_add(result.traversal.pair_factors, ub.pair_factors);
        query64_counter_add(result.traversal.clique_factors, ub.clique_factors);
        query64_counter_add(result.traversal.clique_endpoints, ub.clique_endpoints);
        query64_counter_add(result.traversal.clique_exceptions, ub.clique_exceptions);
        if (ub_output)
            result.accepted_ultrabubble_events = ub.pair_factors;
        return result;
    }
}
