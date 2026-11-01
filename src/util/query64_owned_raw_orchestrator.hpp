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

    // the tree and topology must stay alive until all tasks finish
    inline OwnedRawBlockCertificate run_owned_query64_raw_block(
        const storage64::Tree *owner, const topology64::QueryMappedTopologyView64 &topology,
        const topology64::TopologyBlockRecord &block, std::uint64_t raw_nodes,
        std::uint64_t global_block, QueryOwnedRawWorkspace &workspace,
        CanonicalTwoSepSink &factor_output, RawTopologySink &snarl_output,
        RawTopologySink &ub_topology_output, SignedRawUltrabubbleSink *ub_output,
        const IntraRawOutputs *intra = nullptr, bool concurrent_policies = false,
        const spqr_partition_index::spqr_view::BorrowedSpqrTree *borrowed = nullptr,
        const storage64::KernelTreeReader *compact = nullptr)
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
        const auto plan = storage64::build_kernel_traversal_plan(reader);
        std::optional<SpqrSubtreeSchedule> schedule;
        if (intra)
        {
            if (intra->snarls.empty() || intra->snarls.size() > UINT32_MAX ||
                intra->ultrabubbles.size() != intra->snarls.size() ||
                intra->signed_ultrabubbles.size() != intra->snarls.size())
                throw std::invalid_argument("64-bit query owned lane counts");
            schedule.emplace(storage64::make_kernel_subtree_schedule(
                reader, plan, static_cast<std::uint32_t>(intra->snarls.size())));
        }
        const auto snarl_task = [&]
        {
            if (intra)
                return run_parallel_spqr_snarl_kernel(reader, topology, block, plan, *schedule,
                                                      workspace.snarl, intra->snarls);
            return run_spqr_snarl_kernel(reader, topology, block, plan, workspace.snarl,
                                         snarl_output);
        };
        const auto ub_task = [&]
        {
            if (intra)
                return run_parallel_spqr_ultrabubble_kernel(
                    reader, topology, block, plan, *schedule, workspace.ultrabubble,
                    intra->ultrabubbles, intra->signed_ultrabubbles);
            return run_spqr_ultrabubble_kernel(reader, topology, block, plan, workspace.ultrabubble,
                                               ub_topology_output, ub_output);
        };
        const bool concurrent = concurrent_policies && !(intra && intra->snarls.size() == 1);
        // Declared after the shared state, so on an exception the tasks finish before that state goes away
        std::future<SpqrTopologyCertificate> snarl_future, ub_future;
        if (concurrent)
        {
            snarl_future = std::async(std::launch::async, snarl_task);
            ub_future = std::async(std::launch::async, ub_task);
        }
        ::haplobubble::query64::QueryOuterProjectionStorage projection_storage;
        const auto projection = ::haplobubble::query64::make_query64_outer_raw_projection(
            topology, block, raw_nodes, projection_storage);
        auto &factors = intra && intra->two_sep_factors ? *intra->two_sep_factors : factor_output;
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
        const auto snarl = concurrent ? snarl_future.get() : snarl_task();
        const auto ub = concurrent ? ub_future.get() : ub_task();
        if (!query64_same_coverage(snarl, ub) || snarl.trees != 1 ||
            snarl.tree_nodes != plan.tree_node_count() ||
            snarl.tree_arcs != plan.tree_arc_count() ||
            snarl.postorder_visits != plan.tree_node_count() ||
            snarl.preorder_visits != plan.tree_node_count() ||
            snarl.reroot_edges != plan.tree_arc_count() ||
            result.two_sep.tree_nodes != plan.tree_node_count() ||
            result.two_sep.expected_tree_edges != plan.tree_arc_count() ||
            result.two_sep.emitted_occurrences != plan.tree_arc_count() || ub.clique_factors ||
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
