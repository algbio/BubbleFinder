// Finds snarls, superbubbles and ultrabubbles with the SPQR tree of each block, and the cycle checks this needs.
// The same search for very big blocks with 64 bit ids is in spqr64_bubbles.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "util/spqr_partition_views.hpp"
#include "util/spqr_topology_types.hpp"

// linear time cycle checks for bidirected SPQR skeletons
namespace haplobubble::spqr_topology
{

    inline constexpr std::uint32_t bidirected_invalid_node =
        std::numeric_limits<std::uint32_t>::max();

    // signs, 0 is '+' and 1 is '-' (vertex side, as in the paper)
    struct BidirectedEdge
    {
        std::uint32_t first = bidirected_invalid_node;
        std::uint32_t second = bidirected_invalid_node;
        std::uint8_t first_sign = 0;
        std::uint8_t second_sign = 0;
        // The caller's own edge id. Ids do not need to be consecutive
        std::uint32_t edge_id = 0;
    };

    struct BidirectedGraphView
    {
        std::uint32_t node_count = 0;
        const BidirectedEdge *edges = nullptr;
        std::uint64_t edge_count = 0;
    };

    // switchable is false if no vertex flips can direct every edge,
    // else edge i is sources[i] -> targets[i]. Columns live in the workspace
    struct BidirectedOrientationResult
    {
        bool switchable = true;
        std::uint32_t connected_component_count = 0;
        const std::uint8_t *incident_sign_masks = nullptr;
        const std::uint32_t *directed_sources = nullptr;
        const std::uint32_t *directed_targets = nullptr;
    };

    struct BidirectedTwoTipResult
    {
        bool connected = false;
        bool acyclic = false;
        bool exceptional_cycloid = false;
        std::uint32_t tip_count = 0;
        std::uint32_t first_tip = bidirected_invalid_node;
        std::uint32_t second_tip = bidirected_invalid_node;
        std::uint8_t first_tip_sign = 0;
        std::uint8_t second_tip_sign = 0;
        bool has_expected_tips = false;
        // Bit 1 << (2 * first_sign + second_sign) is set for each reachable sign pair.
        // Stays 0 unless the graph is connected, acyclic and has the two given tips
        std::uint8_t reachability_mask = 0;
    };

    class BidirectedGraphWorkspace
    {
      public:
        BidirectedGraphWorkspace() = default;
        BidirectedGraphWorkspace(const BidirectedGraphWorkspace &) = delete;
        BidirectedGraphWorkspace &operator=(const BidirectedGraphWorkspace &) = delete;
        BidirectedGraphWorkspace(BidirectedGraphWorkspace &&) noexcept = default;
        BidirectedGraphWorkspace &operator=(BidirectedGraphWorkspace &&) noexcept = default;

        void clear() noexcept;
        std::uint64_t scratch_bytes() const noexcept;

      private:
        friend BidirectedOrientationResult orient_bidirected_graph(const BidirectedGraphView &,
                                                                   BidirectedGraphWorkspace &);
        friend BidirectedTwoTipResult
        analyze_bidirected_two_tip_acyclic(const BidirectedGraphView &, std::uint32_t,
                                           std::uint32_t, BidirectedGraphWorkspace &);

        std::vector<std::uint64_t> offsets_;
        std::vector<std::uint64_t> cursor_;
        std::vector<std::uint64_t> incidence_edges_;
        std::vector<std::int8_t> switches_;
        std::vector<std::uint8_t> incident_sign_masks_;
        std::vector<std::uint32_t> stack_;
        std::vector<std::uint32_t> directed_sources_;
        std::vector<std::uint32_t> directed_targets_;
        std::vector<std::uint64_t> indegree_;
        std::vector<std::uint32_t> queue_;
    };

    BidirectedOrientationResult orient_bidirected_graph(const BidirectedGraphView &graph,
                                                        BidirectedGraphWorkspace &workspace);

    // If both expected tips are invalid, tips come back in node order.
    // Else both must be valid and different, and the caller's order is kept
    BidirectedTwoTipResult analyze_bidirected_two_tip_acyclic(const BidirectedGraphView &graph,
                                                              std::uint32_t expected_first,
                                                              std::uint32_t expected_second,
                                                              BidirectedGraphWorkspace &workspace);

    inline BidirectedTwoTipResult
    analyze_bidirected_two_tip_acyclic(const BidirectedGraphView &graph,
                                       BidirectedGraphWorkspace &workspace)
    {
        return analyze_bidirected_two_tip_acyclic(graph, bidirected_invalid_node,
                                                  bidirected_invalid_node, workspace);
    }

    // Finds in linear time each arc whose removal alone makes the graph acyclic

    // Edge ids must be a permutation of [0, edge_count), so result order is fixed
    // The storage must outlive the call
    struct DirectedCsrView
    {
        std::uint32_t node_count = 0;
        std::uint64_t edge_count = 0;
        const std::uint64_t *offsets = nullptr;
        const std::uint32_t *targets = nullptr;
        const std::uint32_t *edge_ids = nullptr;
    };

    // Points into the workspace and is valid until the workspace is reused or freed
    struct DirectedFeedbackArcResult
    {
        bool acyclic = true;
        const std::uint32_t *feedback_edge_ids = nullptr;
        std::uint64_t feedback_edge_count = 0;
    };

    // Reusable storage per worker, and nothing is allocated per arc
    class DirectedFeedbackArcWorkspace
    {
      public:
        DirectedFeedbackArcWorkspace() = default;
        DirectedFeedbackArcWorkspace(const DirectedFeedbackArcWorkspace &) = delete;
        DirectedFeedbackArcWorkspace &operator=(const DirectedFeedbackArcWorkspace &) = delete;
        DirectedFeedbackArcWorkspace(DirectedFeedbackArcWorkspace &&) noexcept = default;
        DirectedFeedbackArcWorkspace &operator=(DirectedFeedbackArcWorkspace &&) noexcept = default;

        void clear() noexcept;
        std::size_t scratch_bytes() const noexcept;

      private:
        friend DirectedFeedbackArcResult
        compute_directed_feedback_arcs(const DirectedCsrView &, DirectedFeedbackArcWorkspace &);
        friend struct DirectedFeedbackArcAccess;

        std::vector<std::uint8_t> edge_id_seen_;
        std::vector<std::uint8_t> visited_;
        std::vector<std::uint32_t> finish_order_;
        std::vector<std::uint32_t> component_;
        std::vector<std::uint32_t> component_sizes_;
        std::vector<std::uint8_t> component_cyclic_;
        std::vector<std::uint64_t> reverse_offsets_;
        std::vector<std::uint64_t> reverse_cursor_;
        std::vector<std::uint32_t> reverse_sources_;
        std::vector<std::uint32_t> stack_nodes_;
        std::vector<std::uint64_t> stack_cursors_;

        std::vector<std::uint32_t> node_to_scc_;
        std::vector<std::uint32_t> scc_to_node_;
        std::vector<std::uint64_t> scc_offsets_;
        std::vector<std::uint64_t> scc_cursor_;
        std::vector<std::uint32_t> scc_targets_;
        std::vector<std::uint32_t> scc_edge_ids_;

        std::vector<std::uint8_t> colour_;
        std::vector<std::uint8_t> edge_type_;
        std::vector<std::uint32_t> discovery_;
        std::vector<std::uint32_t> dfs_number_;
        std::vector<std::uint32_t> discovery_time_;
        std::vector<std::uint32_t> finish_time_;
        std::vector<std::uint32_t> parent_;
        std::vector<std::uint32_t> dfs_inverse_;
        std::vector<std::uint32_t> dfs_postorder_;
        std::vector<std::uint64_t> back_tail_subtree_count_;
        std::vector<std::uint32_t> maximum_;
        std::vector<std::uint8_t> loop_;

        std::vector<std::uint32_t> indegree_;
        std::vector<std::uint32_t> queue_;
        std::vector<std::uint8_t> feedback_mark_;
        std::vector<std::uint32_t> feedback_edge_ids_;
    };

    // Checks the input, then runs in O(V + E). Acyclic input gives an empty list
    DirectedFeedbackArcResult
    compute_directed_feedback_arcs(const DirectedCsrView &graph,
                                   DirectedFeedbackArcWorkspace &workspace);

    // Finds feedback edges in bidirected graphs with no tips

    struct BidirectedFeedbackEdgeResult
    {
        bool acyclic = true;
        bool exceptional_cycloid = false;
        // Opaque edge_id values, in input edge order
        const std::uint32_t *feedback_edge_ids = nullptr;
        std::uint64_t feedback_edge_count = 0;
    };

    class BidirectedFeedbackEdgeWorkspace
    {
      public:
        BidirectedFeedbackEdgeWorkspace() = default;
        BidirectedFeedbackEdgeWorkspace(const BidirectedFeedbackEdgeWorkspace &) = delete;
        BidirectedFeedbackEdgeWorkspace &
        operator=(const BidirectedFeedbackEdgeWorkspace &) = delete;
        BidirectedFeedbackEdgeWorkspace(BidirectedFeedbackEdgeWorkspace &&) noexcept = default;
        BidirectedFeedbackEdgeWorkspace &
        operator=(BidirectedFeedbackEdgeWorkspace &&) noexcept = default;

        void clear() noexcept;
        std::uint64_t scratch_bytes() const noexcept;

      private:
        friend BidirectedFeedbackEdgeResult
        compute_tipless_bidirected_feedback_edges(const BidirectedGraphView &,
                                                  BidirectedFeedbackEdgeWorkspace &);

        BidirectedGraphWorkspace orientation_;
        DirectedFeedbackArcWorkspace directed_;
        std::vector<std::uint64_t> offsets_;
        std::vector<std::uint64_t> cursor_;
        std::vector<std::uint32_t> targets_;
        std::vector<std::uint32_t> dense_edge_ids_;
        std::vector<std::uint32_t> feedback_edge_ids_;
    };

    // Section 6.3 of arXiv 2604.08071. The input must have no tips
    // Returns no edges in the special cycloid case (Lemma 13)
    BidirectedFeedbackEdgeResult
    compute_tipless_bidirected_feedback_edges(const BidirectedGraphView &graph,
                                              BidirectedFeedbackEdgeWorkspace &workspace);

    // Finds snarls by reading the topology and SPQR tree columns in place, without copies

    // scratch for one worker, kept between blocks. Never share between threads
    class SnarlWorkspace
    {
      public:
        SnarlWorkspace();
        ~SnarlWorkspace();

        SnarlWorkspace(const SnarlWorkspace &) = delete;
        SnarlWorkspace &operator=(const SnarlWorkspace &) = delete;
        SnarlWorkspace(SnarlWorkspace &&) noexcept;
        SnarlWorkspace &operator=(SnarlWorkspace &&) noexcept;

        std::uint64_t scratch_bytes() const noexcept;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;

        friend class SnarlRerootPolicy;
        friend SpqrTopologyCertificate
        emit_cut_snarl_factors(const spqr_partition_index::topology_view::MappedTopologyView &,
                               const spqr_partition_index::topology_view::TopologyComponentRecord &,
                               std::uint64_t, SnarlWorkspace &, RawTopologySink &);
    };

    // Snarl steps called by the shared reroot pass. Scratch lives in the caller's workspace
    class SnarlRerootPolicy
    {
      public:
        explicit SnarlRerootPolicy(SnarlWorkspace &workspace) noexcept;
        ~SnarlRerootPolicy();

        SnarlRerootPolicy(const SnarlRerootPolicy &) = delete;
        SnarlRerootPolicy &operator=(const SnarlRerootPolicy &) = delete;

        void prepare_block(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                           const spqr_partition_index::topology_view::MappedTopologyView &topology,
                           const spqr_partition_index::topology_view::TopologyBlockRecord &block,
                           const SpqrTraversalPlan &plan);

        void postorder(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                       const SpqrTraversalPlan &plan, std::uint32_t tree_node,
                       RawTopologySink &sink);

        void begin_reroot(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                          const SpqrTraversalPlan &plan, std::uint32_t root, RawTopologySink &sink);

        void reroot(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                    const SpqrTraversalPlan &plan, std::uint32_t parent, std::uint32_t child,
                    RawTopologySink &sink);

        // safe to call twice, and needed for trees with no arcs, else the last hook does it
        void finish_block(RawTopologySink &sink);
        bool prepared() const noexcept;
        bool finished() const noexcept;

      private:
        SnarlWorkspace *workspace_ = nullptr;
    };

    // Cut node snarls do not depend on where the SPQR tree is rooted. Emitted once per component
    SpqrTopologyCertificate emit_cut_snarl_factors(
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyComponentRecord &component,
        std::uint64_t component_id, SnarlWorkspace &workspace, RawTopologySink &sink);

    // For tests and standalone use. The `all` command runs this
    // with the other searches in one pass
    SpqrTopologyCertificate
    run_spqr_snarl_kernel(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                          const spqr_partition_index::topology_view::MappedTopologyView &topology,
                          const spqr_partition_index::topology_view::TopologyBlockRecord &block,
                          const SpqrTraversalPlan &plan, SnarlWorkspace &workspace,
                          RawTopologySink &sink);

}
