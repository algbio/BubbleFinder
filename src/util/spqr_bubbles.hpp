// Finds snarls, superbubbles and ultrabubbles with the SPQR tree of each block, and the cycle checks this needs.
// The same search for very big blocks with 64 bit ids is in spqr64_bubbles.hpp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "util/spqr_partition_views.hpp"
#include "util/spqr_topology_types.hpp"
#include "util/haplobubble.hpp"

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
        // Optional getter for edge i, so edges read from an mmap file need no copy
        const void *edge_context = nullptr;
        BidirectedEdge (*indexed_edge)(const void *, std::uint64_t) = nullptr;

        BidirectedEdge edge_at(std::uint64_t index) const
        {
            if (index >= edge_count)
                throw std::out_of_range("bidirected edge index");
            if (edges != nullptr)
                return edges[index];
            if (indexed_edge != nullptr && edge_context != nullptr)
                return indexed_edge(edge_context, index);
            throw std::invalid_argument("bidirected edge column is not bound");
        }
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

        // Only attaches the graph arrays. No tree, DP or skeleton is built
        void
        bind_native_factors(const spqr_partition_index::topology_view::MappedTopologyView &topology,
                            const spqr_partition_index::topology_view::TopologyBlockRecord &block,
                            bool dense_cache = false);
        // Blocks with only two nodes have no tree. Two edges use the S rule, more edges use the P rule
        void emit_native_two_pole_block(
            const spqr_partition_index::topology_view::MappedTopologyView &topology,
            const spqr_partition_index::topology_view::TopologyBlockRecord &block,
            RawTopologySink &output);
        void emit_native_pair(std::uint32_t first, bool first_minus, std::uint32_t second,
                              bool second_minus, bool p_factor, std::uint64_t factor_id,
                              RawTopologySink &output);
        bool native_mixed_self_loop(std::uint32_t node);
        // same as the topology record, except at self loop nodes (see bind_loop_records)
        const spqr_partition_index::topology_view::TopologyNodeRecord &
        native_node_record(std::uint32_t node) const;
        void bind_native_p_owner(std::uint32_t owner, std::uint32_t first, std::uint32_t second);
        bool native_verify_small_component(std::uint32_t first, bool first_minus,
                                           std::uint32_t second, bool second_minus);

        // if on, the next block also fills its side table (one byte per tree node)
        // side_table() is valid after that block's run, until the next block is prepared
        void request_side_table(bool enabled) noexcept;
        SideTableView side_table(std::uint64_t block, std::uint64_t tree_nodes) const noexcept;
        // Only computes the side table, for blocks whose snarls another solver wrote
        void
        compute_side_table(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                           const spqr_partition_index::topology_view::MappedTopologyView &topology,
                           const spqr_partition_index::topology_view::TopologyBlockRecord &block,
                           const SpqrTraversalPlan &plan);
        // Free a big block's side table once the separation pair step no longer needs it
        void release_side_table() noexcept;
        std::uint64_t side_table_bytes() const noexcept;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;

        friend class SnarlRerootPolicy;
        friend SpqrTopologyCertificate run_parallel_spqr_snarl_kernel(
            const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyBlockRecord &,
            const SpqrTraversalPlan &, const SpqrSubtreeSchedule &, SnarlWorkspace &,
            const std::vector<RawTopologySink *> &);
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

    SpqrTopologyCertificate
    run_parallel_spqr_snarl_kernel(const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
                                   const spqr_partition_index::topology_view::MappedTopologyView &,
                                   const spqr_partition_index::topology_view::TopologyBlockRecord &,
                                   const SpqrTraversalPlan &, const SpqrSubtreeSchedule &,
                                   SnarlWorkspace &, const std::vector<RawTopologySink *> &);

}

// SPQR ultrabubble kernel (arXiv 2604.08071, Sections 6.2 and 6.3)
namespace haplobubble
{

    struct PartitionUltrabubbleHandleOrientation
    {
        bool first_reverse = false;
        bool second_reverse = false;
    };

    // The kernel gives vertex sides, not handles. Going first->second, the first
    // side maps to the first handle. The second side maps to the flipped handle.
    constexpr PartitionUltrabubbleHandleOrientation
    partition_ultrabubble_sides_to_handle_orientation(std::uint8_t first_side,
                                                      std::uint8_t second_side) noexcept
    {
        return {first_side != 0u, second_side == 0u};
    }

}

namespace haplobubble::spqr_topology
{

    enum class SignedRawUltrabubbleOrigin : std::uint8_t
    {
        trivial = 0u,
        whole_block = 1u,
        p_node = 2u,
        r_expansion = 3u,
    };

    // A signed ultrabubble, kept before the sides are dropped. Sign 0 is '+', 1 is '-'.
    // Topology node ids are local to the index part, the other node ids are global.
    struct SignedRawUltrabubbleEvent
    {
        std::uint32_t first_topology_node = 0;
        std::uint32_t second_topology_node = 0;
        std::uint64_t first_raw_ordinal = 0;
        std::uint64_t second_raw_ordinal = 0;
        std::uint8_t first_sign = 0;
        std::uint8_t second_sign = 0;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        SignedRawUltrabubbleOrigin origin = SignedRawUltrabubbleOrigin::trivial;
        // Debug only. For a P node, the selected real, selected virtual and opposite real branches
        // For an R node, the direction (1 down, 2 up), parent type and child type
        std::uint8_t origin_detail0 = 0u;
        std::uint8_t origin_detail1 = 0u;
        std::uint8_t origin_detail2 = 0u;
    };
    static_assert(sizeof(SignedRawUltrabubbleEvent) == 32,
                  "signed UB diagnostics must reuse existing transient padding");

    class DirectedRawSuperbubbleSink;

    class SignedRawUltrabubbleSink
    {
      public:
        virtual ~SignedRawUltrabubbleSink() = default;
        virtual void push(const SignedRawUltrabubbleEvent &event) = 0;
        virtual bool wants_directed_details() const noexcept { return true; }
        virtual DirectedRawSuperbubbleSink *experimental_directed_mini_sink() noexcept
        {
            return nullptr;
        }
    };

    class UltrabubblePolicy;

    // Reusable state for one worker. It does not depend on the runner's State, so
    // the Snarl and Ultrabubble policies can share one traversal.
    class UltrabubbleBlockWorkspace final
    {
      public:
        UltrabubbleBlockWorkspace();
        ~UltrabubbleBlockWorkspace();

        UltrabubbleBlockWorkspace(const UltrabubbleBlockWorkspace &) = delete;
        UltrabubbleBlockWorkspace &operator=(const UltrabubbleBlockWorkspace &) = delete;
        UltrabubbleBlockWorkspace(UltrabubbleBlockWorkspace &&) noexcept;
        UltrabubbleBlockWorkspace &operator=(UltrabubbleBlockWorkspace &&) noexcept;

        // Clears the contents but keeps the memory when it can
        void clear() noexcept;
        std::uint64_t scratch_bytes() const noexcept;

        // Call on new workspaces before workers start. Only cut vertex data is shared
        void share_shard_cache_from(
            UltrabubbleBlockWorkspace &owner,
            const spqr_partition_index::topology_view::MappedTopologyView &topology,
            bool directed_details = true);

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;

        friend class UltrabubblePolicy;
        friend SpqrTopologyCertificate run_parallel_spqr_ultrabubble_kernel(
            const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyBlockRecord &,
            const SpqrTraversalPlan &, const SpqrSubtreeSchedule &, UltrabubbleBlockWorkspace &,
            const std::vector<RawTopologySink *> &,
            const std::vector<SignedRawUltrabubbleSink *> &);
        friend SpqrTopologyCertificate run_spqr_ultrabubble_kernel(
            const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyBlockRecord &,
            const SpqrTraversalPlan &, UltrabubbleBlockWorkspace &, RawTopologySink &,
            SignedRawUltrabubbleSink *);
        friend SpqrTopologyCertificate run_non_tree_ultrabubble_kernel(
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyBlockRecord &,
            UltrabubbleBlockWorkspace &, RawTopologySink &, SignedRawUltrabubbleSink *);
    };

    class UltrabubblePolicy final
    {
      public:
        using BorrowedSpqrTree = spqr_partition_index::spqr_view::BorrowedSpqrTree;
        using MappedTopologyView = spqr_partition_index::topology_view::MappedTopologyView;
        using TopologyBlockRecord = spqr_partition_index::topology_view::TopologyBlockRecord;

        UltrabubblePolicy(const MappedTopologyView &topology, const TopologyBlockRecord &block,
                          UltrabubbleBlockWorkspace &workspace,
                          SignedRawUltrabubbleSink *signed_sink = nullptr) noexcept;

        // Called once before the traversal, and it sets up block signs and degrees and emits nothing
        void prepare_block(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan);

        // Called directly by RawCombinedPolicy
        void postorder(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                       std::uint32_t node, RawTopologySink &sink);
        void begin_reroot(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                          std::uint32_t root, RawTopologySink &sink);
        void reroot(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                    std::uint32_t parent, std::uint32_t child, RawTopologySink &sink);
        void finish(RawTopologySink &sink);

        // Hooks called by the tree walker. All ultrabubble state lives in UltrabubbleBlockWorkspace
        template <class RunnerState>
        void postorder(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                       std::uint32_t node, SpqrRerootWorkspace<RunnerState> &,
                       RawTopologySink &sink)
        {
            postorder(tree, plan, node, sink);
        }

        template <class RunnerState>
        void begin_reroot(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                          std::uint32_t root, SpqrRerootWorkspace<RunnerState> &,
                          RawTopologySink &sink)
        {
            begin_reroot(tree, plan, root, sink);
        }

        template <class RunnerState>
        void reroot(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                    std::uint32_t parent, std::uint32_t child, SpqrRerootWorkspace<RunnerState> &,
                    RawTopologySink &sink)
        {
            reroot(tree, plan, parent, child, sink);
        }

      private:
        const MappedTopologyView *topology_ = nullptr;
        TopologyBlockRecord block_{};
        UltrabubbleBlockWorkspace *workspace_ = nullptr;
        SignedRawUltrabubbleSink *signed_sink_ = nullptr;
        const BorrowedSpqrTree *tree_ = nullptr;
        const SpqrTraversalPlan *plan_ = nullptr;
        bool prepared_ = false;
        bool pre_spqr_emitted_ = false;
        bool traversal_complete_ = false;
        bool finished_ = false;
    };

    // For tests and standalone use. The ALL mode uses the hooks above in one shared pass
    SpqrTopologyCertificate run_spqr_ultrabubble_kernel(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        const SpqrTraversalPlan &plan, UltrabubbleBlockWorkspace &workspace, RawTopologySink &sink,
        SignedRawUltrabubbleSink *signed_sink = nullptr);

    // Block with no SPQR tree (Algorithm 4). Emit trivial and whole block candidates once
    SpqrTopologyCertificate run_non_tree_ultrabubble_kernel(
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        UltrabubbleBlockWorkspace &workspace, RawTopologySink &sink,
        SignedRawUltrabubbleSink *signed_sink = nullptr);

    SpqrTopologyCertificate run_parallel_spqr_ultrabubble_kernel(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
        const spqr_partition_index::topology_view::MappedTopologyView &,
        const spqr_partition_index::topology_view::TopologyBlockRecord &, const SpqrTraversalPlan &,
        const SpqrSubtreeSchedule &, UltrabubbleBlockWorkspace &,
        const std::vector<RawTopologySink *> &, const std::vector<SignedRawUltrabubbleSink *> &);

}

// Shared step that reserves room for directed superbubble results, without allocating
namespace haplobubble::spqr_topology::superbubble_commit
{

    enum class Outcome : std::uint8_t
    {
        trash,
        entry_exit_used,
        self_collapsed,
        accepted,
    };

    // Checks run in this order. Helper (trash) node, entry or exit already used, reserve both, same node, accept.
    // Flags stay set on rejection, and entry and exit may be the same byte
    inline Outcome commit(bool trash, bool same_global, std::uint8_t &entry,
                          std::uint8_t &exit) noexcept
    {
        if (trash)
            return Outcome::trash;
        if (entry != 0u || exit != 0u)
            return Outcome::entry_exit_used;
        entry = 1u;
        exit = 1u;
        return same_global ? Outcome::self_collapsed : Outcome::accepted;
    }

}

// Finds strong superbubbles on the saved doubled graph
namespace haplobubble::spqr_topology
{

    // Read only access to edge endpoints for .spqri and GFA input, with ids and flags for added helper nodes
    class SuperbubbleRawProjection
    {
        using Mapped = spqr_partition_index::topology_view::MappedTopologyView;
        const Mapped *mapped_ = nullptr;
        spqr_partition_index::topology_view::TopologyViewHeaderDisk header_{};
        spqr_partition_index::ShardCounts counts_{};
        const std::uint64_t *mapping_ = nullptr;
        std::uint64_t global_count_ = 0u;
        std::uint64_t trash_begin_ = std::numeric_limits<std::uint64_t>::max();
        bool live_ = false;

      public:
        SuperbubbleRawProjection() = default;
        SuperbubbleRawProjection(const Mapped &mapped) : mapped_(&mapped) {}
        static SuperbubbleRawProjection live(std::uint64_t shard, std::uint64_t nodes,
                                             std::uint64_t edges, std::uint64_t global_nodes,
                                             const std::uint64_t *mapping,
                                             std::uint64_t trash_begin)
        {
            SuperbubbleRawProjection result;
            result.header_.shard_index = shard;
            result.header_.node_count = nodes;
            result.header_.edge_count = edges;
            result.counts_.nodes = nodes;
            result.counts_.edges = edges;
            result.mapping_ = mapping;
            result.global_count_ = global_nodes;
            result.trash_begin_ = trash_begin;
            result.live_ = true;
            if (!mapping && nodes > global_nodes)
                throw std::invalid_argument("superbubble identity projection range");
            for (std::uint64_t i = 0; mapping && i != nodes; ++i)
                if (mapping[i] >= global_nodes)
                    throw std::invalid_argument("superbubble global projection range");
            return result;
        }
        bool valid() const { return mapped_ ? mapped_->valid() : live_; }
        bool physical_binding() const { return mapped_ && mapped_->physical_binding(); }
        const auto &header() const { return mapped_ ? mapped_->header() : header_; }
        const auto &counts() const { return mapped_ ? mapped_->counts() : counts_; }
        std::uint64_t global_node(std::uint64_t local) const
        {
            if (mapped_)
                return mapped_->global_node(local);
            if (!live_ || local >= counts_.nodes)
                throw std::out_of_range("superbubble local projection range");
            return mapping_ ? mapping_[local] : local;
        }
        std::uint32_t node_flags(std::uint64_t local) const
        {
            if (mapped_)
                return mapped_->nodes().at(local).flags;
            return global_node(local) >= trash_begin_
                       ? spqr_partition_index::topology_view::node_trash_flag
                       : 0u;
        }
    };

    // Handles a whole block without walking the tree. Used by both tree code paths
    template <class Vertices, class Arcs, class GlobalDegree, class Workspace>
    std::optional<std::pair<std::uint32_t, std::uint32_t>>
    find_whole_block_superbubble(const Vertices &vertices, const Arcs &arcs,
                                 GlobalDegree global_degree, Workspace &workspace)
    {
        constexpr auto invalid_id = std::numeric_limits<std::uint32_t>::max();
        auto fail = [](const char *message) { throw std::runtime_error(message); };
        auto &block_offsets = workspace.block_offsets;
        auto &block_adjacency = workspace.block_adjacency;
        auto &block_cursor = workspace.block_cursor;
        auto &block_indegree = workspace.block_indegree;
        auto &block_queue = workspace.block_queue;
        auto &block_seen = workspace.block_seen;
        if (vertices.empty() || arcs.empty())
            return std::nullopt;
        if (vertices.size > invalid_id)
            fail("whole-block vertex count");
        const std::uint32_t node_count = static_cast<std::uint32_t>(vertices.size);

        // Reject early from the vertex list, before copying edges. This matters for giant R nodes
        std::uint32_t source = invalid_id;
        std::uint32_t target = invalid_id;
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            const auto &local = vertices.at(node);
            const auto global = global_degree(local.split_vertex);
            const bool is_source = local.local_in == 0u && local.local_out == global.global_out;
            const bool is_target = local.local_out == 0u && local.local_in == global.global_in;
            if (is_source == is_target)
                continue;
            if (is_source)
            {
                if (source != invalid_id)
                    return std::nullopt;
                source = node;
            }
            else
            {
                if (target != invalid_id)
                    return std::nullopt;
                target = node;
            }
        }
        if (source == invalid_id || target == invalid_id || source == target)
        {
            return std::nullopt;
        }

        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            const auto &local = vertices.at(node);
            const auto global = global_degree(local.split_vertex);
            if (node == source)
            {
                if (local.local_in != 0u || local.local_out != global.global_out)
                    return std::nullopt;
            }
            else if (node == target)
            {
                if (local.local_out != 0u || local.local_in != global.global_in)
                    return std::nullopt;
            }
            else if (local.local_in != global.global_in || local.local_out != global.global_out)
            {
                return std::nullopt;
            }
        }

        block_offsets.assign(static_cast<std::size_t>(node_count) + 1u, 0u);
        block_indegree.assign(node_count, 0u);
        for (std::uint64_t index = 0; index < arcs.size; ++index)
        {
            const auto arc = arcs.at(index);
            if (arc.source >= node_count || arc.target >= node_count)
                fail("whole-block arc endpoint");
            ++block_offsets[static_cast<std::size_t>(arc.source) + 1u];
            ++block_indegree[arc.target];
        }
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            block_offsets[static_cast<std::size_t>(node) + 1u] += block_offsets[node];
        }
        block_adjacency.resize(static_cast<std::size_t>(arcs.size));
        block_cursor = block_offsets;
        for (std::uint64_t index = 0; index < arcs.size; ++index)
        {
            const auto arc = arcs.at(index);
            block_adjacency[block_cursor[arc.source]++] = arc.target;
        }
        block_queue.resize(node_count);
        std::uint32_t head = 0;
        std::uint32_t tail = 0;
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            if (block_indegree[node] == 0u)
                block_queue[tail++] = node;
        }
        std::uint32_t seen_count = 0;
        while (head < tail)
        {
            const std::uint32_t node = block_queue[head++];
            ++seen_count;
            for (std::uint64_t offset = block_offsets[node];
                 offset < block_offsets[static_cast<std::uint64_t>(node) + 1u]; ++offset)
            {
                const std::uint32_t next = block_adjacency[offset];
                if (--block_indegree[next] == 0u)
                {
                    block_queue[tail++] = next;
                }
            }
        }
        if (seen_count != node_count)
            return std::nullopt;

        block_seen.assign(node_count, 0u);
        block_queue.clear();
        block_queue.push_back(source);
        block_seen[source] = 1u;
        bool reaches = false;
        while (!block_queue.empty() && !reaches)
        {
            const std::uint32_t node = block_queue.back();
            block_queue.pop_back();
            for (std::uint64_t offset = block_offsets[node];
                 offset < block_offsets[static_cast<std::uint64_t>(node) + 1u]; ++offset)
            {
                const std::uint32_t next = block_adjacency[offset];
                if (next == target)
                {
                    reaches = true;
                    break;
                }
                if (block_seen[next] == 0u)
                {
                    block_seen[next] = 1u;
                    block_queue.push_back(next);
                }
            }
        }
        if (!reaches)
            return std::nullopt;

        return std::pair{source, target};
    }

    inline constexpr std::uint32_t superbubble_kernel_certificate_version = 2u;
    inline constexpr std::uint32_t superbubble_performance_certificate_version = 3u;

    enum class DirectedRawSuperbubbleOrigin : std::uint8_t
    {
        mini = 0,
        spqr = 1,
        whole_block = 2
    };

    // Diagnostic only. It tells apart the two SPQR producers that share the same origin
    enum class DirectedRawSuperbubbleKind : std::uint8_t
    {
        mini = 0,
        spqr_edge = 1,
        spqr_p_node = 2,
        whole_block = 3
    };

    // A directed bubble, saved before its entry, exit and orientation are dropped
    // Plain ids are local to a part, global ids cover the whole graph, reverse marks the split side
    struct DirectedRawSuperbubbleEvent
    {
        std::uint64_t source_raw_ordinal = 0;
        std::uint64_t target_raw_ordinal = 0;
        std::uint64_t source_global_raw_ordinal = 0;
        std::uint64_t target_global_raw_ordinal = 0;
        bool source_reverse = false;
        bool target_reverse = false;
        bool nontrivial = false;
        DirectedRawSuperbubbleOrigin origin = DirectedRawSuperbubbleOrigin::mini;
        DirectedRawSuperbubbleKind kind = DirectedRawSuperbubbleKind::mini;
    };
    static_assert(sizeof(DirectedRawSuperbubbleEvent) == 40u,
                  "directed superbubble diagnostics must reuse transient padding");

    class DirectedRawSuperbubbleSink
    {
      public:
        virtual ~DirectedRawSuperbubbleSink() = default;
        virtual void push(const DirectedRawSuperbubbleEvent &event) = 0;
    };

    enum class DirectedSpqrCandidateProbeKind : std::uint8_t
    {
        edge = 0u,
        p_node = 1u,
    };

    inline constexpr std::uint32_t probe_reject_current_cyclic = 1u << 0u;
    inline constexpr std::uint32_t probe_reject_current_source_sink = 1u << 1u;
    inline constexpr std::uint32_t probe_reject_current_leakage = 1u << 2u;
    inline constexpr std::uint32_t probe_reject_back_direct = 1u << 3u;
    inline constexpr std::uint32_t probe_reject_source_out_zero = 1u << 4u;
    inline constexpr std::uint32_t probe_reject_target_in_zero = 1u << 5u;
    inline constexpr std::uint32_t probe_reject_source_in_nonzero = 1u << 6u;
    inline constexpr std::uint32_t probe_reject_target_out_nonzero = 1u << 7u;
    inline constexpr std::uint32_t probe_reject_source_global_degree = 1u << 8u;
    inline constexpr std::uint32_t probe_reject_target_global_degree = 1u << 9u;
    inline constexpr std::uint32_t probe_reject_additional_direct = 1u << 10u;
    inline constexpr std::uint32_t probe_reject_p_branch_source_in = 1u << 11u;
    inline constexpr std::uint32_t probe_reject_p_branch_target_out = 1u << 12u;
    inline constexpr std::uint32_t probe_reject_p_branch_cyclic = 1u << 13u;
    inline constexpr std::uint32_t probe_reject_p_branch_source_sink = 1u << 14u;
    inline constexpr std::uint32_t probe_reject_p_branch_leakage = 1u << 15u;
    inline constexpr std::uint32_t probe_reject_p_direct_reverse = 1u << 16u;
    inline constexpr std::uint32_t probe_reject_p_branch_set_mismatch = 1u << 17u;
    inline constexpr std::uint32_t probe_reject_p_empty = 1u << 18u;
    inline constexpr std::uint32_t probe_reject_p_single = 1u << 19u;
    inline constexpr std::uint32_t probe_reject_p_source_global_degree = 1u << 20u;
    inline constexpr std::uint32_t probe_reject_p_target_global_degree = 1u << 21u;
    inline constexpr std::uint32_t probe_reject_commit_trash = 1u << 22u;
    inline constexpr std::uint32_t probe_reject_commit_entry_exit = 1u << 23u;
    inline constexpr std::uint32_t probe_reject_commit_self_collapsed = 1u << 24u;

    struct DirectedSpqrCandidateProbeRecord
    {
        std::uint32_t source_split = spqr_partition_index::split_view::invalid_id;
        std::uint32_t target_split = spqr_partition_index::split_view::invalid_id;
        std::uint32_t tree_node = spqr_partition_index::split_view::invalid_id;
        std::uint32_t rejection_mask = 0u;
        DirectedSpqrCandidateProbeKind kind = DirectedSpqrCandidateProbeKind::edge;
    };

    // Diagnostic only. Degrees are (in_s, out_s, in_t, out_t).
    // current and back use their own pole order. adjusted and global use the candidate's order
    struct DirectedSpqrCandidateProbeDetails
    {
        std::uint64_t current_degrees[4]{};
        std::uint64_t back_degrees[4]{};
        std::uint64_t adjusted_degrees[4]{};
        std::uint64_t global_degrees[4]{};
        std::uint32_t current_poles[2]{};
        std::uint32_t back_poles[2]{};
        std::uint64_t direct_forward = 0u;
        std::uint64_t direct_reverse = 0u;
        std::uint64_t good_source_branches = 0u;
        std::uint64_t good_target_branches = 0u;
        // Flag bits in order acyclic, leak, global source or sink, direct_st, direct_ts
        std::uint8_t current_flags = 0u;
        std::uint8_t back_flags = 0u;
        bool swapped = false;
        bool additional_check = false;
        bool expansion_is_up = false;
    };

    class DirectedSpqrCandidateProbeSink
    {
      public:
        virtual ~DirectedSpqrCandidateProbeSink() = default;
        virtual void push(const DirectedSpqrCandidateProbeRecord &record) = 0;
        virtual bool wants_details() const noexcept { return false; }
        virtual void push_with_details(const DirectedSpqrCandidateProbeRecord &record,
                                       const DirectedSpqrCandidateProbeDetails &)
        {
            push(record);
        }
    };

    // Work counters (records seen or kept). No timing, no progress output
    struct SuperbubblePerformanceCertificate
    {
        std::uint32_t certificate_version = superbubble_performance_certificate_version;
        std::uint32_t reserved = 0;
        std::uint64_t component_csr_vertex_visits = 0;
        std::uint64_t component_csr_arc_visits = 0;
        std::uint64_t source_table_build_count = 0;
        std::uint64_t source_table_replay_count = 0;
        std::uint64_t validated_blocks = 0;
        std::uint64_t block_vertex_validation_visits = 0;
        std::uint64_t block_arc_validation_visits = 0;
        std::uint64_t contracted_csr_materialization_count = 0;
        std::uint64_t contracted_csr_reuse_count = 0;
        std::uint64_t feedback_cyclic_skeleton_count = 0;
        std::uint64_t feedback_csr_materialization_count = 0;
        std::uint64_t feedback_csr_reuse_count = 0;
        std::uint64_t peak_component_source_records = 0;
        std::uint64_t retained_component_source_records = 0;
        std::uint64_t sparse_candidate_records = 0;
        std::uint64_t peak_sparse_candidate_records = 0;
    };

    // Counters for one directed SPQR component
    struct SuperbubbleKernelCertificate
    {
        std::uint32_t certificate_version = superbubble_kernel_certificate_version;
        std::uint32_t reserved = 0;
        std::uint64_t component_id = 0;
        SpqrTopologyCertificate traversal{};
        std::uint64_t blocks = 0;
        std::uint64_t postorder_sweeps = 0;
        std::uint64_t preorder_sweeps = 0;
        std::uint64_t mini_candidates = 0;
        std::uint64_t mini_pairs = 0;
        std::uint64_t spqr_candidates = 0;
        std::uint64_t spqr_pairs = 0;
        std::uint64_t whole_block_candidates = 0;
        std::uint64_t whole_block_pairs = 0;
        std::uint64_t rejected_entry_exit = 0;
        std::uint64_t self_collapsed = 0;
        SuperbubblePerformanceCertificate performance{};
    };

    // One per worker, reused across components. It does not keep the graph data or the output
    class SuperbubbleWorkspace
    {
      public:
        SuperbubbleWorkspace();
        ~SuperbubbleWorkspace();

        SuperbubbleWorkspace(const SuperbubbleWorkspace &) = delete;
        SuperbubbleWorkspace &operator=(const SuperbubbleWorkspace &) = delete;
        SuperbubbleWorkspace(SuperbubbleWorkspace &&) noexcept;
        SuperbubbleWorkspace &operator=(SuperbubbleWorkspace &&) noexcept;

        void reserve_split_vertices(std::size_t count);
        std::size_t scratch_bytes() const noexcept;

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;

        friend SuperbubbleKernelCertificate run_split_superbubble_component(
            const spqr_partition_index::split_view::SplitView &,
            const spqr_partition_index::split_view::SplitComponentRecord &,
            const SuperbubbleRawProjection &, std::uint64_t, SuperbubbleWorkspace &,
            RawTopologySink &, DirectedRawSuperbubbleSink *);
        friend SuperbubbleKernelCertificate run_owned_split_superbubble_component(
            const spqr_partition_index::split_view::ValidatedSplitViewData &,
            const SuperbubbleRawProjection &, std::uint64_t, SuperbubbleWorkspace &,
            DirectedRawSuperbubbleSink &);
        friend SuperbubbleKernelCertificate run_owned_split_superbubble_component(
            const spqr_partition_index::split_view::ValidatedSplitViewData &,
            const SuperbubbleRawProjection &, std::uint64_t, SuperbubbleWorkspace &,
            DirectedRawSuperbubbleSink &, DirectedSpqrCandidateProbeSink &);
        friend SuperbubbleKernelCertificate
        probe_tree_only_split_spqr_component(const spqr_partition_index::split_view::SplitView &,
                                             const SuperbubbleRawProjection &, std::uint64_t,
                                             SuperbubbleWorkspace &, const std::uint8_t *,
                                             std::uint64_t, DirectedSpqrCandidateProbeSink &);
        friend SuperbubbleKernelCertificate run_tree_only_split_superbubble_component(
            const spqr_partition_index::split_view::SplitView &, const SuperbubbleRawProjection &,
            std::uint64_t, SuperbubbleWorkspace &, DirectedRawSuperbubbleSink &, std::uint32_t);
        friend class OwnedSplitSuperbubbleComponentStream;
    };

    // Builds and streams the blocks of one component. Each block comes once, in order,
    // and its data can be freed after consume_block returns
    class OwnedSplitSuperbubbleComponentStream
    {
      public:
        OwnedSplitSuperbubbleComponentStream(
            const spqr_partition_index::split_view::SplitGraphData &graph,
            const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
            SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink);
        ~OwnedSplitSuperbubbleComponentStream();

        OwnedSplitSuperbubbleComponentStream(const OwnedSplitSuperbubbleComponentStream &) = delete;
        OwnedSplitSuperbubbleComponentStream &
        operator=(const OwnedSplitSuperbubbleComponentStream &) = delete;
        OwnedSplitSuperbubbleComponentStream(OwnedSplitSuperbubbleComponentStream &&) = delete;
        OwnedSplitSuperbubbleComponentStream &
        operator=(OwnedSplitSuperbubbleComponentStream &&) = delete;

        void consume_block(std::uint64_t block_index,
                           const spqr_partition_index::spqr_view::CompactSpqrTree *tree,
                           std::uint32_t requested_workers = 1u);
        SuperbubbleKernelCertificate finish();

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // First the small arcs, then each block in order with its SPQR passes, then the whole block check
    SuperbubbleKernelCertificate run_split_superbubble_component(
        const spqr_partition_index::split_view::SplitView &split,
        const spqr_partition_index::split_view::SplitComponentRecord &component,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, RawTopologySink &sink,
        DirectedRawSuperbubbleSink *directed_sink = nullptr);

    // Same search for a component the caller already holds in memory. Only directed events are used
    SuperbubbleKernelCertificate run_owned_split_superbubble_component(
        const spqr_partition_index::split_view::ValidatedSplitViewData &split,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink);

    // Debug version that also tests every SPQR edge and P node candidate. Not used in normal runs
    SuperbubbleKernelCertificate run_owned_split_superbubble_component(
        const spqr_partition_index::split_view::ValidatedSplitViewData &split,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink,
        DirectedSpqrCandidateProbeSink &probe_sink);

    // Same kernel for tree only indices, with degrees from the block arcs and no rebuild.
    // threads > 1 may split a big tree into subtrees, but output order stays the same
    SuperbubbleKernelCertificate run_tree_only_split_superbubble_component(
        const spqr_partition_index::split_view::SplitView &split,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink,
        std::uint32_t threads = 1u);

    // Test only. Rebuilds global degrees from the blocks, runs only the SPQR step
    SuperbubbleKernelCertificate probe_tree_only_split_spqr_component(
        const spqr_partition_index::split_view::SplitView &split,
        const SuperbubbleRawProjection &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, const std::uint8_t *probe_split_vertex_mask,
        std::uint64_t probe_split_vertex_count, DirectedSpqrCandidateProbeSink &probe_sink);

    // Experimental guesses of four port superbubbles from ultrabubble events, not real results
    // Turn on four port details in the ultrabubble pass before using this

    inline std::uint32_t
    four_port_superbubble_rejection_mask(const SignedRawUltrabubbleEvent &event) noexcept
    {
        return static_cast<std::uint32_t>(event.origin_detail0) |
               (static_cast<std::uint32_t>(event.origin_detail1) << 8u) |
               (static_cast<std::uint32_t>(event.origin_detail2) << 16u);
    }

    // same mapping as four_port_directed_kind in the topology view writer
    inline DirectedRawSuperbubbleKind four_port_superbubble_kind(SignedRawUltrabubbleOrigin origin)
    {
        switch (origin)
        {
        case SignedRawUltrabubbleOrigin::trivial:
            return DirectedRawSuperbubbleKind::mini;
        case SignedRawUltrabubbleOrigin::whole_block:
            return DirectedRawSuperbubbleKind::whole_block;
        case SignedRawUltrabubbleOrigin::p_node:
            return DirectedRawSuperbubbleKind::spqr_p_node;
        case SignedRawUltrabubbleOrigin::r_expansion:
            return DirectedRawSuperbubbleKind::spqr_edge;
        }
        throw std::invalid_argument("unknown experimental four-port origin");
    }

    inline DirectedRawSuperbubbleEvent
    make_four_port_superbubble_prediction(const SignedRawUltrabubbleEvent &event)
    {
        constexpr auto ub = static_cast<std::uint8_t>(::haplobubble::TopologyUltrabubble);
        constexpr auto snarl = static_cast<std::uint8_t>(::haplobubble::TopologySnarl);
        constexpr auto known = static_cast<std::uint8_t>(
            ::haplobubble::TopologySnarl | ::haplobubble::TopologySuperbubble |
            ::haplobubble::TopologyUltrabubble | ::haplobubble::TopologyTwoSep);
        constexpr auto max_global = std::numeric_limits<std::uint64_t>::max() / 2u;
        if (event.first_sign > 1u || event.second_sign > 1u ||
            event.first_topology_node == event.second_topology_node ||
            event.first_raw_ordinal == event.second_raw_ordinal ||
            event.first_raw_ordinal > max_global || event.second_raw_ordinal > max_global ||
            !valid_topology_masks(event.topology_mask, event.nontrivial_topology_mask) ||
            (event.topology_mask & static_cast<std::uint8_t>(~known)) != 0u ||
            (event.topology_mask & ub) == 0u || (event.topology_mask & snarl) == 0u ||
            ((event.nontrivial_topology_mask & ub) != 0u &&
             (event.nontrivial_topology_mask & snarl) == 0u))
        {
            throw std::invalid_argument("invalid experimental four-port UB witness");
        }
        DirectedRawSuperbubbleEvent prediction{};
        prediction.source_raw_ordinal = event.first_topology_node;
        prediction.target_raw_ordinal = event.second_topology_node;
        prediction.source_global_raw_ordinal = event.first_raw_ordinal;
        prediction.target_global_raw_ordinal = event.second_raw_ordinal;
        const auto orientation = ::haplobubble::partition_ultrabubble_sides_to_handle_orientation(
            event.first_sign, event.second_sign);
        prediction.source_reverse = orientation.first_reverse;
        prediction.target_reverse = orientation.second_reverse;
        prediction.nontrivial = (event.nontrivial_topology_mask & ub) != 0u;
        prediction.kind = four_port_superbubble_kind(event.origin);
        switch (prediction.kind)
        {
        case DirectedRawSuperbubbleKind::mini:
            prediction.origin = DirectedRawSuperbubbleOrigin::mini;
            break;
        case DirectedRawSuperbubbleKind::whole_block:
            prediction.origin = DirectedRawSuperbubbleOrigin::whole_block;
            break;
        case DirectedRawSuperbubbleKind::spqr_p_node:
        case DirectedRawSuperbubbleKind::spqr_edge:
            prediction.origin = DirectedRawSuperbubbleOrigin::spqr;
            break;
        }
        return prediction;
    }

    struct FourPortSuperbubbleProbeCounts
    {
        std::uint64_t occurrences = 0u;
        std::uint64_t rejected = 0u;
        std::uint64_t accepted_witnesses = 0u;
        std::uint64_t predicted_events = 0u;
    };

    struct FourPortSuperbubbleProbeCounters
    {
        FourPortSuperbubbleProbeCounts total{};
        // indexed by origin (trivial, whole_block, P, R)
        std::array<FourPortSuperbubbleProbeCounts, 4> by_origin{};
        // Includes mask zero. Counts real events only, not the added reverse complement ones
        std::map<std::uint32_t, std::uint64_t> rejection_mask_histogram;
        // Trivial ultrabubble events that the small directed check took over. Still counted
        std::uint64_t superseded_trivial = 0u;
        // Separate from the ultrabubble counters above
        std::uint64_t directed_mini_accepted = 0u;
        std::uint64_t directed_mini_events = 0u;
    };

    // Test receiver that only counts events and does not keep them.
    // An output error stops it, so a partial run is not a full result
    class FourPortSuperbubbleProbeSink final : public SignedRawUltrabubbleSink
    {
        class DirectedMiniSink final : public DirectedRawSuperbubbleSink
        {
          public:
            explicit DirectedMiniSink(FourPortSuperbubbleProbeSink &owner) : owner_(owner) {}
            void push(const DirectedRawSuperbubbleEvent &event) override
            {
                if (event.origin != DirectedRawSuperbubbleOrigin::mini ||
                    event.kind != DirectedRawSuperbubbleKind::mini || event.nontrivial)
                {
                    throw std::invalid_argument(
                        "experimental directed mini channel received a non-mini event");
                }
                auto &counters = owner_.counters_;
                require_room(counters.directed_mini_events, 1u);
                const bool completes_pair = (counters.directed_mini_events & 1u) != 0u;
                if (completes_pair)
                    require_room(counters.directed_mini_accepted, 1u);
                owner_.output_.push(event); // passed on as is
                increment(counters.directed_mini_events);
                if (completes_pair)
                    increment(counters.directed_mini_accepted);
            }

          private:
            FourPortSuperbubbleProbeSink &owner_;
        };

      public:
        static constexpr bool experimental_reverse_complement_synthesis = true;
        static constexpr bool provides_exact_superbubble_results = false;

        explicit FourPortSuperbubbleProbeSink(DirectedRawSuperbubbleSink &output)
            : output_(output), directed_mini_sink_(*this)
        {
        }

        FourPortSuperbubbleProbeSink(const FourPortSuperbubbleProbeSink &) = delete;
        FourPortSuperbubbleProbeSink &operator=(const FourPortSuperbubbleProbeSink &) = delete;
        FourPortSuperbubbleProbeSink(FourPortSuperbubbleProbeSink &&) = delete;
        FourPortSuperbubbleProbeSink &operator=(FourPortSuperbubbleProbeSink &&) = delete;

        // Off by default. Turn on only when the producer also writes four port details
        void enable_experimental_directed_mini_channel() noexcept { directed_mini_enabled_ = true; }

        DirectedRawSuperbubbleSink *experimental_directed_mini_sink() noexcept override
        {
            return directed_mini_enabled_ ? &directed_mini_sink_ : nullptr;
        }

        const FourPortSuperbubbleProbeCounters &counters() const noexcept { return counters_; }

        void push(const SignedRawUltrabubbleEvent &event) override
        {
            // check every event, even rejected ones, so bad data is not hidden in the counts
            auto prediction = make_four_port_superbubble_prediction(event);
            const auto mask = four_port_superbubble_rejection_mask(event);
            // Trivial events ignore the source in and target out bits. Other events use the mask as is
            const auto decision_mask =
                event.origin == SignedRawUltrabubbleOrigin::trivial
                    ? mask & ~(probe_reject_source_in_nonzero | probe_reject_target_out_nonzero)
                    : mask;
            auto &per_origin = counters_.by_origin.at(static_cast<std::size_t>(event.origin));
            auto &histogram = counters_.rejection_mask_histogram[mask];
            increment(counters_.total.occurrences);
            increment(per_origin.occurrences);
            increment(histogram);
            if (directed_mini_enabled_ && event.origin == SignedRawUltrabubbleOrigin::trivial)
            {
                increment(counters_.superseded_trivial);
                return;
            }
            if (decision_mask != 0u)
            {
                increment(counters_.total.rejected);
                increment(per_origin.rejected);
                return;
            }
            // Check there is room for both records before sending either
            require_room(counters_.total.predicted_events, 2u);
            require_room(per_origin.predicted_events, 2u);
            increment(counters_.total.accepted_witnesses);
            increment(per_origin.accepted_witnesses);
            output_.push(prediction);
            increment(counters_.total.predicted_events);
            increment(per_origin.predicted_events);

            // To make the reverse event, swap the endpoints, then flip both orientations
            std::swap(prediction.source_raw_ordinal, prediction.target_raw_ordinal);
            std::swap(prediction.source_global_raw_ordinal, prediction.target_global_raw_ordinal);
            const bool source_reverse = prediction.source_reverse;
            prediction.source_reverse = !prediction.target_reverse;
            prediction.target_reverse = !source_reverse;
            output_.push(prediction);
            increment(counters_.total.predicted_events);
            increment(per_origin.predicted_events);
        }

      private:
        static void require_room(std::uint64_t value, std::uint64_t amount)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - amount)
            {
                throw std::overflow_error("experimental four-port probe counter overflow");
            }
        }

        static void increment(std::uint64_t &value)
        {
            require_room(value, 1u);
            ++value;
        }

        DirectedRawSuperbubbleSink &output_;
        FourPortSuperbubbleProbeCounters counters_{};
        bool directed_mini_enabled_ = false;
        DirectedMiniSink directed_mini_sink_;
    };

}
