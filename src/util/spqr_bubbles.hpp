// Finds snarls, superbubbles and ultrabubbles with the SPQR tree of each block, and the cycle checks this needs.
// The same search for very big blocks with 64 bit ids is in spqr64_bubbles.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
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

    // topology_node ids are local to one part of the index, and the other node ids are global
    // Sign 0 means plus, 1 means minus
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
    };

    class SignedRawUltrabubbleSink
    {
      public:
        virtual ~SignedRawUltrabubbleSink() = default;
        virtual void push(const SignedRawUltrabubbleEvent &event) = 0;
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

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;

        friend class UltrabubblePolicy;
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

    // Finds strong superbubbles on the saved doubled graph

    inline constexpr std::uint32_t superbubble_kernel_certificate_version = 2u;
    inline constexpr std::uint32_t superbubble_performance_certificate_version = 3u;

    enum class DirectedRawSuperbubbleOrigin : std::uint8_t
    {
        mini = 0,
        spqr = 1,
        whole_block = 2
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
    };

    class DirectedRawSuperbubbleSink
    {
      public:
        virtual ~DirectedRawSuperbubbleSink() = default;
        virtual void push(const DirectedRawSuperbubbleEvent &event) = 0;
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
            const spqr_partition_index::topology_view::MappedTopologyView &, std::uint64_t,
            SuperbubbleWorkspace &, RawTopologySink &, DirectedRawSuperbubbleSink *);
        friend SuperbubbleKernelCertificate run_owned_split_superbubble_component(
            const spqr_partition_index::split_view::ValidatedSplitViewData &,
            const spqr_partition_index::topology_view::MappedTopologyView &, std::uint64_t,
            SuperbubbleWorkspace &, DirectedRawSuperbubbleSink &);
        friend class OwnedSplitSuperbubbleComponentStream;
    };

    // Builds and streams the blocks of one component. Each block comes once, in order,
    // and its data can be freed after consume_block returns
    class OwnedSplitSuperbubbleComponentStream
    {
      public:
        OwnedSplitSuperbubbleComponentStream(
            const spqr_partition_index::split_view::SplitGraphData &graph,
            const spqr_partition_index::topology_view::MappedTopologyView &raw_projection,
            std::uint64_t component_id, SuperbubbleWorkspace &workspace,
            DirectedRawSuperbubbleSink &directed_sink);
        ~OwnedSplitSuperbubbleComponentStream();

        OwnedSplitSuperbubbleComponentStream(const OwnedSplitSuperbubbleComponentStream &) = delete;
        OwnedSplitSuperbubbleComponentStream &
        operator=(const OwnedSplitSuperbubbleComponentStream &) = delete;
        OwnedSplitSuperbubbleComponentStream(OwnedSplitSuperbubbleComponentStream &&) = delete;
        OwnedSplitSuperbubbleComponentStream &
        operator=(OwnedSplitSuperbubbleComponentStream &&) = delete;

        void consume_block(std::uint64_t block_index,
                           const spqr_partition_index::spqr_view::CompactSpqrTree *tree);
        SuperbubbleKernelCertificate finish();

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // First the small arcs, then each block in order with its SPQR passes, then the whole block check
    SuperbubbleKernelCertificate run_split_superbubble_component(
        const spqr_partition_index::split_view::SplitView &split,
        const spqr_partition_index::split_view::SplitComponentRecord &component,
        const spqr_partition_index::topology_view::MappedTopologyView &raw_projection,
        std::uint64_t component_id, SuperbubbleWorkspace &workspace, RawTopologySink &sink,
        DirectedRawSuperbubbleSink *directed_sink = nullptr);

    // Same search for a component the caller already holds in memory. Only directed events are used
    SuperbubbleKernelCertificate run_owned_split_superbubble_component(
        const spqr_partition_index::split_view::ValidatedSplitViewData &split,
        const spqr_partition_index::topology_view::MappedTopologyView &raw_projection,
        std::uint64_t component_id, SuperbubbleWorkspace &workspace,
        DirectedRawSuperbubbleSink &directed_sink);

}
