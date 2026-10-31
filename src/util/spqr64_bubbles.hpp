// Finds snarls, superbubbles and ultrabubbles in very big blocks whose ids need 64 bits. Same search as
// spqr_bubbles.hpp, kept apart so that normal blocks keep their smaller 32 bit ids.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/query64_directed_feedback_arcs.hpp"
#include "util/spqr64_index_reader.hpp"
#include "spqr_tree.h"
#include "io/partitioned_input.hpp"

// Size and overflow checks shared by the 64 bit query code
namespace haplobubble::spqr_topology::query64::detail
{
    inline std::size_t checked_size(std::uint64_t count, const char *what)
    {
        if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t))
        {
            if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                throw std::overflow_error(std::string("64-bit query size_t overflow: ") + what);
        }
        return static_cast<std::size_t>(count);
    }
    template <class T> inline std::size_t checked_column(std::uint64_t count, const char *what)
    {
        const std::size_t size = checked_size(count, what);
        // max_size already covers sizeof(T), allocator and ptrdiff_t limits
        if (size > std::vector<T>().max_size())
            throw std::length_error(std::string("64-bit query vector limit: ") + what);
        return size;
    }
}

// linear time acyclic checks for bidirected SPQR skeletons
namespace haplobubble::spqr_topology::query64
{

    inline constexpr std::uint32_t bidirected_invalid_node =
        std::numeric_limits<std::uint32_t>::max();

    // signs as in the paper, where 0 is '+' and 1 is '-'
    struct BidirectedEdge
    {
        std::uint32_t first = bidirected_invalid_node;
        std::uint32_t second = bidirected_invalid_node;
        std::uint8_t first_sign = 0;
        std::uint8_t second_sign = 0;
        // The caller's own edge id. Ids do not need to be consecutive
        std::uint64_t edge_id = 0;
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
            {
                (void)detail::checked_column<BidirectedEdge>(index + 1u, "AoS edge column");
                return edges[detail::checked_size(index, "edge index")];
            }
            if (indexed_edge != nullptr && edge_context != nullptr)
                return indexed_edge(edge_context, index);
            throw std::invalid_argument("bidirected edge column is not bound");
        }
    };

    // If switchable, flipping some vertices directs every edge, and edge i goes from
    // directed_sources[i] to directed_targets[i]. The arrays live in the workspace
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
        // Stays 0 unless the graph is connected, acyclic and has the two tips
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

    // if both expected tips are invalid, tips come back sorted, else in the caller's order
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

    // Feedback edges for bidirected graphs with no tips

    struct BidirectedFeedbackEdgeResult
    {
        bool acyclic = true;
        bool exceptional_cycloid = false;
        // Edge ids in input order. UINT64_MAX is a valid id (no sentinel)
        const std::uint64_t *feedback_edge_ids = nullptr;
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
        std::vector<std::uint64_t> dense_edge_ids_;
        std::vector<std::uint64_t> feedback_edge_ids_;
    };

    // Section 6.3 of arXiv 2604.08071. The input must have no tips,
    // and an exceptional cycloid (Lemma 13) returns no feedback edges
    BidirectedFeedbackEdgeResult
    compute_tipless_bidirected_feedback_edges(const BidirectedGraphView &graph,
                                              BidirectedFeedbackEdgeWorkspace &workspace);

}

// Finds snarls directly on an SPQR tree stored with 64 bit ids
namespace spqr_partition_index
{

    constexpr std::uint8_t wide_snarl_tip = 1u;
    constexpr std::uint8_t wide_snarl_cut = 2u;
    constexpr std::uint8_t wide_snarl_bad_here = 4u;
    constexpr std::uint8_t wide_snarl_trash = 8u;

    struct WideSnarlContext
    {
        std::vector<std::uint8_t> flags;
        std::vector<std::uint8_t> bad_cut_counts;
    };

    struct WideSnarlEndpoint
    {
        std::uint64_t node = 0;
        std::uint8_t sign = 0;

        bool operator<(const WideSnarlEndpoint &other) const noexcept
        {
            return node < other.node || (node == other.node && sign < other.sign);
        }

        bool operator==(const WideSnarlEndpoint &other) const noexcept
        {
            return node == other.node && sign == other.sign;
        }
    };

    struct WideSnarlPair
    {
        WideSnarlEndpoint first;
        WideSnarlEndpoint second;

        bool operator<(const WideSnarlPair &other) const noexcept
        {
            return first < other.first || (!(other.first < first) && second < other.second);
        }

        bool operator==(const WideSnarlPair &other) const noexcept
        {
            return first == other.first && second == other.second;
        }
    };

    std::vector<WideSnarlPair> solve_wide_spqr_snarls(const WideSpqrPayload &payload,
                                                      const WideSnarlContext &context);

}

// Superbubble search for graphs with 64 bit node ids.
// Node ids are stored in 32, 40 or 64 bits to save memory.
namespace wide_clsd
{

    using Vertex = std::uint64_t;
    using Bubble = std::pair<Vertex, Vertex>;

    struct Tree
    {
        Vertex entrance = 0;
        Vertex exit = 0;
        std::vector<Tree> children;

        Tree() = default;
        Tree(Vertex first, Vertex second) : entrance(first), exit(second) {}
        Tree(const Tree &other);
        Tree(Tree &&other) noexcept = default;
        Tree &operator=(Tree other);
        ~Tree();

        void swap(Tree &other) noexcept;
    };

    class IdColumn
    {
      public:
        enum class Width : std::uint8_t
        {
            u32,
            u40,
            u64
        };

        IdColumn() = default;
        explicit IdColumn(std::vector<Vertex> values);

        void assign(std::vector<Vertex> values);
        void reserve(Vertex count);
        // After resize(), threads may set() different indices at the same time
        void resize(Vertex count, Vertex max_value_hint);
        void push_back(Vertex value);
        void set(Vertex index, Vertex value);

        Vertex operator[](Vertex index) const;
        Vertex size() const { return size_; }
        bool empty() const { return size_ == 0; }
        Width width() const { return width_; }

      private:
        void promote(Width width);
        void append(Vertex value);

        Width width_ = Width::u32;
        Vertex size_ = 0;
        std::vector<std::uint32_t> u32_;
        std::vector<std::uint8_t> u40_;
        std::vector<Vertex> u64_;
    };

    struct EdgeList
    {
        Vertex node_count = 0;
        IdColumn source;
        IdColumn target;
    };

    struct Options
    {
        bool include_weak = true;
        bool include_trivial = true;
        std::size_t threads = 1;
    };

    std::vector<Bubble> detect(const EdgeList &edges, Options options = {},
                               std::vector<Tree> *trees = nullptr);
    std::vector<Bubble> detect(EdgeList &&edges, Options options = {},
                               std::vector<Tree> *trees = nullptr);

}

// Small C++ wrapper that reads the block cut tree arrays from the Rust code, with 64 bit ids
namespace spqr_index
{

    inline std::size_t wide_bc_size(std::uint64_t value, const char *what)
    {
        if (value > std::numeric_limits<std::size_t>::max())
        {
            throw std::overflow_error(what);
        }
        return static_cast<std::size_t>(value);
    }

    struct WideArray
    {
        const std::uint64_t *values = nullptr;
        const std::uint32_t *low = nullptr;
        const std::uint8_t *high = nullptr;
        std::uint64_t length = 0;
        std::uint64_t identity_prefix = 0;

        std::size_t size() const { return wide_bc_size(length, "too many BC-tree values"); }
        bool empty() const noexcept { return length == 0; }
        std::uint64_t operator[](std::size_t index) const noexcept
        {
            if (static_cast<std::uint64_t>(index) < identity_prefix)
                return index;
            index -= static_cast<std::size_t>(identity_prefix);
            if (low == nullptr)
                return values[index];
            return static_cast<std::uint64_t>(low[index]) |
                   (static_cast<std::uint64_t>(high[index]) << 32);
        }
    };

    struct WideBlocks
    {
        using Tree = std::unique_ptr<SpqrWideBCTreeFFI, decltype(&spqr_wide_bc_tree_free_u64)>;

        WideBlocks() : tree(nullptr, spqr_wide_bc_tree_free_u64) {}
        WideBlocks(WideBlocks &&) = default;
        WideBlocks &operator=(WideBlocks &&) = default;
        WideBlocks(const WideBlocks &) = delete;
        WideBlocks &operator=(const WideBlocks &) = delete;

        Tree tree;
        std::uint64_t component_count = 0;
        std::vector<std::uint64_t> node_offsets;
        WideArray nodes;
        bool derived_nodes = false;
        std::vector<std::uint64_t> edge_offsets;
        WideArray edges;
        WideArray cut_vertices;
    };

    inline WideBlocks take_wide_blocks(SpqrWideBCTreeFFI *raw, bool compact)
    {
        if (raw == nullptr)
        {
            throw std::runtime_error("wide BC-tree construction failed");
        }

        std::uint64_t block_count = 0;
        std::uint64_t block_nodes = 0;
        std::uint64_t block_edges = 0;
        std::uint64_t cut_count = 0;
        WideBlocks result;
        result.tree.reset(raw);
        spqr_wide_bc_tree_get_sizes_u64(raw, &result.component_count, &block_count, &block_nodes,
                                        &block_edges, &cut_count);

        if (block_count == std::numeric_limits<std::uint64_t>::max())
        {
            throw std::overflow_error("too many BC-tree blocks");
        }
        result.node_offsets.resize(wide_bc_size(block_count + 1, "too many BC-tree blocks"));
        result.edge_offsets.resize(wide_bc_size(block_count + 1, "too many BC-tree blocks"));
        if (!spqr_wide_bc_tree_bulk_export_u64(raw, result.node_offsets.data(), nullptr,
                                               result.edge_offsets.data(), nullptr, nullptr))
        {
            throw std::runtime_error("cannot export wide BC-tree offsets");
        }
        result.derived_nodes = compact;
        if (!compact)
        {
            const std::uint64_t node_identity_prefix =
                spqr_wide_bc_tree_identity_node_prefix_u64(raw);
            if (node_identity_prefix > block_nodes)
            {
                throw std::runtime_error("invalid implicit BC-tree node range");
            }
            const std::uint32_t *node_low = nullptr;
            const std::uint8_t *node_high = nullptr;
            std::uint64_t stored_nodes = 0;
            if (spqr_wide_bc_tree_nodes_u40(raw, &node_low, &node_high, &stored_nodes))
            {
                if (stored_nodes != block_nodes - node_identity_prefix)
                {
                    throw std::runtime_error("invalid packed BC-tree node range");
                }
                result.nodes = {nullptr, node_low, node_high, block_nodes, node_identity_prefix};
            }
            else
            {
                const std::uint64_t *node_values = spqr_wide_bc_tree_nodes_u64(raw, &stored_nodes);
                if (stored_nodes != block_nodes - node_identity_prefix)
                {
                    throw std::runtime_error("invalid BC-tree node range");
                }
                result.nodes = {node_values, nullptr, nullptr, block_nodes, node_identity_prefix};
            }
        }
        const std::uint64_t edge_identity_prefix = spqr_wide_bc_tree_identity_edge_prefix_u64(raw);
        if (edge_identity_prefix > block_edges)
        {
            throw std::runtime_error("invalid implicit BC-tree edge range");
        }
        const std::uint32_t *edge_low = nullptr;
        const std::uint8_t *edge_high = nullptr;
        std::uint64_t stored_edges = 0;
        if (spqr_wide_bc_tree_edges_u40(raw, &edge_low, &edge_high, &stored_edges))
        {
            if (stored_edges != block_edges - edge_identity_prefix)
            {
                throw std::runtime_error("invalid packed BC-tree edge range");
            }
            result.edges = {nullptr, edge_low, edge_high, block_edges, edge_identity_prefix};
        }
        else
        {
            const std::uint64_t *edge_values = spqr_wide_bc_tree_edges_u64(raw, &stored_edges);
            if (stored_edges != block_edges - edge_identity_prefix)
            {
                throw std::runtime_error("invalid BC-tree edge range");
            }
            result.edges = {edge_values, nullptr, nullptr, block_edges, edge_identity_prefix};
        }
        result.cut_vertices = {spqr_wide_bc_tree_cut_vertices_u64(raw, &cut_count), nullptr,
                               nullptr, cut_count, 0};
        return result;
    }

    inline WideBlocks build_wide_blocks(std::uint64_t node_count, const std::uint32_t *source_low,
                                        const std::uint8_t *source_high,
                                        const std::uint32_t *target_low,
                                        const std::uint8_t *target_high, std::uint64_t edge_count,
                                        bool compact = false)
    {
        SpqrWideBCTreeFFI *raw =
            compact ? spqr_wide_bc_tree_from_packed_arrays_compact_u40(
                          node_count, source_low, source_high, target_low, target_high, edge_count)
                    : spqr_wide_bc_tree_from_packed_arrays_u40(node_count, source_low, source_high,
                                                               target_low, target_high, edge_count);
        return take_wide_blocks(raw, compact);
    }

    inline WideBlocks build_wide_blocks(std::uint64_t node_count, const std::uint64_t *sources,
                                        const std::uint64_t *targets, std::uint64_t edge_count)
    {
        return take_wide_blocks(
            spqr_wide_bc_tree_from_arrays_u64(node_count, sources, targets, edge_count), false);
    }

    inline WideBlocks
    build_wide_cyclic_blocks(std::uint64_t node_count, const std::uint32_t *source_low,
                             const std::uint8_t *source_high, const std::uint32_t *target_low,
                             const std::uint8_t *target_high, std::uint64_t edge_count)
    {
        return take_wide_blocks(
            spqr_wide_bc_tree_from_packed_arrays_cyclic_compact_u40(
                node_count, source_low, source_high, target_low, target_high, edge_count),
            true);
    }

    inline WideBlocks build_wide_cyclic_blocks(std::uint64_t node_count,
                                               const std::uint64_t *sources,
                                               const std::uint64_t *targets,
                                               std::uint64_t edge_count)
    {
        return take_wide_blocks(
            spqr_wide_bc_tree_from_arrays_cyclic_u64(node_count, sources, targets, edge_count),
            false);
    }

    inline WideBlocks
    build_wide_ordered_blocks(std::uint64_t node_count, const std::uint32_t *source_low,
                              const std::uint8_t *source_high, const std::uint32_t *target_low,
                              const std::uint8_t *target_high, std::uint64_t edge_count)
    {
        return take_wide_blocks(
            spqr_wide_bc_tree_from_packed_arrays_ordered_u40(node_count, source_low, source_high,
                                                             target_low, target_high, edge_count),
            false);
    }

    inline WideBlocks build_wide_ordered_blocks(std::uint64_t node_count,
                                                const std::uint64_t *sources,
                                                const std::uint64_t *targets,
                                                std::uint64_t edge_count)
    {
        return take_wide_blocks(
            spqr_wide_bc_tree_from_arrays_ordered_u64(node_count, sources, targets, edge_count),
            false);
    }

}

// Finds weak superbubbles with SPQR trees, for blocks whose local ids need more than 32 bits
namespace wide_weak_superbubbles
{

    class DegreeTable
    {
      public:
        explicit DegreeTable(std::size_t nodes);

        void add(std::uint64_t node);
        std::uint64_t get(std::uint64_t node) const;

      private:
        std::vector<std::uint8_t> values_;
        std::unordered_map<std::uint64_t, std::uint64_t> overflow_;
    };

    struct Input
    {
        std::uint64_t node_count = 0;
        const gfa_wide::PackedEdgeIndices *source = nullptr;
        const gfa_wide::PackedEdgeIndices *target = nullptr;
        const spqr_index::WideArray *block_nodes = nullptr;
        std::uint64_t block_node_begin = 0;
        std::uint64_t block_node_end = 0;
        const spqr_index::WideArray *block_edges = nullptr;
        std::uint64_t block_edge_begin = 0;
        std::uint64_t block_edge_end = 0;
        const DegreeTable *global_in = nullptr;
        const DegreeTable *global_out = nullptr;

        std::uint64_t selected_node_count() const noexcept;
        std::uint64_t node_id(std::uint64_t position) const noexcept;
        std::uint64_t edge_count() const noexcept;
        std::uint64_t edge_id(std::uint64_t position) const noexcept;
        std::uint64_t source_at(std::uint64_t edge) const noexcept;
        std::uint64_t target_at(std::uint64_t edge) const noexcept;
    };

    struct Result
    {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> bubbles;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> risky;
    };

    Result solve(const Input &input);

}

// Finds superbubbles, ultrabubbles and snarls in graphs whose node ids need 64 bits.
namespace wide_bubbles
{

    enum class Mode
    {
        oriented_superbubbles,
        directed_superbubbles,
        bidirected_superbubbles,
        ultrabubbles,
        doubled_ultrabubbles,
    };

    struct Endpoint
    {
        std::uint64_t node = 0;
        bool plus = false;
    };

    using Bubble = std::pair<Endpoint, Endpoint>;

    struct Snarl
    {
        std::vector<Endpoint> endpoints;
        bool trivial = false;
    };

    struct Tree
    {
        Endpoint entrance;
        Endpoint exit;
        std::vector<Tree> children;

        Tree() = default;
        Tree(Endpoint first, Endpoint second) : entrance(first), exit(second) {}
        Tree(const Tree &other);
        Tree(Tree &&other) noexcept = default;
        Tree &operator=(Tree other);
        ~Tree();

        void swap(Tree &other) noexcept;
    };

    struct OrientedGraph
    {
        std::uint64_t original_node_count = 0;
        std::uint64_t node_count = 0;
        gfa_wide::PackedEdgeIndices source;
        gfa_wide::PackedEdgeIndices target;
        std::vector<std::uint64_t> original_nodes;
        std::vector<std::uint8_t> plus_direction;

        std::uint64_t edge_count() const noexcept { return source.size(); }
    };

    void canonicalize_ultrabubbles(std::vector<Bubble> &bubbles);
    Bubble canonicalize_ultrabubble(Bubble bubble);

    OrientedGraph orient_ultrabubble_graph(gfa_wide::Partition &partition, std::size_t component,
                                           std::size_t threads);

    void sort_oriented_edges(OrientedGraph &graph);

    std::vector<std::pair<std::uint64_t, std::uint64_t>> reject_closed_cyclic_candidates(
        const OrientedGraph &graph,
        std::vector<std::pair<std::uint64_t, std::uint64_t>> candidates);

    std::vector<Snarl> find_cut_snarls(gfa_wide::Partition &partition, std::size_t component,
                                       const std::vector<std::uint64_t> &cut_vertices,
                                       const std::vector<std::uint64_t> &bad_cut_vertices,
                                       std::size_t threads);

    std::vector<Bubble> find(gfa_wide::Partition &partition, std::size_t component, Mode mode,
                             bool include_trivial, std::size_t threads,
                             std::vector<Tree> *trees = nullptr);

    // Like find(), but keeps the input edges that the `all` mode needs later
    std::vector<Bubble> find_preserving_input(gfa_wide::Partition &partition, std::size_t component,
                                              bool include_trivial, std::size_t threads);

}
