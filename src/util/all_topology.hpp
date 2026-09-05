// Finds bubble types in the blocks of an index and records their ends.
// A two separation is a pair of nodes whose removal splits a block.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "util/spqr_partition_views.hpp"
#include "util/spqr_topology_types.hpp"
#include "util/haplobubble.hpp"
#include "util/spqr_bubbles.hpp"
#include "spqr64_index_reader.hpp"
#include "spqr_rust_wrapper.hpp"

// Types and helpers for the 2 separation pairs of an SPQR tree, grouped into factors
// (one clique row stands for many pairs).
namespace spqr_rust
{
    class SpqrTreeFlatView;
    struct TwinPoleValidationScratch;
}

namespace spqr_partition_index::spqr_view
{
    class BorrowedSpqrSkeleton;
}

namespace haplobubble
{

    struct CanonicalTwoSepKey
    {
        std::uint64_t lo = 0;
        std::uint64_t hi = 0;

        friend bool operator==(CanonicalTwoSepKey left, CanonicalTwoSepKey right) noexcept
        {
            return left.lo == right.lo && left.hi == right.hi;
        }

        friend bool operator!=(CanonicalTwoSepKey left, CanonicalTwoSepKey right) noexcept
        {
            return !(left == right);
        }

        friend bool operator<(CanonicalTwoSepKey left, CanonicalTwoSepKey right) noexcept
        {
            return left.lo < right.lo || (left.lo == right.lo && left.hi < right.hi);
        }
    };

    struct GenericSpqrEdge
    {
        std::uint32_t source = 0;
        std::uint32_t target = 0;
        std::uint32_t real_edge = 0;
        std::uint32_t virtual_id = 0;
        std::uint32_t twin_tree_node = 0;
        std::uint32_t twin_edge_index = 0;
    };

    using GenericSpqrEdgeAt = GenericSpqrEdge (*)(const void *state, std::uint64_t index);

    struct GenericSpqrTreeView
    {
        std::uint64_t tree_nodes = 0;
        std::uint32_t root = 0;
        const std::uint32_t *parents = nullptr;
        const std::uint32_t *skeleton_node_counts = nullptr;
        const std::uint32_t *skeleton_offsets = nullptr;
        const std::uint32_t *mapping_offsets = nullptr;
        const std::uint32_t *mappings = nullptr;
        std::uint64_t skeleton_edges = 0;
        std::uint64_t mapping_values = 0;
        const void *edge_state = nullptr;
        GenericSpqrEdgeAt edge_at = nullptr;
        const std::uint8_t *node_types = nullptr;
    };

    // All pointers are borrowed, so the tree and edge_state must outlive visit()
    GenericSpqrTreeView borrow_live_generic_spqr_tree(const spqr_rust::SpqrTreeFlatView &tree);

    // What one block needs to give the signed sides of its separation pairs
    // Only outputs that print sides use it
    struct TwoSepSideState
    {
        spqr_topology::SideTableView table{};
        const void *tree = nullptr;
        std::uint8_t (*node_type)(const void *tree, std::uint32_t node) = nullptr;
        // UINT32_MAX for the root
        std::uint32_t (*parent)(const void *tree, std::uint32_t node) = nullptr;
        bool valid() const noexcept
        {
            return table.valid() && node_type != nullptr && parent != nullptr;
        }
    };

    struct TwoSepNodeProjection
    {
        const void *state = nullptr;
        std::uint64_t block_nodes = 0;
        std::uint64_t raw_nodes = 0;
        std::uint64_t (*to_raw_global)(const void *state, std::uint32_t block_local) = nullptr;
        bool (*invalid_raw)(const void *state, std::uint64_t raw_global) = nullptr;
        // Optional side sign data, only read during the visit. Null when not needed
        const TwoSepSideState *sides = nullptr;
    };

    struct CanonicalTwoSepOccurrence
    {
        CanonicalTwoSepKey key{};
        std::uint64_t block = 0;
        std::uint32_t child_tree_node = 0;
        std::uint32_t parent_tree_node = 0;
        std::uint32_t child_edge_index = 0;
        std::uint32_t parent_edge_index = 0;
        // Bit set of the sign combinations seen for (lo, hi). 0 if no sides were given
        std::uint8_t two_sep_combos = 0;
    };

    // All inner separation pairs of one S skeleton, stored as one clique with sorted unique endpoints.
    // Exceptions are pairs left out completely (mask 0), given as positions in endpoints
    struct CanonicalTwoSepCliqueView
    {
        const std::uint64_t *endpoints = nullptr;
        std::uint64_t endpoint_count = 0;
        const spqr_topology::RawTopologyCliqueException *full_exclusions = nullptr;
        std::uint64_t full_exclusion_count = 0;
        std::uint64_t block = 0;
        std::uint32_t tree_node = 0;
        // Optional signed sides, one cycle port per endpoint (P, N or PN, the node side or sides on the cycle).
        // Pairs next to a P node take their sides from the tree edge instead
        const std::uint8_t *endpoint_ports = nullptr;
        const spqr_topology::RawTopologyCliqueException *side_exclusions = nullptr;
        std::uint64_t side_exclusion_count = 0;
    };

    class CanonicalTwoSepSink
    {
      public:
        virtual ~CanonicalTwoSepSink() = default;
        virtual void push(const CanonicalTwoSepOccurrence &occurrence) = 0;
        virtual void push_clique(const CanonicalTwoSepCliqueView &clique);
        // A receiver can also ask for the sides of each separation pair
        virtual bool wants_signed_endpoints() const noexcept { return false; }
        // Optional fast path for a triangle S leaf, used only by the compression stats.
        // Returns false, with nothing changed, if not supported
        virtual bool supports_native_s3() const noexcept { return false; }
        virtual bool try_push_native_s3(std::uint64_t, std::uint64_t, std::uint32_t, std::uint32_t)
        {
            return false;
        }
        // Same, with a recipe prepared at the first read. Returns false, with nothing emitted, if not supported
        virtual bool supports_compiled_s3() const noexcept { return false; }
        virtual bool try_push_compiled_s3(std::uint64_t, std::uint32_t, std::uint32_t)
        {
            return false;
        }
    };

    struct TwoSepInternalFactorCertificate
    {
        std::uint64_t s_nodes = 0;
        std::uint64_t p_nodes = 0;
        std::uint64_t r_nodes = 0;
        std::uint64_t p_pair_factors = 0;
        std::uint64_t s_clique_factors = 0;
        std::uint64_t s_clique_endpoints = 0;
        std::uint64_t s_clique_exception_count = 0;
        std::uint64_t s_clique_full_exclusion_count = 0;
    };

    class TwoSepInternalFactorScratch
    {
      public:
        TwoSepInternalFactorScratch() = default;
        TwoSepInternalFactorScratch(const TwoSepInternalFactorScratch &) = delete;
        TwoSepInternalFactorScratch &operator=(const TwoSepInternalFactorScratch &) = delete;
        TwoSepInternalFactorScratch(TwoSepInternalFactorScratch &&) noexcept = default;
        TwoSepInternalFactorScratch &operator=(TwoSepInternalFactorScratch &&) noexcept = default;

        std::uint64_t scratch_bytes() const noexcept;

      private:
        struct ProjectedEndpoint
        {
            std::uint64_t raw = 0;
            std::uint32_t local = 0;
        };

        std::vector<ProjectedEndpoint> projected_;
        std::vector<ProjectedEndpoint> projected_scratch_;
        std::vector<std::uint32_t> local_to_sorted_;
        std::vector<std::uint64_t> endpoints_;
        std::vector<spqr_topology::RawTopologyCliqueException> exclusions_;
        std::vector<spqr_topology::RawTopologyCliqueException> exclusion_scratch_;
        // Side sign data, only filled when the output needs sides
        std::vector<std::uint32_t> side_incident_;
        std::vector<std::uint8_t> side_edge_sides_;
        std::vector<std::uint8_t> ports_;
        std::vector<spqr_topology::RawTopologyCliqueException> side_exclusions_;

        friend TwoSepInternalFactorCertificate
        emit_internal_two_sep_factor(const GenericSpqrTreeView &, std::uint32_t,
                                     const TwoSepNodeProjection &, std::uint64_t,
                                     CanonicalTwoSepSink &, TwoSepInternalFactorScratch &);
        friend TwoSepInternalFactorCertificate
        emit_internal_two_sep_factor(std::uint8_t,
                                     const spqr_partition_index::spqr_view::BorrowedSpqrSkeleton &,
                                     std::uint32_t, const TwoSepNodeProjection &, std::uint64_t,
                                     CanonicalTwoSepSink &, TwoSepInternalFactorScratch &);
    };

    // S gives one clique factor, P gives one pole pair, R gives nothing. Never expands a clique
    TwoSepInternalFactorCertificate
    emit_internal_two_sep_factor(const GenericSpqrTreeView &tree, std::uint32_t tree_node,
                                 const TwoSepNodeProjection &projection, std::uint64_t block,
                                 CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &scratch);

    // Same, but for one skeleton at a time, without arrays sized for the whole block
    TwoSepInternalFactorCertificate emit_internal_two_sep_factor(
        std::uint8_t node_type,
        const spqr_partition_index::spqr_view::BorrowedSpqrSkeleton &skeleton,
        std::uint32_t tree_node, const TwoSepNodeProjection &projection, std::uint64_t block,
        CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &scratch);

    struct TwoSepBlockCertificate
    {
        std::uint64_t block = 0;
        std::uint64_t tree_nodes = 0;
        std::uint64_t expected_tree_edges = 0;
        std::uint64_t real_incidences = 0;
        std::uint64_t virtual_incidences = 0;
        std::uint64_t reciprocal_pairs = 0;
        std::uint64_t emitted_occurrences = 0;
        std::uint64_t s_nodes = 0;
        std::uint64_t p_nodes = 0;
        std::uint64_t r_nodes = 0;
        std::uint64_t p_pair_factors = 0;
        std::uint64_t s_clique_factors = 0;
        std::uint64_t s_clique_endpoints = 0;
        std::uint64_t s_clique_exception_count = 0;
        std::uint64_t s_clique_full_exclusion_count = 0;
    };

    class CanonicalTwoSepFactorView
    {
      public:
        static CanonicalTwoSepFactorView bind(GenericSpqrTreeView tree, std::uint64_t block);

        TwoSepBlockCertificate visit(const TwoSepNodeProjection &projection,
                                     CanonicalTwoSepSink &sink) const;
        TwoSepBlockCertificate visit(const TwoSepNodeProjection &projection,
                                     CanonicalTwoSepSink &sink,
                                     spqr_rust::TwinPoleValidationScratch &scratch) const;
        TwoSepBlockCertificate visit(const TwoSepNodeProjection &projection,
                                     CanonicalTwoSepSink &sink,
                                     spqr_rust::TwinPoleValidationScratch &twin_scratch,
                                     TwoSepInternalFactorScratch &internal_scratch) const;

      private:
        GenericSpqrTreeView tree_{};
        std::uint64_t block_ = 0;
    };

    // Finds the 2 separation pairs, grouped into factors, in a saved partitioned index
    // without copying the tree.

    // Nothing is copied, so the mapped data must stay alive until visit() returns
    struct OuterProjectionStorage
    {
        const spqr_partition_index::topology_view::MappedTopologyView *topology = nullptr;
        spqr_partition_index::topology_view::TopologyBlockRecord block{};
        const std::uint32_t *block_nodes = nullptr;
        std::uint64_t block_node_values = 0;
        const spqr_partition_index::topology_view::TopologyNodeRecord *nodes = nullptr;
        std::uint64_t topology_nodes = 0;
        std::uint64_t raw_nodes = 0;
    };

    // Reads from the mapped file without copying. Keep it mapped until visit() ends
    GenericSpqrTreeView
    borrow_mapped_generic_spqr_tree(const spqr_partition_index::spqr_view::SpqrBlockView &block);

    // Borrows the already checked tree columns, and nothing is copied
    GenericSpqrTreeView
    borrow_generic_spqr_tree(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree);

    TwoSepNodeProjection make_outer_raw_projection(
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        std::uint64_t raw_nodes, OuterProjectionStorage &storage);

}

// Finds every bubble type on an .spqri index split into parts, in one pass
namespace haplobubble::spqr_topology
{

    class SnarlWorkspace;

    // Faster snarl solver. Returns false before any output if it cannot handle the block.
    // The caller keeps the workspace. Do not store it or share it between threads
    using MacroSnarlRunner =
        bool (*)(const spqr_partition_index::spqr_view::BorrowedSpqrTree &,
                 const spqr_partition_index::topology_view::MappedTopologyView &,
                 const spqr_partition_index::topology_view::TopologyBlockRecord &, SnarlWorkspace &,
                 std::uint32_t, RawTopologySink &);

    // holds only scratch and no copied data, so use one per worker and never share it
    inline constexpr std::uint32_t owned_raw_topology_runner_version = 1u;

    struct OwnedRawComponentCertificate
    {
        std::uint32_t runner_version = owned_raw_topology_runner_version;
        std::uint32_t reserved = 0u;
        std::uint64_t global_component = 0u;
        SpqrTopologyCertificate cut{};
    };

    struct OwnedRawBlockCertificate
    {
        std::uint32_t runner_version = owned_raw_topology_runner_version;
        std::uint8_t tree_backed = 0u;
        std::uint8_t reserved[3]{};
        std::uint64_t global_block = 0u;
        TwoSepBlockCertificate two_sep{};
        SpqrTopologyCertificate traversal{};
        SpqrTopologyCertificate non_tree{};
        std::uint64_t accepted_ultrabubble_events = 0u;
    };

    // One output per thread when one block is split across threads (experimental)
    struct IntraRawOutputs
    {
        std::vector<RawTopologySink *> snarls;
        std::vector<RawTopologySink *> ultrabubbles;
        std::vector<SignedRawUltrabubbleSink *> signed_ultrabubbles;
        // Optional extra output for separation pairs, counted in the thread budget.
        // With one thread the main output is used
        CanonicalTwoSepSink *two_sep_factors = nullptr;
    };

    class OwnedRawTopologyWorkspace
    {
      public:
        OwnedRawTopologyWorkspace();
        ~OwnedRawTopologyWorkspace();

        OwnedRawTopologyWorkspace(const OwnedRawTopologyWorkspace &) = delete;
        OwnedRawTopologyWorkspace &operator=(const OwnedRawTopologyWorkspace &) = delete;
        OwnedRawTopologyWorkspace(OwnedRawTopologyWorkspace &&) noexcept;
        OwnedRawTopologyWorkspace &operator=(OwnedRawTopologyWorkspace &&) noexcept;

        std::uint64_t scratch_bytes() const noexcept;

        // Table of endpoint sides kept from the last block, for the minimality step with signed endpoints.
        // Invalid if this block has none. The minimality step frees it
        SideTableView minimum_side_table(std::uint64_t block,
                                         std::uint64_t tree_nodes) const noexcept;
        void release_minimum_side_table() noexcept;

        void share_shard_cache_from(
            OwnedRawTopologyWorkspace &owner,
            const spqr_partition_index::topology_view::MappedTopologyView &topology);

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;

        friend OwnedRawComponentCertificate emit_owned_cut_snarl_component(
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyComponentRecord &, std::uint64_t,
            OwnedRawTopologyWorkspace &, RawTopologySink &);
        friend OwnedRawBlockCertificate run_owned_combined_raw_block(
            const spqr_partition_index::spqr_view::BorrowedSpqrTree *,
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyBlockRecord &, std::uint64_t,
            std::uint64_t, OwnedRawTopologyWorkspace &, CanonicalTwoSepSink &, RawTopologySink &,
            SignedRawUltrabubbleSink *);
        friend OwnedRawBlockCertificate run_owned_parallel_raw_block(
            const spqr_partition_index::spqr_view::BorrowedSpqrTree *,
            const spqr_partition_index::topology_view::MappedTopologyView &,
            const spqr_partition_index::topology_view::TopologyBlockRecord &, std::uint64_t,
            std::uint64_t, OwnedRawTopologyWorkspace &, CanonicalTwoSepSink &, RawTopologySink &,
            RawTopologySink &, SignedRawUltrabubbleSink *, const IntraRawOutputs *, bool,
            MacroSnarlRunner);
    };

    // Writes the cut snarls once per component, since they don't depend
    // on how the SPQR tree is rooted
    OwnedRawComponentCertificate emit_owned_cut_snarl_component(
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyComponentRecord &component,
        std::uint64_t global_component, OwnedRawTopologyWorkspace &workspace,
        RawTopologySink &output);

    // Finds separation pairs, snarls and ultrabubbles of one block in one postorder and one preorder pass
    // tree may be null only for trivial blocks. The inputs must stay alive during the call
    OwnedRawBlockCertificate run_owned_combined_raw_block(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree *tree,
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        std::uint64_t raw_node_count, std::uint64_t global_block,
        OwnedRawTopologyWorkspace &workspace, CanonicalTwoSepSink &two_sep_output,
        RawTopologySink &topology_output, SignedRawUltrabubbleSink *ultrabubble_output = nullptr);

    // Experimental. Runs the 2 separation, snarl and ultrabubble passes in parallel on one read only tree.
    // Compact trees are refused. With concurrent_policies=false all run on this thread
    OwnedRawBlockCertificate run_owned_parallel_raw_block(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree *tree,
        const spqr_partition_index::topology_view::MappedTopologyView &topology,
        const spqr_partition_index::topology_view::TopologyBlockRecord &block,
        std::uint64_t raw_node_count, std::uint64_t global_block,
        OwnedRawTopologyWorkspace &workspace, CanonicalTwoSepSink &two_sep_output,
        RawTopologySink &snarl_output, RawTopologySink &ultrabubble_topology_output,
        SignedRawUltrabubbleSink *ultrabubble_output = nullptr,
        const IntraRawOutputs *intra = nullptr, bool concurrent_policies = true,
        MacroSnarlRunner macro_snarl_runner = nullptr);

}

// Each sign gives the side of a node at one end of a bubble
namespace haplobubble::signed_endpoints
{

    // Zero means no sides. For a pair, the two low bits are the signs of the lower and higher
    // endpoint, 1 for minus. Stored in RawTopologyPair::reserved[0]
    inline constexpr std::uint8_t pair_code_flag = 0x80u;
    // Clique whose endpoints are signed node ids (id << 1 | minus), in increasing order
    inline constexpr std::uint8_t signed_raw_clique_flag = 0x40u;

    inline constexpr std::uint8_t pair_code(bool lo_minus, bool hi_minus) noexcept
    {
        return static_cast<std::uint8_t>(pair_code_flag | (lo_minus ? 1u : 0u) |
                                         (hi_minus ? 2u : 0u));
    }

    inline constexpr bool is_pair_code(std::uint8_t code) noexcept
    {
        return (code & 0xfcu) == pair_code_flag;
    }

    // q = 2 * first_minus + second_minus (++, +-, -+, --). A combo set is a 4 bit mask,
    // a combos byte has the present set in the low 4 bits and the nontrivial set in the high 4 bits
    inline constexpr std::uint8_t combo_bit(bool first_minus, bool second_minus) noexcept
    {
        return static_cast<std::uint8_t>(1u
                                         << ((first_minus ? 2u : 0u) + (second_minus ? 1u : 0u)));
    }

    inline constexpr std::uint8_t pair_code_combo(std::uint8_t code) noexcept
    {
        return combo_bit((code & 1u) != 0u, (code & 2u) != 0u);
    }

    inline constexpr std::uint8_t transpose_combo_set(std::uint8_t set) noexcept
    {
        return static_cast<std::uint8_t>((set & 0x9u) | ((set & 0x2u) << 1u) |
                                         ((set & 0x4u) >> 1u));
    }

    inline constexpr std::uint8_t transpose_combos(std::uint8_t combos) noexcept
    {
        return static_cast<std::uint8_t>(
            transpose_combo_set(combos & 15u) |
            (transpose_combo_set(static_cast<std::uint8_t>(combos >> 4u)) << 4u));
    }

    // Row sign byte. 0 prints '.' for both ends (should not happen), and 1 + q prints sign combination q
    // Rows have first < second, except directed superbubble rows, which are (source, sink)
    inline constexpr std::size_t row_slots = 5u; // codes 0..4

    inline constexpr std::uint8_t row_code(bool first_minus, bool second_minus) noexcept
    {
        return static_cast<std::uint8_t>(1u + (first_minus ? 2u : 0u) + (second_minus ? 1u : 0u));
    }

    inline constexpr std::uint8_t row_sides(std::uint8_t code) noexcept
    {
        return code & 7u;
    }
    inline constexpr bool valid_row_signs(std::uint8_t code) noexcept
    {
        return code <= 4u;
    }
    inline constexpr bool row_first_minus(std::uint8_t code) noexcept
    {
        return ((row_sides(code) - 1u) & 2u) != 0u;
    }
    inline constexpr bool row_second_minus(std::uint8_t code) noexcept
    {
        return ((row_sides(code) - 1u) & 1u) != 0u;
    }

    // a 2 separation {u, v} splits a block's edges into parts, and each part meets u and v
    // on some sides. Every (side of u, side of v) pair over the parts is one row
    inline constexpr std::uint8_t side_plus = 1u;
    inline constexpr std::uint8_t side_minus = 2u;

    inline constexpr std::uint8_t cross_sides(std::uint8_t first, std::uint8_t second) noexcept
    {
        return static_cast<std::uint8_t>(
            ((first & side_plus)
                 ? (((second & side_plus) ? 1u : 0u) | ((second & side_minus) ? 2u : 0u))
                 : 0u) |
            ((first & side_minus)
                 ? (((second & side_plus) ? 4u : 0u) | ((second & side_minus) ? 8u : 0u))
                 : 0u));
    }

    inline constexpr std::uint8_t first_sides_of(std::uint8_t combos) noexcept
    {
        return static_cast<std::uint8_t>(((combos & 3u) ? side_plus : 0u) |
                                         ((combos & 12u) ? side_minus : 0u));
    }

    inline constexpr std::uint8_t second_sides_of(std::uint8_t combos) noexcept
    {
        return static_cast<std::uint8_t>(((combos & 5u) ? side_plus : 0u) |
                                         ((combos & 10u) ? side_minus : 0u));
    }

    // Port of x. Bits 0 and 1 hold its sides on the edge before x, bits 2 and 3 on the edge after
    // For a pair {a, b} that is not adjacent, the two parts are the two paths around the cycle
    inline constexpr std::uint8_t port(std::uint8_t previous, std::uint8_t next) noexcept
    {
        return static_cast<std::uint8_t>((previous & 3u) | ((next & 3u) << 2u));
    }

    inline constexpr std::uint8_t port_combos(std::uint8_t first_port,
                                              std::uint8_t second_port) noexcept
    {
        return static_cast<std::uint8_t>(cross_sides(static_cast<std::uint8_t>(first_port >> 2u),
                                                     static_cast<std::uint8_t>(second_port & 3u)) |
                                         cross_sides(static_cast<std::uint8_t>(first_port & 3u),
                                                     static_cast<std::uint8_t>(second_port >> 2u)));
    }

    // Side table, one byte per tree node. Poles are the ends of the parent virtual edge,
    // and lo is the pole with the smaller local id.
    //   bits 0-3  sides below the node (lo, hi), for a P node the combo set of its child edges
    //   bits 4-7  sides outside the node (lo, hi), 0 for the root
    inline constexpr std::uint8_t table_sides(std::uint8_t lo, std::uint8_t hi) noexcept
    {
        return static_cast<std::uint8_t>((lo & 3u) | ((hi & 3u) << 2u));
    }

    // Pair flag bits 0-3 are the sign combos present, 4-7 the nontrivial snarl ones,
    // and 8-11 the separation pair ones
    inline constexpr unsigned pair_two_sep_shift = 8u;
    inline constexpr std::uint16_t pair_flags_mask = 0x0fffu;

    // Separation pair results store their side combinations in the top bits
    // of the id, so ids must be < 2^60
    inline constexpr unsigned raw_side_shift = 60u;
    inline constexpr std::uint64_t raw_value_mask = (std::uint64_t{1} << raw_side_shift) - 1u;

    // For signed queries, sides are read only for the chosen minimum pairs, from the block side table
    inline std::atomic<unsigned> g_query64_minimum_side_scopes{0u};
    inline std::atomic<unsigned> g_narrow_minimum_side_scopes{0u};

    inline bool query64_minimum_sides() noexcept
    {
        return g_query64_minimum_side_scopes.load(std::memory_order_acquire) != 0u;
    }

    inline bool narrow_minimum_sides() noexcept
    {
        return g_narrow_minimum_side_scopes.load(std::memory_order_acquire) != 0u;
    }

    // Set when a collector gave the sign choices stored in the low 4 bits
    inline constexpr std::uint8_t minimum_combos_present = 0x10u;

    struct Counters
    {
        std::atomic<std::uint64_t> same_raw_pairs{
            0}; // Pairs made of the two sides of the same node, which are dropped
        std::atomic<std::uint64_t> clique_double_sided{
            0}; // endpoints seen with both signs in one clique
        std::atomic<std::uint64_t> unsigned_snarl_facts{
            0}; // ultrabubble and superbubble pairs whose bits are stored in relations
        std::atomic<std::uint64_t> sideless_two_sep_facts{0}; // separation pairs sent without sides
        std::atomic<std::uint64_t> side_table_blocks{
            0}; // blocks that read the side table for separation pairs
        std::atomic<std::uint64_t> side_table_fallback_blocks{
            0}; // tables computed by the sides only DP
        // S node cycles of 4 or more vertices. Counts pairs next to a P node and pairs kept only for sides
        std::atomic<std::uint64_t> p_adjacent_cycle_pairs{0};
        std::atomic<std::uint64_t> side_only_exclusions{0};
    };

    inline Counters &counters() noexcept
    {
        static Counters value;
        return value;
    }

    inline void reset_counters() noexcept
    {
        auto &c = counters();
        c.same_raw_pairs.store(0u, std::memory_order_relaxed);
        c.clique_double_sided.store(0u, std::memory_order_relaxed);
        c.unsigned_snarl_facts.store(0u, std::memory_order_relaxed);
        c.sideless_two_sep_facts.store(0u, std::memory_order_relaxed);
        c.side_table_blocks.store(0u, std::memory_order_relaxed);
        c.side_table_fallback_blocks.store(0u, std::memory_order_relaxed);
        c.p_adjacent_cycle_pairs.store(0u, std::memory_order_relaxed);
        c.side_only_exclusions.store(0u, std::memory_order_relaxed);
    }

}

// Signed sides of 2 separations, shared by all code that finds them
namespace haplobubble::two_sep_sides
{

    namespace se = haplobubble::signed_endpoints;
    inline constexpr std::uint8_t node_type_p = 1u; // SPQR_NODE_TYPE_P
    inline constexpr std::uint32_t no_parent = std::numeric_limits<std::uint32_t>::max();

    inline const TwoSepSideState *active(const TwoSepNodeProjection &projection) noexcept
    {
        return projection.sides != nullptr && projection.sides->valid() ? projection.sides
                                                                        : nullptr;
    }

    inline std::uint8_t table_byte(const TwoSepSideState &s, std::uint32_t node)
    {
        if (node >= s.table.tree_nodes)
            throw std::out_of_range("signed 2sep side table node");
        return s.table.bytes[node];
    }

    inline bool is_p(const TwoSepSideState &s, std::uint32_t node)
    {
        return s.node_type(s.tree, node) == node_type_p;
    }

    // sides at pole x of the part below a non root node (past its parent edge)
    inline std::uint8_t down_sides(const TwoSepSideState &s, std::uint32_t node, std::uint32_t x,
                                   std::uint32_t y)
    {
        const std::uint8_t byte = table_byte(s, node);
        const bool lo = x < y;
        if (is_p(s, node))
        {
            const std::uint8_t combos = byte & 15u;
            return lo ? se::first_sides_of(combos) : se::second_sides_of(combos);
        }
        return lo ? static_cast<std::uint8_t>(byte & 3u)
                  : static_cast<std::uint8_t>((byte >> 2u) & 3u);
    }

    // Sides at pole x of the graph part outside a non root node
    inline std::uint8_t outside_sides(const TwoSepSideState &s, std::uint32_t node, std::uint32_t x,
                                      std::uint32_t y)
    {
        const std::uint8_t byte = table_byte(s, node);
        return x < y ? static_cast<std::uint8_t>((byte >> 4u) & 3u)
                     : static_cast<std::uint8_t>(byte >> 6u);
    }

    // (x, y) combinations at the poles of a P node, one part per edge
    inline std::uint8_t p_combos(const TwoSepSideState &s, std::uint32_t p, std::uint32_t x,
                                 std::uint32_t y)
    {
        const std::uint8_t byte = table_byte(s, p);
        const std::uint8_t combos = static_cast<std::uint8_t>(
            (byte & 15u) | se::cross_sides((byte >> 4u) & 3u, byte >> 6u));
        return x < y ? combos : se::transpose_combo_set(combos);
    }

    // Sign combinations (x, y) for the tree arc from child to parent
    // At a P node it uses the P parts, else the part below the child and the rest
    inline std::uint8_t arc_combos(const TwoSepSideState &s, std::uint32_t child,
                                   std::uint32_t parent, std::uint32_t x, std::uint32_t y)
    {
        if (is_p(s, child))
            return p_combos(s, child, x, y);
        if (is_p(s, parent))
            return p_combos(s, parent, x, y);
        const std::uint8_t byte = table_byte(s, child);
        const std::uint8_t combos =
            static_cast<std::uint8_t>(se::cross_sides(byte & 3u, (byte >> 2u) & 3u) |
                                      se::cross_sides((byte >> 4u) & 3u, byte >> 6u));
        return x < y ? combos : se::transpose_combo_set(combos);
    }

    // Combinations in node id order (lo, hi)
    inline std::uint8_t raw_order(std::uint8_t combos_xy, std::uint64_t raw_x,
                                  std::uint64_t raw_y) noexcept
    {
        return raw_x < raw_y ? combos_xy : se::transpose_combo_set(combos_xy);
    }

    struct SideEdge
    {
        std::uint32_t source = 0; // skeleton local
        std::uint32_t target = 0;
        bool real = false;
        std::uint64_t real_edge = 0; // block input edge
        std::uint32_t twin = 0;      // tree node of a virtual edge
    };

    // Sides each vertex uses on one S cycle, by sorted endpoint, and the pairs next to a P node
    // whose sides come only from the tree edge (always the case in a triangle)
    template <class EdgeAt, class BlockOf, class SortedOf>
    void s_cycle_sides(const TwoSepSideState &s, std::uint32_t s_node, std::uint32_t count,
                       const EdgeAt &edge_at, const BlockOf &block_of, const SortedOf &sorted_of,
                       std::vector<std::uint32_t> &incident, std::vector<std::uint8_t> &edge_sides,
                       std::vector<std::uint8_t> &ports,
                       std::vector<spqr_topology::RawTopologyCliqueException> &exclusions)
    {
        constexpr std::uint32_t none = std::numeric_limits<std::uint32_t>::max();
        if (count < 3u)
            throw std::runtime_error("signed sides: S cycle has fewer than three edges");
        const std::uint32_t parent = s.parent(s.tree, s_node);
        // incident has [0,2n) two edges per vertex, then [2n,4n) two ends per edge
        incident.assign(4u * static_cast<std::size_t>(count), none);
        std::uint32_t *const ends = incident.data() + 2u * static_cast<std::size_t>(count);
        edge_sides.assign(2u * static_cast<std::size_t>(count), 0u);
        ports.assign(count, 0u);
        exclusions.clear();
        for (std::uint32_t i = 0; i != count; ++i)
        {
            const SideEdge e = edge_at(i);
            if (e.source >= count || e.target >= count || e.source == e.target)
                throw std::runtime_error("signed sides: S cycle edge endpoint");
            for (const std::uint32_t end : {e.source, e.target})
            {
                auto *slot = &incident[2u * static_cast<std::size_t>(end)];
                if (slot[0] == none)
                    slot[0] = i;
                else if (slot[1] == none)
                    slot[1] = i;
                else
                    throw std::runtime_error("signed sides: S skeleton is not a cycle");
            }
            ends[2u * i] = e.source;
            ends[2u * i + 1u] = e.target;
            const std::uint32_t x = block_of(e.source), y = block_of(e.target);
            if (e.real)
            {
                edge_sides[2u * i] = s.table.real_side(s.table.state, e.real_edge, x);
                edge_sides[2u * i + 1u] = s.table.real_side(s.table.state, e.real_edge, y);
            }
            else if (e.twin == parent)
            {
                edge_sides[2u * i] = outside_sides(s, s_node, x, y);
                edge_sides[2u * i + 1u] = outside_sides(s, s_node, y, x);
            }
            else
            {
                edge_sides[2u * i] = down_sides(s, e.twin, x, y);
                edge_sides[2u * i + 1u] = down_sides(s, e.twin, y, x);
            }
            if (!e.real && (count == 3u || is_p(s, e.twin)))
            {
                // for now, first_index is the edge id and second_index its twin node
                spqr_topology::RawTopologyCliqueException candidate;
                candidate.first_index = i;
                candidate.second_index = e.twin;
                exclusions.push_back(candidate);
            }
        }
        // walk the cycle once in one direction to get prev/next
        std::uint32_t vertex = 0u, previous = incident[0];
        for (std::uint32_t step = 0; step != count; ++step)
        {
            const auto *slot = &incident[2u * static_cast<std::size_t>(vertex)];
            if (slot[1] == none)
                throw std::runtime_error("signed sides: S cycle vertex degree");
            const std::uint32_t next = slot[0] == previous ? slot[1] : slot[0];
            const std::uint32_t previous_source = ends[2u * previous],
                                next_source = ends[2u * next];
            const std::uint8_t side_previous =
                edge_sides[2u * previous + (previous_source == vertex ? 0u : 1u)];
            const std::uint8_t side_next =
                edge_sides[2u * next + (next_source == vertex ? 0u : 1u)];
            ports[sorted_of(vertex)] = se::port(side_previous, side_next);
            vertex = next_source == vertex ? ends[2u * next + 1u] : next_source;
            previous = next;
        }
        if (vertex != 0u)
            throw std::runtime_error("signed sides: S skeleton is not one cycle");
        std::size_t kept = 0u;
        for (const auto &candidate : exclusions)
        {
            const auto edge = static_cast<std::size_t>(candidate.first_index);
            const std::uint32_t source = ends[2u * edge], target = ends[2u * edge + 1u];
            const auto a = sorted_of(source), b = sorted_of(target);
            if (count != 3u)
            {
                const std::uint8_t lumped = se::port_combos(ports[a], ports[b]);
                const std::uint8_t exact =
                    p_combos(s, static_cast<std::uint32_t>(candidate.second_index),
                             block_of(source), block_of(target));
                if ((lumped & static_cast<std::uint8_t>(~exact)) == 0u)
                    continue;
            }
            spqr_topology::RawTopologyCliqueException exclusion;
            exclusion.first_index = a < b ? a : b;
            exclusion.second_index = a < b ? b : a;
            exclusion.topology_mask_override = 0u;
            exclusions[kept++] = exclusion;
        }
        // Count only longer cycles. They are rare, so triangles skip the atomic
        if (count != 3u && !exclusions.empty())
        {
            se::counters().p_adjacent_cycle_pairs.fetch_add(exclusions.size(),
                                                            std::memory_order_relaxed);
            if (kept)
                se::counters().side_only_exclusions.fetch_add(kept, std::memory_order_relaxed);
        }
        exclusions.resize(kept);
        std::sort(exclusions.begin(), exclusions.end(),
                  [](const auto &a, const auto &b)
                  {
                      return a.first_index < b.first_index ||
                             (a.first_index == b.first_index && a.second_index < b.second_index);
                  });
        exclusions.erase(std::unique(exclusions.begin(), exclusions.end(),
                                     [](const auto &a, const auto &b) {
                                         return a.first_index == b.first_index &&
                                                a.second_index == b.second_index;
                                     }),
                         exclusions.end());
    }

}

// Used only by queries. Never include it in code that writes an index
namespace haplobubble::query64
{
    namespace storage = spqr_partition_index::query64;
    inline constexpr std::uint64_t no_edge = UINT64_MAX;
    inline constexpr std::uint32_t no_id = UINT32_MAX;

    // Local and tree ids are u32, edge ids and offsets are u64. UINT32_MAX is a valid id
    struct GenericSpqrEdge
    {
        std::uint32_t source = 0, target = 0;
        std::uint64_t real_edge = no_edge, virtual_id = no_edge;
        std::uint32_t twin_tree_node = no_id, twin_edge_index = no_id;
    };
    using GenericSpqrEdgeAt = GenericSpqrEdge (*)(const void *, std::uint64_t);
    struct GenericSpqrTreeView
    {
        std::uint64_t tree_nodes = 0;
        std::uint32_t root = no_id;
        const std::uint32_t *parents = nullptr;
        const std::uint32_t *skeleton_node_counts = nullptr;
        storage::OffsetColumn skeleton_offsets{}, mapping_offsets{};
        const std::uint32_t *mappings = nullptr;
        std::uint64_t skeleton_edges = 0, mapping_values = 0;
        const void *edge_state = nullptr;
        GenericSpqrEdgeAt edge_at = nullptr;
        const std::uint8_t *node_types = nullptr;
        // Set when the tree is stored compressed or mapped with 64 bit ids. Plain arrays are read directly
        std::shared_ptr<storage::TreeReader> logical_tree;
    };
    // Inputs must already be checked and stay alive and unchanged. No array is rebuilt
    GenericSpqrTreeView borrow_owned_generic_spqr_tree(const storage::Tree &);
    GenericSpqrTreeView borrow_narrow_generic_spqr_tree(const haplobubble::GenericSpqrTreeView &);
    GenericSpqrTreeView borrow_compact_generic_spqr_tree(const storage::TreeReader &);
    GenericSpqrTreeView borrow_owned_generic_spqr_tree(storage::Tree &&) = delete;
    GenericSpqrTreeView
    borrow_narrow_generic_spqr_tree(haplobubble::GenericSpqrTreeView &&) = delete;

    struct TwoSepInternalFactorScratch
    {
        struct ProjectedEndpoint
        {
            std::uint64_t raw = 0;
            std::uint32_t local = 0;
        };
        std::vector<ProjectedEndpoint> projected_, projected_scratch_;
        std::vector<std::uint32_t> local_to_sorted_;
        std::vector<std::uint64_t> endpoints_;
        std::vector<spqr_topology::RawTopologyCliqueException> exclusions_, exclusion_scratch_;
        // Only used when the caller asks for the side of each end node
        std::vector<std::uint32_t> side_incident_;
        std::vector<std::uint8_t> side_edge_sides_, ports_;
        std::vector<spqr_topology::RawTopologyCliqueException> side_exclusions_;
    };

    TwoSepInternalFactorCertificate
    emit_internal_two_sep_factor(const GenericSpqrTreeView &, std::uint32_t,
                                 const TwoSepNodeProjection &, std::uint64_t, CanonicalTwoSepSink &,
                                 TwoSepInternalFactorScratch &);

    // 64 bit version of forEachTreeEdgeTwinPolesFromAccessor, with the same 3 pass order
    using TreeEdgeTwinPoles = spqr_rust::SpqrTreeFlatView::TreeEdgeTwinPoles;
    using TwinPoleTraversalCertificate = spqr_rust::SpqrTreeFlatView::TwinPoleTraversalCertificate;
    TwinPoleTraversalCertificate
    visit_tree_edge_twin_poles(const GenericSpqrTreeView &, spqr_rust::TwinPoleValidationScratch &,
                               const std::function<void(const TreeEdgeTwinPoles &)> &validate,
                               const std::function<void(const TreeEdgeTwinPoles &)> &emit);

    class CanonicalTwoSepFactorView
    {
      public:
        static CanonicalTwoSepFactorView bind(GenericSpqrTreeView, std::uint64_t);
        TwoSepBlockCertificate visit(const TwoSepNodeProjection &, CanonicalTwoSepSink &) const;
        TwoSepBlockCertificate visit(const TwoSepNodeProjection &, CanonicalTwoSepSink &,
                                     spqr_rust::TwinPoleValidationScratch &,
                                     TwoSepInternalFactorScratch &) const;

      private:
        GenericSpqrTreeView tree_{};
        std::uint64_t block_ = 0;
    };
}
