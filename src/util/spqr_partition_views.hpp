// Reads the parts of a .spqri file in place with mmap, without copying them into memory. This keeps memory low on
// big graphs, because a query reads only the parts it needs. There are views for the node names, the topology, the
// SPQR trees, the graph with both orientations of each node and the compressed SPQR trees, and a walk that visits a
// tree from a chosen root.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iosfwd>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"
#include "sp_compress.h"
#include "util/spqr_topology_types.hpp"

// Node names of the whole graph, and graph components too big for 32 bit ids, as stored in a split index.
namespace spqr_partition_index
{

    inline constexpr SectionType global_node_names_section_type = {'G', 'L', 'O', 'B',
                                                                   'N', 'A', 'M', 'E'};
    inline constexpr SectionType residual_graph_edges_section_type = {'R', 'E', 'S', 'E',
                                                                      'D', 'G', 'E', 'S'};
    inline constexpr SectionType wide_graph_component_section_type = {'W', 'I', 'D', 'E',
                                                                      'C', 'O', 'M', 'P'};
    inline constexpr SectionType graph_profile_section_type = {'G', 'R', 'A', 'P',
                                                               'H', 'V', 'I', 'E'};
    inline constexpr SectionType oriented_shards_section_type = {'O', 'R', 'I', 'E',
                                                                 'N', 'T', 'E', 'D'};

    struct WideGraphComponent
    {
        std::uint64_t root = 0;
        std::uint64_t node_count = 0;
        bool identity_mapping = false;
        std::vector<std::uint64_t> local_to_global;
        gfa_wide::EdgeColumns edges;
        std::vector<std::uint64_t> cut_vertices;
    };

    struct GlobalNodeNames
    {
        gfa_wide::NodeNameMode mode = gfa_wide::NodeNameMode::stored;
        std::uint64_t count = 0;
        std::uint64_t numeric_base = 0;
        std::uint64_t trash_begin = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> offsets;
        std::vector<char> bytes;

        void validate() const;
        std::string get(std::uint64_t node) const;
        static GlobalNodeNames read(std::istream &in);
        static GlobalNodeNames read(std::istream &in, std::uint64_t size);
    };

    void write_global_node_names(std::ostream &out, const gfa_wide::Graph &graph);
    // When the global node count is known and ids fit, use the smaller id format
    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::uint64_t *cut_vertices, std::uint64_t cut_count,
                                    std::uint64_t global_node_count = 0);
    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::vector<std::uint64_t> &cut_vertices,
                                    std::uint64_t global_node_count = 0);
    WideGraphComponent read_wide_graph_component(std::istream &in, std::uint64_t size,
                                                 std::uint64_t global_nodes);

}

// Reads a mapped SPQR tree section in place. Keep the bytes alive while it is used
namespace spqr_partition_index::split_view
{
    class SplitViewStreamWriter;
}

namespace spqr_partition_index::spqr_view
{

    // format versions live in the headers and not in the 8 byte section name
    inline constexpr SectionType spqr_view_section_type = {'S', 'P', 'Q', 'R', 'V', 'I', 'E', 'W'};
    inline constexpr SectionType topology_section_type = {'T', 'O', 'P', 'O', 'L', 'O', 'G', 'Y'};

    inline constexpr std::array<char, 8> magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'V', 'W'};
    inline constexpr std::uint32_t legacy_format_version = 1;
    inline constexpr std::uint32_t snapshot_format_version = 2;
    inline constexpr std::uint32_t external_catalog_format_version = 3;
    inline constexpr std::uint32_t packed_format_version = 4;
    inline constexpr std::uint32_t navigation_format_version = 5;
    inline constexpr std::uint32_t membership_format_version = 6;
    inline constexpr std::uint32_t implicit_sp_format_version = 7;
    inline constexpr std::uint32_t microtree_format_version = 8;
    inline constexpr std::uint32_t current_format_version = microtree_format_version;

    struct SpqrViewFormatVersion
    {
        friend constexpr bool operator==(std::uint32_t lhs, SpqrViewFormatVersion) noexcept
        {
            return lhs >= legacy_format_version && lhs <= current_format_version;
        }

        friend constexpr bool operator!=(std::uint32_t lhs, SpqrViewFormatVersion rhs) noexcept
        {
            return !(lhs == rhs);
        }

        friend constexpr bool operator==(SpqrViewFormatVersion lhs, std::uint32_t rhs) noexcept
        {
            return rhs == lhs;
        }

        friend constexpr bool operator!=(SpqrViewFormatVersion lhs, std::uint32_t rhs) noexcept
        {
            return !(lhs == rhs);
        }
    };

    // Readers compare the stored format version against this. Versions 1 and 2 are accepted
    inline constexpr SpqrViewFormatVersion format_version{};
    inline constexpr std::uint32_t invalid_id = std::numeric_limits<std::uint32_t>::max();
    inline constexpr std::uint64_t invalid_u64 = std::numeric_limits<std::uint64_t>::max();

    inline constexpr std::uint64_t has_static_tree_flag = 1ull << 0;
    inline constexpr std::uint32_t external_input_endpoints_flag = 1u << 0;
    inline constexpr std::uint32_t external_input_edge_ids_flag = 1u << 1;
    inline constexpr std::uint32_t packed_sp_reduction_u31_flag = 1u << 2;
    inline constexpr std::uint32_t packed_core_spqr_edges_u31_flag = 1u << 3;
    inline constexpr std::uint32_t packed_sp_reduction_node_kind_bit_flag = 1u << 4;
    inline constexpr std::uint32_t packed_core_spqr_edges_u22_26_flag = 1u << 5;
    inline constexpr std::uint32_t packed_static_edges_u31_flag = 1u << 6;
    inline constexpr std::uint32_t implicit_sp_csr_flag = 1u << 7;
    inline constexpr std::uint32_t supported_block_flags =
        external_input_endpoints_flag | external_input_edge_ids_flag |
        packed_sp_reduction_u31_flag | packed_core_spqr_edges_u31_flag |
        packed_sp_reduction_node_kind_bit_flag | packed_core_spqr_edges_u22_26_flag |
        packed_static_edges_u31_flag | implicit_sp_csr_flag;

    // Offsets start at the header for the block list, or at the block's own data for its arrays
    struct SpqrViewArrayRefDisk
    {
        std::uint64_t offset = 0;
        std::uint64_t count = 0;
    };

    // Lets the tree data be mapped in place even when the enclosing file does not align it
    struct SpqrViewPreambleDisk
    {
        std::array<char, 8> magic{};
        std::uint32_t version = 0;
        std::uint32_t header_offset = 0;
    };

    enum class SpqrBlockArray : std::uint32_t
    {
        node_types = 0,
        node_parents,
        skeleton_node_counts,
        child_offsets,
        children,
        // skeleton edges, including virtual twins
        skeleton_offsets,
        skeleton_edges,
        mapping_offsets,
        mappings,
        skeleton_csr_ranges,
        skeleton_csr_offsets,
        skeleton_csr_incidences,
        // The SPQR tree node of each input edge. It comes last in each block's data
        edge_to_tree_node,
        // Stored series parallel reduction, same layout as SpCompressSnapshotView but without its header.
        // Node ids are local to the block. Child refs are tagged with SP_COMPRESS_TAG_BIT
        sp_reduction_nodes,
        sp_reduction_children,
        sp_reduction_core_edges,
        sp_reduction_core_nodes,
        sp_reduction_input_endpoints,
        sp_reduction_input_edge_ids,
        sp_reduction_core_node_inv,
        sp_reduction_stats,
        sp_reduction_core_tree_header,
        sp_reduction_core_tree_node_types,
        sp_reduction_core_tree_node_parents,
        sp_reduction_core_tree_child_offsets,
        sp_reduction_core_tree_children,
        sp_reduction_core_tree_skeleton_offsets,
        sp_reduction_core_tree_skeleton_edges,
        sp_reduction_core_tree_mapping_offsets,
        sp_reduction_core_tree_mappings,
        sp_reduction_core_tree_skeleton_node_counts,
        traversal_preorder,
        traversal_postorder,
        parent_edge,
        parent_twin_edge,
        // For each block vertex, the sorted ids of the S nodes that hold it
        s_membership_offsets,
        s_membership_nodes,
        microtree_slots,
        microtree_roots,
        microtree_preorder,
        microtree_postorder,
        count
    };

    inline constexpr std::size_t spqr_block_array_v1_count =
        static_cast<std::size_t>(SpqrBlockArray::edge_to_tree_node) + 1u;
    inline constexpr std::size_t spqr_block_array_count =
        static_cast<std::size_t>(SpqrBlockArray::count);
    inline constexpr std::size_t spqr_block_array_v6_count =
        static_cast<std::size_t>(SpqrBlockArray::microtree_slots);
    inline constexpr std::size_t spqr_block_array_v5_count =
        static_cast<std::size_t>(SpqrBlockArray::s_membership_offsets);
    inline constexpr std::size_t spqr_block_array_v2_count =
        static_cast<std::size_t>(SpqrBlockArray::traversal_preorder);

    struct alignas(8) SpqrViewHeaderDisk
    {
        std::array<char, 8> magic{};
        std::uint32_t version = 0;
        std::uint32_t header_bytes = 0;
        std::uint64_t total_bytes = 0;
        std::uint64_t shard_index = 0;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t tree_block_count = 0;
        std::uint64_t flags = 0;
        SpqrViewArrayRefDisk block_catalog{};
    };

    // Sorted by block. Offsets count from the header. Empty blocks have blob_size 0
    struct alignas(8) SpqrTreeBlockRecord
    {
        std::uint32_t block = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t blob_offset = 0;
        std::uint64_t blob_size = 0;
    };

    // Sits at the start of each non empty block's data. Offsets count from here
    struct alignas(8) SpqrTreeBlockBlobHeaderDisk
    {
        std::uint32_t root = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t tree_node_count = 0;
        std::uint64_t input_edge_count = 0;
        std::array<SpqrViewArrayRefDisk, spqr_block_array_v1_count> arrays{};
    };

    // Version 2 only adds fields to the block header. The version 1 part is the same, so old files still load
    struct alignas(8) SpqrTreeBlockBlobHeaderV2Disk
    {
        std::uint32_t root = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t tree_node_count = 0;
        std::uint64_t input_edge_count = 0;
        std::array<SpqrViewArrayRefDisk, spqr_block_array_v2_count> arrays{};
    };

    // Format version 5 adds DFS orders and parent edge indices
    struct alignas(8) SpqrTreeBlockBlobHeaderV5Disk
    {
        std::uint32_t root = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t tree_node_count = 0;
        std::uint64_t input_edge_count = 0;
        std::array<SpqrViewArrayRefDisk, spqr_block_array_v5_count> arrays{};
    };

    struct alignas(8) SpqrTreeBlockBlobHeaderV6Disk
    {
        std::uint32_t root = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t tree_node_count = 0;
        std::uint64_t input_edge_count = 0;
        std::array<SpqrViewArrayRefDisk, spqr_block_array_v6_count> arrays{};
    };
    struct alignas(8) SpqrTreeBlockBlobHeaderV8Disk
    {
        std::uint32_t root = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t tree_node_count = 0;
        std::uint64_t input_edge_count = 0;
        std::array<SpqrViewArrayRefDisk, spqr_block_array_count> arrays{};
    };
    static_assert(sizeof(SpqrTreeBlockBlobHeaderV8Disk) == 680u);
    static_assert(sizeof(SpqrTreeBlockBlobHeaderV5Disk) == 584u);
    static_assert(sizeof(SpqrTreeBlockBlobHeaderV6Disk) == 616u);

    // virtual_id is only a label. An edge is virtual when it has no real edge
    // The twin edge index is local to the twin node's skeleton
    struct SpqrSkeletonEdgeRecord
    {
        std::uint32_t source = invalid_id;
        std::uint32_t target = invalid_id;
        std::uint32_t real_edge = invalid_id;
        std::uint32_t virtual_id = invalid_id;
        std::uint32_t twin_tree_node = invalid_id;
        std::uint32_t twin_edge_index = invalid_id;
    };

    // The packed id is a real edge id (bit 31 clear) or a twin tree node id (bit 31 set).
    // Ids must fit in 31 bits. Real edges leave the virtual id and aux unset
    struct PackedSpqrSkeletonEdgeRecord
    {
        std::uint32_t source = invalid_id;
        std::uint32_t target = invalid_id;
        std::uint32_t payload = invalid_id;
        std::uint32_t virtual_id = invalid_id;
        std::uint32_t aux = invalid_id;
    };

    inline SpqrSkeletonEdgeRecord
    decode_packed_skeleton_edge(const PackedSpqrSkeletonEdgeRecord &value) noexcept
    {
        const std::uint32_t virtual_mask = 0u - (value.payload >> 31u);
        return {value.source,
                value.target,
                value.payload | virtual_mask,
                value.virtual_id,
                (value.payload & 0x7fffffffu) | ~virtual_mask,
                value.aux};
    }

    // source, target and twin edge take 22 bits each, virtual_id 26, payload 32
    // All ones in a field shorter than 32 bits means invalid_id. The top 4 bits are zero
    struct PackedSpqrSkeletonEdge16Record
    {
        std::uint64_t low = 0;
        std::uint64_t high = 0;

        static constexpr std::uint32_t mask22 = (1u << 22) - 1u;
        static constexpr std::uint32_t mask26 = (1u << 26) - 1u;

        static PackedSpqrSkeletonEdge16Record encode(std::uint32_t source, std::uint32_t target,
                                                     std::uint32_t payload,
                                                     std::uint32_t virtual_id,
                                                     std::uint32_t aux) noexcept
        {
            const std::uint32_t v = virtual_id == invalid_id ? mask26 : virtual_id;
            const std::uint32_t a = aux == invalid_id ? mask22 : aux;
            return {static_cast<std::uint64_t>(source) |
                        (static_cast<std::uint64_t>(target) << 22u) |
                        (static_cast<std::uint64_t>(a & 0xfffffu) << 44u),
                    static_cast<std::uint64_t>(a >> 20u) | (static_cast<std::uint64_t>(v) << 2u) |
                        (static_cast<std::uint64_t>(payload) << 28u)};
        }
        std::uint32_t source() const noexcept { return static_cast<std::uint32_t>(low) & mask22; }
        std::uint32_t target() const noexcept
        {
            return static_cast<std::uint32_t>(low >> 22u) & mask22;
        }
        std::uint32_t payload() const noexcept { return static_cast<std::uint32_t>(high >> 28u); }
        std::uint32_t virtual_id() const noexcept
        {
            const std::uint32_t value = static_cast<std::uint32_t>(high >> 2u) & mask26;
            return value == mask26 ? invalid_id : value;
        }
        std::uint32_t aux() const noexcept
        {
            const std::uint32_t value = (static_cast<std::uint32_t>(low >> 44u) & 0xfffffu) |
                                        ((static_cast<std::uint32_t>(high) & 0x3u) << 20u);
            return value == mask22 ? invalid_id : value;
        }
        bool reserved_zero() const noexcept { return (high >> 60u) == 0u; }
    };
    static_assert(sizeof(PackedSpqrSkeletonEdge16Record) == 16,
                  "packed residual-core edge must remain 16 bytes");

    struct SpReductionNodeRecord
    {
        std::uint8_t kind = 0;
        std::array<std::uint8_t, 3> reserved{};
        std::uint32_t left = invalid_id;
        std::uint32_t right = invalid_id;
        std::uint64_t children_offset = 0;
        std::uint64_t children_count = 0;
    };

    struct SpReductionCoreEdgeRecord
    {
        std::uint32_t source = invalid_id;
        std::uint32_t target = invalid_id;
        std::uint64_t child = invalid_u64;
    };

    // Child references keep a tag in bit 31. Blocks too big for 31 bit ids use a wider record
    struct PackedSpReductionNodeRecord
    {
        std::uint8_t kind = 0;
        std::array<std::uint8_t, 3> reserved{};
        std::uint32_t left = invalid_id;
        std::uint32_t right = invalid_id;
        std::uint32_t children_offset = 0;
        std::uint32_t children_count = 0;
    };

    // Top bit of kind_left is set for parallel and clear for series. The low 31 bits are the left pole
    struct PackedSpReductionNode16Record
    {
        std::uint32_t kind_left = invalid_id;
        std::uint32_t right = invalid_id;
        std::uint32_t children_offset = 0;
        std::uint32_t children_count = 0;
    };
    static_assert(sizeof(PackedSpReductionNode16Record) == 16,
                  "packed SP-reduction node must remain 16 bytes");

    struct PackedSpReductionCoreEdgeRecord
    {
        std::uint32_t source = invalid_id;
        std::uint32_t target = invalid_id;
        std::uint32_t child = invalid_id;
    };

    struct SpReductionStatsRecord
    {
        std::uint32_t input_nodes = 0;
        std::uint32_t input_edges = 0;
        std::uint32_t core_nodes = 0;
        std::uint32_t core_edges_count = 0;
        std::uint32_t macro_count = 0;
        std::uint32_t macro_series = 0;
        std::uint32_t macro_parallel = 0;
        std::uint32_t series_reductions = 0;
        std::uint32_t parallel_reductions = 0;
        std::uint32_t iterations = 0;
        std::uint8_t fully_sp_reducible = 0;
        std::array<std::uint8_t, 3> reserved{};
    };

    struct SpReductionCoreTreeHeaderRecord
    {
        std::uint32_t root = invalid_id;
        std::uint32_t node_count = 0;
    };

    static_assert(sizeof(SpqrViewArrayRefDisk) == 16, "SPQRVIEW array references must be stable");
    static_assert(sizeof(SpqrViewPreambleDisk) == 16, "SPQRVIEW preamble must be stable");
    static_assert(sizeof(SpqrViewHeaderDisk) == 80, "SPQRVIEW header must be stable");
    static_assert(sizeof(SpqrTreeBlockRecord) == 24,
                  "SPQRVIEW block-catalogue records must be stable");
    static_assert(sizeof(SpqrTreeBlockBlobHeaderDisk) == 232,
                  "SPQRVIEW block-blob headers must be stable");
    static_assert(sizeof(SpqrTreeBlockBlobHeaderV2Disk) == 520,
                  "SPQRVIEW v2 block-blob headers must be stable");
    static_assert(sizeof(SpqrSkeletonEdgeRecord) == 24,
                  "SPQRVIEW skeleton-edge records must be stable");
    static_assert(sizeof(PackedSpqrSkeletonEdgeRecord) == 20,
                  "SPQRVIEW packed skeleton-edge records must be stable");
    static_assert(sizeof(SpReductionNodeRecord) == 32,
                  "SPQRVIEW compression-node records must be stable");
    static_assert(sizeof(SpReductionCoreEdgeRecord) == 16,
                  "SPQRVIEW compression-core-edge records must be stable");
    static_assert(sizeof(PackedSpReductionNodeRecord) == 20,
                  "SPQRVIEW packed compression-node records must be stable");
    static_assert(sizeof(PackedSpReductionCoreEdgeRecord) == 12,
                  "SPQRVIEW packed compression-core-edge records must be stable");
    static_assert(sizeof(SpReductionStatsRecord) == 44,
                  "SPQRVIEW compression-stats records must be stable");
    static_assert(sizeof(SpReductionCoreTreeHeaderRecord) == 8,
                  "SPQRVIEW compression-core-tree header must be stable");

    template <class T> struct MappedColumn
    {
        const T *data = nullptr;
        std::uint64_t size = 0;

        const T &at(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("SPQRVIEW column index");
            return data[static_cast<std::size_t>(index)];
        }

        bool empty() const noexcept { return size == 0; }
    };

    // Full check for writers and readers. Opening a mapped block only does quick checks
    inline void validate_spqr_microtrees(
        std::uint32_t root, MappedColumn<std::uint8_t> types, MappedColumn<std::uint32_t> parents,
        MappedColumn<std::uint32_t> child_offsets, MappedColumn<std::uint32_t> children,
        MappedColumn<std::uint32_t> node_counts, MappedColumn<std::uint32_t> edge_offsets,
        MappedColumn<std::uint32_t> full_pre, MappedColumn<std::uint32_t> full_post,
        MappedColumn<std::uint32_t> slots, MappedColumn<std::uint8_t> roots,
        MappedColumn<std::uint32_t> pre, MappedColumn<std::uint32_t> post)
    {
        const auto fail = []
        { throw std::runtime_error("invalid SPQRVIEW: structural microtree index"); };
        if (slots.size == 0u)
        {
            if (roots.size || pre.size || post.size)
                fail();
            return;
        }
        const auto n = types.size;
        if (slots.size != n || roots.size != n || parents.size != n || node_counts.size != n ||
            child_offsets.size != n + 1u || edge_offsets.size != n + 1u || full_pre.size != n ||
            full_post.size != n || pre.size == 0u || pre.size != post.size || root >= n)
            fail();
        std::uint64_t next_slot = 0u;
        for (std::uint32_t node = 0u; node < n; ++node)
        {
            if (roots.at(node) > 1u)
                fail();
            const auto parent = parents.at(node);
            const bool absorbed = node != root && parent < n && roots.at(parent) != 0u;
            if (absorbed != (slots.at(node) == invalid_id))
                fail();
            if (absorbed)
            {
                if (types.at(node) != 0u || child_offsets.at(node) != child_offsets.at(node + 1u) ||
                    node_counts.at(node) != 3u ||
                    edge_offsets.at(node + 1u) - edge_offsets.at(node) != 3u)
                    fail();
            }
            else if (slots.at(node) != next_slot++)
                fail();
            if (!roots.at(node))
                continue;
            const auto first = child_offsets.at(node), last = child_offsets.at(node + 1u);
            if (types.at(node) != 1u || first >= last || last - first > 4u || last > children.size)
                fail();
            for (auto i = first; i < last; ++i)
            {
                const auto child = children.at(i);
                if (child >= n || parents.at(child) != node || slots.at(child) != invalid_id)
                    fail();
            }
        }
        if (next_slot != pre.size)
            fail();
        std::uint64_t pi = 0u, qi = 0u;
        for (std::uint64_t i = 0u; i < n; ++i)
        {
            const auto p = full_pre.at(i), q = full_post.at(i);
            if (p >= n || q >= n)
                fail();
            if (slots.at(p) != invalid_id && (pi >= pre.size || pre.at(pi++) != p))
                fail();
            if (slots.at(q) != invalid_id && (qi >= post.size || post.at(qi++) != q))
                fail();
        }
        if (pi != pre.size || qi != post.size)
            fail();
    }

    struct SpqrTreeBlockData
    {
        std::uint32_t block = invalid_id;
        std::uint32_t root = invalid_id;
        std::uint64_t input_edge_count = 0;
        // Format version 3 can read these columns from the block list, so builders may
        // leave them out. A reader that loads a block must then pass the same block list
        bool external_input_endpoints = false;
        bool external_input_edge_ids = false;
        bool packed_sp_reduction_u31 = false;
        bool packed_core_spqr_edges_u31 = false;
        bool packed_sp_reduction_node_kind_bit = false;
        bool packed_core_spqr_edges_u22_26 = false;
        // Only a hint for the writer. Fast readers may prefer plain records over the packed 20 byte form
        bool prefer_wide_static_edges = false;
        // From format version 7, S and P nodes need no CSR (a cycle order or two poles). R nodes keep it
        bool implicit_sp_csr = false;

        std::vector<std::uint8_t> node_types;
        std::vector<std::uint32_t> node_parents;
        std::vector<std::uint32_t> skeleton_node_counts;
        std::vector<std::uint32_t> child_offsets;
        std::vector<std::uint32_t> children;
        std::vector<std::uint32_t> skeleton_offsets;
        std::vector<SpqrSkeletonEdgeRecord> skeleton_edges;
        std::vector<std::uint32_t> mapping_offsets;
        std::vector<std::uint32_t> mappings;
        std::vector<std::uint32_t> skeleton_csr_ranges;
        std::vector<std::uint32_t> skeleton_csr_offsets;
        std::vector<std::uint32_t> skeleton_csr_incidences;
        std::vector<std::uint32_t> edge_to_tree_node;

        std::vector<std::uint32_t> traversal_preorder;
        std::vector<std::uint32_t> traversal_postorder;
        // edge to the parent and its twin in the parent skeleton, and invalid_id at the root
        std::vector<std::uint32_t> transient_parent_edge;
        std::vector<std::uint32_t> transient_parent_twin_edge;
        // empty means not known, and {0} means no S node
        std::vector<std::uint32_t> s_membership_offsets;
        std::vector<std::uint32_t> s_membership_nodes;
        // optional. Kept nodes get a state slot, merged leaves get invalid_id
        std::vector<std::uint32_t> microtree_slots;
        std::vector<std::uint8_t> microtree_roots;
        std::vector<std::uint32_t> microtree_preorder, microtree_postorder;

        std::vector<SpReductionNodeRecord> sp_reduction_nodes;
        std::vector<std::uint64_t> sp_reduction_children;
        std::vector<SpReductionCoreEdgeRecord> sp_reduction_core_edges;
        std::vector<PackedSpReductionNodeRecord> packed_sp_reduction_nodes;
        std::vector<PackedSpReductionNode16Record> packed_sp_reduction_nodes16;
        std::vector<std::uint32_t> packed_sp_reduction_children;
        std::vector<PackedSpReductionCoreEdgeRecord> packed_sp_reduction_core_edges;
        std::vector<std::uint32_t> sp_reduction_core_nodes;
        std::vector<std::uint32_t> sp_reduction_input_endpoints;
        std::vector<std::uint32_t> sp_reduction_input_edge_ids;
        std::vector<std::uint32_t> sp_reduction_core_node_inv;
        std::vector<SpReductionStatsRecord> sp_reduction_stats;
        std::vector<SpReductionCoreTreeHeaderRecord> sp_reduction_core_tree_header;
        std::vector<std::uint8_t> sp_reduction_core_tree_node_types;
        std::vector<std::uint32_t> sp_reduction_core_tree_node_parents;
        std::vector<std::uint32_t> sp_reduction_core_tree_child_offsets;
        std::vector<std::uint32_t> sp_reduction_core_tree_children;
        std::vector<std::uint32_t> sp_reduction_core_tree_skeleton_offsets;
        std::vector<SpqrSkeletonEdgeRecord> sp_reduction_core_tree_skeleton_edges;
        std::vector<PackedSpqrSkeletonEdgeRecord> packed_sp_reduction_core_tree_skeleton_edges;
        std::vector<PackedSpqrSkeletonEdge16Record> packed16_sp_reduction_core_tree_skeleton_edges;
        std::vector<std::uint32_t> sp_reduction_core_tree_mapping_offsets;
        std::vector<std::uint32_t> sp_reduction_core_tree_mappings;
        std::vector<std::uint32_t> sp_reduction_core_tree_skeleton_node_counts;
    };

    struct SpqrViewData
    {
        std::uint64_t shard_index = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;

        // written in this order, so sort by block id with no duplicates
        std::vector<SpqrTreeBlockData> tree_blocks;
    };

    // same output as write_spqr_view(), but writes one block at a time to save memory
    class SpqrViewStreamWriter
    {
      public:
        SpqrViewStreamWriter(std::ostream &out, std::uint64_t shard_index,
                             std::uint64_t shard_offset, std::uint64_t shard_size,
                             std::uint64_t expected_tree_blocks);

        SpqrViewStreamWriter(const SpqrViewStreamWriter &) = delete;
        SpqrViewStreamWriter &operator=(const SpqrViewStreamWriter &) = delete;

        void append(const SpqrTreeBlockData &tree);
        void finish();

        std::uint64_t header_file_offset() const noexcept { return header_file_offset_; }

        // Builds the full header for this part of the index, so the file writer can fill it in one go
        SpqrViewHeaderDisk bound_header(std::uint64_t shard_offset, std::uint64_t shard_size) const;

      private:
        friend class split_view::SplitViewStreamWriter;

        // only the split writer calls this, with already checked data
        void append_validated(const SpqrTreeBlockData &tree);
        void append_impl(const SpqrTreeBlockData &tree);
        void flush_catalogue();

        std::ostream *out_ = nullptr;
        SpqrViewHeaderDisk header_{};
        std::uint64_t header_file_offset_ = 0;
        std::uint64_t cursor_ = 0;
        std::uint64_t expected_tree_blocks_ = 0;
        std::uint64_t appended_tree_blocks_ = 0;
        std::vector<SpqrTreeBlockRecord> pending_catalogue_;
        std::uint32_t previous_block_ = 0;
        bool has_previous_block_ = false;
        bool finished_ = false;
    };

    // Only run when the index is created. S cycles get new local ids but keep the same edges
    void canonicalize_spqr_s_cycles(SpqrTreeBlockData &data);
    void compact_spqr_sp_csr(SpqrTreeBlockData &data);
    void reorder_spqr_dfs_layout(SpqrTreeBlockData &data);

    void validate_spqr_view_data(const SpqrViewData &data);
    void prepare_spqr_navigation(SpqrTreeBlockData &data, bool index_s_memberships = true,
                                 bool index_microtrees = true);
    void validate_spqr_tree_block(const SpqrTreeBlockData &tree, bool has_previous,
                                  std::uint32_t previous_block);
    void validate_spqr_tree_blocks(std::uint64_t shard_index,
                                   const std::vector<SpqrTreeBlockData> &tree_blocks);
    void write_spqr_view(std::ostream &out, const SpqrViewData &data);

    struct IndexedSpqrEdgeColumn
    {
        const SpqrSkeletonEdgeRecord *data = nullptr;
        std::uint64_t size = 0u;
        const PackedSpqrSkeletonEdgeRecord *packed = nullptr;

        SpqrSkeletonEdgeRecord at(std::uint64_t index) const
        {
            if (index >= size || (!data && !packed))
                throw std::out_of_range("indexed SPQR edge column");
            return packed ? decode_packed_skeleton_edge(packed[index]) : data[index];
        }
        bool empty() const noexcept { return size == 0u; }
    };

    class SpqrBlockView
    {
      public:
        SpqrBlockView() = default;

        bool valid() const noexcept { return record_ != nullptr; }
        bool empty() const { return record().blob_size == 0; }

        const SpqrTreeBlockRecord &record() const
        {
            if (record_ == nullptr)
                fail("block view is not bound");
            return *record_;
        }

        const SpqrTreeBlockBlobHeaderDisk &blob_header() const
        {
            if (blob_header_ == nullptr)
                fail("block is empty");
            return *blob_header_;
        }

        std::uint32_t block() const { return record().block; }
        std::uint32_t root() const { return empty() ? invalid_id : blob_header().root; }
        std::uint64_t tree_node_count() const
        {
            return empty() ? 0 : blob_header().tree_node_count;
        }
        std::uint64_t input_edge_count() const
        {
            return empty() ? 0 : blob_header().input_edge_count;
        }

        MappedColumn<std::uint8_t> node_types() const
        {
            return column<std::uint8_t>(SpqrBlockArray::node_types);
        }
        MappedColumn<std::uint32_t> node_parents() const
        {
            return column<std::uint32_t>(SpqrBlockArray::node_parents);
        }
        MappedColumn<std::uint32_t> traversal_preorder() const
        {
            return version_ < navigation_format_version
                       ? MappedColumn<std::uint32_t>{}
                       : column<std::uint32_t>(SpqrBlockArray::traversal_preorder);
        }
        MappedColumn<std::uint32_t> traversal_postorder() const
        {
            return version_ < navigation_format_version
                       ? MappedColumn<std::uint32_t>{}
                       : column<std::uint32_t>(SpqrBlockArray::traversal_postorder);
        }
        MappedColumn<std::uint32_t> parent_edge() const
        {
            return version_ < navigation_format_version
                       ? MappedColumn<std::uint32_t>{}
                       : column<std::uint32_t>(SpqrBlockArray::parent_edge);
        }
        MappedColumn<std::uint32_t> parent_twin_edge() const
        {
            return version_ < navigation_format_version
                       ? MappedColumn<std::uint32_t>{}
                       : column<std::uint32_t>(SpqrBlockArray::parent_twin_edge);
        }
        MappedColumn<std::uint32_t> skeleton_node_counts() const
        {
            return column<std::uint32_t>(SpqrBlockArray::skeleton_node_counts);
        }
        MappedColumn<std::uint32_t> child_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::child_offsets);
        }
        MappedColumn<std::uint32_t> children() const
        {
            return column<std::uint32_t>(SpqrBlockArray::children);
        }
        MappedColumn<std::uint32_t> skeleton_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::skeleton_offsets);
        }
        IndexedSpqrEdgeColumn skeleton_edges() const
        {
            if (!empty() && version_ >= membership_format_version &&
                (blob_header().reserved & packed_static_edges_u31_flag))
            {
                const auto values =
                    column<PackedSpqrSkeletonEdgeRecord>(SpqrBlockArray::skeleton_edges);
                return {nullptr, values.size, values.data};
            }
            const auto values = column<SpqrSkeletonEdgeRecord>(SpqrBlockArray::skeleton_edges);
            return {values.data, values.size, nullptr};
        }
        MappedColumn<std::uint32_t> mapping_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::mapping_offsets);
        }
        MappedColumn<std::uint32_t> mappings() const
        {
            return column<std::uint32_t>(SpqrBlockArray::mappings);
        }
        MappedColumn<std::uint32_t> skeleton_csr_ranges() const
        {
            return column<std::uint32_t>(SpqrBlockArray::skeleton_csr_ranges);
        }
        bool has_implicit_sp_csr() const
        {
            return !empty() && version_ >= implicit_sp_format_version &&
                   (blob_header().reserved & implicit_sp_csr_flag) != 0u;
        }
        MappedColumn<std::uint32_t> skeleton_csr_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::skeleton_csr_offsets);
        }
        MappedColumn<std::uint32_t> skeleton_csr_incidences() const
        {
            return column<std::uint32_t>(SpqrBlockArray::skeleton_csr_incidences);
        }
        MappedColumn<std::uint32_t> edge_to_tree_node() const
        {
            return column<std::uint32_t>(SpqrBlockArray::edge_to_tree_node);
        }
        MappedColumn<std::uint32_t> s_membership_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::s_membership_offsets);
        }
        MappedColumn<std::uint32_t> s_membership_nodes() const
        {
            return column<std::uint32_t>(SpqrBlockArray::s_membership_nodes);
        }
        MappedColumn<std::uint32_t> microtree_slots() const
        {
            return column<std::uint32_t>(SpqrBlockArray::microtree_slots);
        }
        MappedColumn<std::uint8_t> microtree_roots() const
        {
            return column<std::uint8_t>(SpqrBlockArray::microtree_roots);
        }
        MappedColumn<std::uint32_t> microtree_preorder() const
        {
            return column<std::uint32_t>(SpqrBlockArray::microtree_preorder);
        }
        MappedColumn<std::uint32_t> microtree_postorder() const
        {
            return column<std::uint32_t>(SpqrBlockArray::microtree_postorder);
        }
        MappedColumn<SpReductionNodeRecord> sp_reduction_nodes() const
        {
            if (uses_packed_sp_reduction_u31())
                return {nullptr, 0};
            return column<SpReductionNodeRecord>(SpqrBlockArray::sp_reduction_nodes);
        }
        MappedColumn<std::uint64_t> sp_reduction_children() const
        {
            if (uses_packed_sp_reduction_u31())
                return {nullptr, 0};
            return column<std::uint64_t>(SpqrBlockArray::sp_reduction_children);
        }
        MappedColumn<SpReductionCoreEdgeRecord> sp_reduction_core_edges() const
        {
            if (uses_packed_sp_reduction_u31())
                return {nullptr, 0};
            return column<SpReductionCoreEdgeRecord>(SpqrBlockArray::sp_reduction_core_edges);
        }
        MappedColumn<PackedSpReductionNodeRecord> packed_sp_reduction_nodes() const
        {
            if (!uses_packed_sp_reduction_u31() || uses_packed_sp_reduction_node_kind_bit())
                return {nullptr, 0};
            return column<PackedSpReductionNodeRecord>(SpqrBlockArray::sp_reduction_nodes);
        }
        MappedColumn<PackedSpReductionNode16Record> packed_sp_reduction_nodes16() const
        {
            if (!uses_packed_sp_reduction_node_kind_bit())
                return {nullptr, 0};
            return column<PackedSpReductionNode16Record>(SpqrBlockArray::sp_reduction_nodes);
        }
        MappedColumn<std::uint32_t> packed_sp_reduction_children() const
        {
            if (!uses_packed_sp_reduction_u31())
                return {nullptr, 0};
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_children);
        }
        MappedColumn<PackedSpReductionCoreEdgeRecord> packed_sp_reduction_core_edges() const
        {
            if (!uses_packed_sp_reduction_u31())
                return {nullptr, 0};
            return column<PackedSpReductionCoreEdgeRecord>(SpqrBlockArray::sp_reduction_core_edges);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_nodes() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_nodes);
        }
        MappedColumn<std::uint32_t> sp_reduction_input_endpoints() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_input_endpoints);
        }
        MappedColumn<std::uint32_t> sp_reduction_input_edge_ids() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_input_edge_ids);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_node_inv() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_node_inv);
        }
        MappedColumn<SpReductionStatsRecord> sp_reduction_stats() const
        {
            return column<SpReductionStatsRecord>(SpqrBlockArray::sp_reduction_stats);
        }
        MappedColumn<SpReductionCoreTreeHeaderRecord> sp_reduction_core_tree_header() const
        {
            return column<SpReductionCoreTreeHeaderRecord>(
                SpqrBlockArray::sp_reduction_core_tree_header);
        }
        MappedColumn<std::uint8_t> sp_reduction_core_tree_node_types() const
        {
            return column<std::uint8_t>(SpqrBlockArray::sp_reduction_core_tree_node_types);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_node_parents() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_tree_node_parents);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_child_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_tree_child_offsets);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_children() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_tree_children);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_skeleton_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_tree_skeleton_offsets);
        }
        MappedColumn<SpqrSkeletonEdgeRecord> sp_reduction_core_tree_skeleton_edges() const
        {
            if (uses_packed_core_spqr_edges_u31())
                return {nullptr, 0};
            return column<SpqrSkeletonEdgeRecord>(
                SpqrBlockArray::sp_reduction_core_tree_skeleton_edges);
        }
        MappedColumn<PackedSpqrSkeletonEdgeRecord>
        packed_sp_reduction_core_tree_skeleton_edges() const
        {
            if (!uses_packed_core_spqr_edges_u31() || uses_packed_core_spqr_edges_u22_26())
                return {nullptr, 0};
            return column<PackedSpqrSkeletonEdgeRecord>(
                SpqrBlockArray::sp_reduction_core_tree_skeleton_edges);
        }
        MappedColumn<PackedSpqrSkeletonEdge16Record>
        packed16_sp_reduction_core_tree_skeleton_edges() const
        {
            if (!uses_packed_core_spqr_edges_u22_26())
                return {nullptr, 0};
            return column<PackedSpqrSkeletonEdge16Record>(
                SpqrBlockArray::sp_reduction_core_tree_skeleton_edges);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_mapping_offsets() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_tree_mapping_offsets);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_mappings() const
        {
            return column<std::uint32_t>(SpqrBlockArray::sp_reduction_core_tree_mappings);
        }
        MappedColumn<std::uint32_t> sp_reduction_core_tree_skeleton_node_counts() const
        {
            return column<std::uint32_t>(
                SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts);
        }
        bool has_sp_reduction_snapshot() const { return !sp_reduction_stats().empty(); }
        bool uses_external_input_endpoints() const
        {
            return version_ >= external_catalog_format_version &&
                   (blob_header().reserved & external_input_endpoints_flag) != 0u;
        }
        bool uses_external_input_edge_ids() const
        {
            return version_ >= external_catalog_format_version &&
                   (blob_header().reserved & external_input_edge_ids_flag) != 0u;
        }
        bool uses_packed_sp_reduction_u31() const
        {
            return version_ >= packed_format_version &&
                   (blob_header().reserved & packed_sp_reduction_u31_flag) != 0u;
        }
        bool uses_packed_core_spqr_edges_u31() const
        {
            return version_ >= packed_format_version &&
                   (blob_header().reserved & packed_core_spqr_edges_u31_flag) != 0u;
        }
        bool uses_packed_sp_reduction_node_kind_bit() const
        {
            return version_ >= packed_format_version &&
                   (blob_header().reserved & packed_sp_reduction_node_kind_bit_flag) != 0u;
        }
        bool uses_packed_core_spqr_edges_u22_26() const
        {
            return version_ >= packed_format_version &&
                   (blob_header().reserved & packed_core_spqr_edges_u22_26_flag) != 0u;
        }

      private:
        friend class SpqrView;

        SpqrBlockView(const std::uint8_t *header_bytes, const SpqrTreeBlockRecord *record,
                      const SpqrTreeBlockBlobHeaderDisk *blob_header,
                      std::uint32_t version) noexcept
            : header_bytes_(header_bytes), record_(record), blob_header_(blob_header),
              version_(version)
        {
        }

        [[noreturn]] static void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid SPQRVIEW: ") + detail);
        }

        template <class T> MappedColumn<T> column(SpqrBlockArray array) const
        {
            const auto &checked_record = record();
            if (checked_record.blob_size == 0)
                return {nullptr, 0};
            const auto &checked_blob = blob_header();
            const std::size_t index = static_cast<std::size_t>(array);
            if (index >= array_count_for_version(version_))
                return {nullptr, 0};
            const auto &ref = array_ref(checked_blob, index);
            if (ref.count == 0)
                return {nullptr, 0};
            return {reinterpret_cast<const T *>(header_bytes_ + checked_record.blob_offset +
                                                ref.offset),
                    ref.count};
        }

        static std::size_t array_count_for_version(std::uint32_t version) noexcept
        {
            if (version >= microtree_format_version)
                return spqr_block_array_count;
            if (version >= membership_format_version)
                return spqr_block_array_v6_count;
            if (version >= navigation_format_version)
                return spqr_block_array_v5_count;
            return version >= snapshot_format_version ? spqr_block_array_v2_count
                                                      : spqr_block_array_v1_count;
        }

        const SpqrViewArrayRefDisk &array_ref(const SpqrTreeBlockBlobHeaderDisk &blob,
                                              std::size_t index) const
        {
            if (version_ >= microtree_format_version)
                return reinterpret_cast<const SpqrTreeBlockBlobHeaderV8Disk *>(&blob)
                    ->arrays[index];
            if (version_ >= membership_format_version)
                return reinterpret_cast<const SpqrTreeBlockBlobHeaderV6Disk *>(&blob)
                    ->arrays[index];
            if (version_ >= navigation_format_version)
                return reinterpret_cast<const SpqrTreeBlockBlobHeaderV5Disk *>(&blob)
                    ->arrays[index];
            if (version_ >= snapshot_format_version)
            {
                const auto *const v2 =
                    reinterpret_cast<const SpqrTreeBlockBlobHeaderV2Disk *>(&blob);
                return v2->arrays[index];
            }
            return blob.arrays[index];
        }

        const std::uint8_t *header_bytes_ = nullptr;
        const SpqrTreeBlockRecord *record_ = nullptr;
        const SpqrTreeBlockBlobHeaderDisk *blob_header_ = nullptr;
        std::uint32_t version_ = 0;
    };

    // bind_shallow() checks headers and bounds only, and the full bind checks all data
    class SpqrView
    {
      public:
        SpqrView() = default;

        static SpqrView bind(const void *section_bytes, std::uint64_t section_size)
        {
            return bind_full_validate(section_bytes, section_size);
        }

        static SpqrView bind_shallow(const void *section_bytes, std::uint64_t section_size)
        {
            return bind_impl(section_bytes, section_size, false);
        }

        static SpqrView bind_full_validate(const void *section_bytes, std::uint64_t section_size)
        {
            return bind_impl(section_bytes, section_size, true);
        }

        bool valid() const noexcept { return header_ != nullptr; }

        const SpqrViewHeaderDisk &header() const
        {
            if (header_ == nullptr)
                fail("is not bound");
            return *header_;
        }

        MappedColumn<SpqrTreeBlockRecord> tree_blocks() const
        {
            const auto &checked_header = header();
            const auto &ref = checked_header.block_catalog;
            if (ref.count == 0)
                return {nullptr, 0};
            return {reinterpret_cast<const SpqrTreeBlockRecord *>(header_bytes_ + ref.offset),
                    ref.count};
        }

        SpqrBlockView block(std::uint64_t index) const
        {
            const auto blocks = tree_blocks();
            const auto &record = blocks.at(index);
            const auto *blob = record.blob_size == 0
                                   ? nullptr
                                   : reinterpret_cast<const SpqrTreeBlockBlobHeaderDisk *>(
                                         header_bytes_ + record.blob_offset);
            return {header_bytes_, &record, blob, header().version};
        }

        // Returns an invalid block if the id is missing
        SpqrBlockView find_block(std::uint32_t block_id) const
        {
            const auto blocks = tree_blocks();
            std::uint64_t first = 0;
            std::uint64_t last = blocks.size;
            while (first < last)
            {
                const std::uint64_t middle = first + (last - first) / 2u;
                if (blocks.at(middle).block < block_id)
                {
                    first = middle + 1u;
                }
                else
                {
                    last = middle;
                }
            }
            if (first == blocks.size || blocks.at(first).block != block_id)
            {
                return {};
            }

            const auto &record = blocks.at(first);
            const auto *blob = record.blob_size == 0
                                   ? nullptr
                                   : reinterpret_cast<const SpqrTreeBlockBlobHeaderDisk *>(
                                         header_bytes_ + record.blob_offset);
            return {header_bytes_, &record, blob, header().version};
        }

      private:
        static SpqrView bind_impl(const void *section_bytes, std::uint64_t section_size,
                                  bool full_validate)
        {
            if (!is_little_endian())
                fail("requires a little-endian host");
            if (section_bytes == nullptr)
                fail("has no mapped bytes");
            if (section_size < sizeof(SpqrViewPreambleDisk))
                fail("is too small");

            const auto *const base = static_cast<const std::uint8_t *>(section_bytes);
            SpqrViewPreambleDisk preamble{};
            std::memcpy(&preamble, base, sizeof(preamble));
            if (preamble.magic != magic || preamble.version != format_version)
            {
                fail("has an unsupported preamble");
            }
            if (preamble.header_offset < sizeof(preamble) ||
                preamble.header_offset > section_size ||
                section_size - preamble.header_offset < sizeof(SpqrViewHeaderDisk))
            {
                fail("has a truncated header");
            }

            const auto *const header_bytes = base + preamble.header_offset;
            if (reinterpret_cast<std::uintptr_t>(header_bytes) % alignof(SpqrViewHeaderDisk) != 0)
            {
                fail("has an unaligned header");
            }
            const auto *const header = reinterpret_cast<const SpqrViewHeaderDisk *>(header_bytes);
            if (header->magic != magic || header->version != format_version ||
                header->header_bytes != sizeof(SpqrViewHeaderDisk))
            {
                fail("has an unsupported header");
            }
            if (preamble.version != header->version)
            {
                fail("has inconsistent format versions");
            }

            const std::uint64_t available_bytes = section_size - preamble.header_offset;
            if (header->total_bytes < header->header_bytes || header->total_bytes > available_bytes)
            {
                fail("has an invalid total size");
            }
            validate_layout(header_bytes, *header, full_validate);

            SpqrView result;
            result.header_bytes_ = header_bytes;
            result.header_ = header;
            return result;
        }
        [[noreturn]] static void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid SPQRVIEW: ") + detail);
        }

        static bool is_little_endian() noexcept
        {
            const std::uint16_t value = 1;
            return *reinterpret_cast<const std::uint8_t *>(&value) == 1;
        }

        static bool packed_sp_reduction(std::uint32_t version, std::uint32_t flags) noexcept
        {
            return version >= packed_format_version && (flags & packed_sp_reduction_u31_flag) != 0u;
        }

        static bool packed_core_spqr_edges(std::uint32_t version, std::uint32_t flags) noexcept
        {
            return version >= packed_format_version &&
                   (flags & packed_core_spqr_edges_u31_flag) != 0u;
        }

        static bool packed_sp_reduction_node_kind_bit(std::uint32_t version,
                                                      std::uint32_t flags) noexcept
        {
            return version >= packed_format_version &&
                   (flags & packed_sp_reduction_node_kind_bit_flag) != 0u;
        }

        static bool packed_core_spqr_edges_u22_26(std::uint32_t version,
                                                  std::uint32_t flags) noexcept
        {
            return version >= packed_format_version &&
                   (flags & packed_core_spqr_edges_u22_26_flag) != 0u;
        }

        static std::uint32_t flags_for_version(std::uint32_t version) noexcept
        {
            if (version < external_catalog_format_version)
                return 0u;
            if (version < packed_format_version)
            {
                return external_input_endpoints_flag | external_input_edge_ids_flag;
            }
            auto flags = supported_block_flags;
            if (version < membership_format_version)
                flags &= ~packed_static_edges_u31_flag;
            if (version < implicit_sp_format_version)
                flags &= ~implicit_sp_csr_flag;
            return flags;
        }

        static std::uint64_t element_size(SpqrBlockArray array, std::uint32_t version,
                                          std::uint32_t flags)
        {
            switch (array)
            {
            case SpqrBlockArray::node_types:
            case SpqrBlockArray::microtree_roots:
                return sizeof(std::uint8_t);
            case SpqrBlockArray::node_parents:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::skeleton_node_counts:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::child_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::children:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::skeleton_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::skeleton_edges:
                return version >= membership_format_version &&
                               (flags & packed_static_edges_u31_flag)
                           ? sizeof(PackedSpqrSkeletonEdgeRecord)
                           : sizeof(SpqrSkeletonEdgeRecord);
            case SpqrBlockArray::mapping_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::mappings:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::skeleton_csr_ranges:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::skeleton_csr_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::skeleton_csr_incidences:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::traversal_preorder:
            case SpqrBlockArray::traversal_postorder:
            case SpqrBlockArray::parent_edge:
            case SpqrBlockArray::parent_twin_edge:
            case SpqrBlockArray::s_membership_offsets:
            case SpqrBlockArray::s_membership_nodes:
            case SpqrBlockArray::microtree_slots:
            case SpqrBlockArray::microtree_preorder:
            case SpqrBlockArray::microtree_postorder:
            case SpqrBlockArray::edge_to_tree_node:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_nodes:
                if (!packed_sp_reduction(version, flags))
                {
                    return sizeof(SpReductionNodeRecord);
                }
                return packed_sp_reduction_node_kind_bit(version, flags)
                           ? sizeof(PackedSpReductionNode16Record)
                           : sizeof(PackedSpReductionNodeRecord);
            case SpqrBlockArray::sp_reduction_children:
                return packed_sp_reduction(version, flags) ? sizeof(std::uint32_t)
                                                           : sizeof(std::uint64_t);
            case SpqrBlockArray::sp_reduction_core_edges:
                return packed_sp_reduction(version, flags) ? sizeof(PackedSpReductionCoreEdgeRecord)
                                                           : sizeof(SpReductionCoreEdgeRecord);
            case SpqrBlockArray::sp_reduction_core_nodes:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_input_endpoints:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_input_edge_ids:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_node_inv:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_stats:
                return sizeof(SpReductionStatsRecord);
            case SpqrBlockArray::sp_reduction_core_tree_header:
                return sizeof(SpReductionCoreTreeHeaderRecord);
            case SpqrBlockArray::sp_reduction_core_tree_node_types:
                return sizeof(std::uint8_t);
            case SpqrBlockArray::sp_reduction_core_tree_node_parents:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_child_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_children:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_skeleton_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_skeleton_edges:
                if (!packed_core_spqr_edges(version, flags))
                {
                    return sizeof(SpqrSkeletonEdgeRecord);
                }
                return packed_core_spqr_edges_u22_26(version, flags)
                           ? sizeof(PackedSpqrSkeletonEdge16Record)
                           : sizeof(PackedSpqrSkeletonEdgeRecord);
            case SpqrBlockArray::sp_reduction_core_tree_mapping_offsets:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_mappings:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::count:
                break;
            }
            fail("has an invalid block-array kind");
        }

        static std::size_t element_alignment(SpqrBlockArray array, std::uint32_t version,
                                             std::uint32_t flags)
        {
            switch (array)
            {
            case SpqrBlockArray::node_types:
            case SpqrBlockArray::microtree_roots:
                return alignof(std::uint8_t);
            case SpqrBlockArray::node_parents:
                return alignof(std::uint32_t);
            case SpqrBlockArray::skeleton_node_counts:
                return alignof(std::uint32_t);
            case SpqrBlockArray::child_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::children:
                return alignof(std::uint32_t);
            case SpqrBlockArray::skeleton_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::skeleton_edges:
                return alignof(SpqrSkeletonEdgeRecord);
            case SpqrBlockArray::mapping_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::mappings:
                return alignof(std::uint32_t);
            case SpqrBlockArray::skeleton_csr_ranges:
                return alignof(std::uint32_t);
            case SpqrBlockArray::skeleton_csr_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::skeleton_csr_incidences:
                return alignof(std::uint32_t);
            case SpqrBlockArray::traversal_preorder:
            case SpqrBlockArray::traversal_postorder:
            case SpqrBlockArray::parent_edge:
            case SpqrBlockArray::parent_twin_edge:
            case SpqrBlockArray::s_membership_offsets:
            case SpqrBlockArray::s_membership_nodes:
            case SpqrBlockArray::microtree_slots:
            case SpqrBlockArray::microtree_preorder:
            case SpqrBlockArray::microtree_postorder:
            case SpqrBlockArray::edge_to_tree_node:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_nodes:
                if (!packed_sp_reduction(version, flags))
                {
                    return alignof(SpReductionNodeRecord);
                }
                return packed_sp_reduction_node_kind_bit(version, flags)
                           ? alignof(PackedSpReductionNode16Record)
                           : alignof(PackedSpReductionNodeRecord);
            case SpqrBlockArray::sp_reduction_children:
                return packed_sp_reduction(version, flags) ? alignof(std::uint32_t)
                                                           : alignof(std::uint64_t);
            case SpqrBlockArray::sp_reduction_core_edges:
                return packed_sp_reduction(version, flags)
                           ? alignof(PackedSpReductionCoreEdgeRecord)
                           : alignof(SpReductionCoreEdgeRecord);
            case SpqrBlockArray::sp_reduction_core_nodes:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_input_endpoints:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_input_edge_ids:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_node_inv:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_stats:
                return alignof(SpReductionStatsRecord);
            case SpqrBlockArray::sp_reduction_core_tree_header:
                return alignof(SpReductionCoreTreeHeaderRecord);
            case SpqrBlockArray::sp_reduction_core_tree_node_types:
                return alignof(std::uint8_t);
            case SpqrBlockArray::sp_reduction_core_tree_node_parents:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_child_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_children:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_skeleton_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_skeleton_edges:
                if (!packed_core_spqr_edges(version, flags))
                {
                    return alignof(SpqrSkeletonEdgeRecord);
                }
                return packed_core_spqr_edges_u22_26(version, flags)
                           ? alignof(PackedSpqrSkeletonEdge16Record)
                           : alignof(PackedSpqrSkeletonEdgeRecord);
            case SpqrBlockArray::sp_reduction_core_tree_mapping_offsets:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_mappings:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts:
                return alignof(std::uint32_t);
            case SpqrBlockArray::count:
                break;
            }
            fail("has an invalid block-array kind");
        }

        static bool contains_range(std::uint64_t offset, std::uint64_t bytes,
                                   std::uint64_t total) noexcept
        {
            return offset <= total && bytes <= total - offset;
        }

        static std::uint64_t checked_add(std::uint64_t left, std::uint64_t right,
                                         const char *detail)
        {
            if (left > std::numeric_limits<std::uint64_t>::max() - right)
            {
                fail(detail);
            }
            return left + right;
        }

        static std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                                              const char *detail)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail(detail);
            }
            return left * right;
        }

        static std::size_t array_count_for_version(std::uint32_t version) noexcept
        {
            if (version >= microtree_format_version)
                return spqr_block_array_count;
            if (version >= membership_format_version)
                return spqr_block_array_v6_count;
            if (version >= navigation_format_version)
                return spqr_block_array_v5_count;
            return version >= snapshot_format_version ? spqr_block_array_v2_count
                                                      : spqr_block_array_v1_count;
        }

        static std::uint64_t blob_header_bytes_for_version(std::uint32_t version) noexcept
        {
            if (version >= microtree_format_version)
                return sizeof(SpqrTreeBlockBlobHeaderV8Disk);
            if (version >= membership_format_version)
                return sizeof(SpqrTreeBlockBlobHeaderV6Disk);
            if (version >= navigation_format_version)
                return sizeof(SpqrTreeBlockBlobHeaderV5Disk);
            return version >= snapshot_format_version ? sizeof(SpqrTreeBlockBlobHeaderV2Disk)
                                                      : sizeof(SpqrTreeBlockBlobHeaderDisk);
        }

        static const SpqrViewArrayRefDisk &array_ref(const SpqrTreeBlockBlobHeaderDisk &blob,
                                                     std::uint32_t version, std::size_t index)
        {
            if (version >= microtree_format_version)
                return reinterpret_cast<const SpqrTreeBlockBlobHeaderV8Disk *>(&blob)
                    ->arrays[index];
            if (version >= membership_format_version)
                return reinterpret_cast<const SpqrTreeBlockBlobHeaderV6Disk *>(&blob)
                    ->arrays[index];
            if (version >= navigation_format_version)
                return reinterpret_cast<const SpqrTreeBlockBlobHeaderV5Disk *>(&blob)
                    ->arrays[index];
            if (version >= snapshot_format_version)
            {
                const auto *const v2 =
                    reinterpret_cast<const SpqrTreeBlockBlobHeaderV2Disk *>(&blob);
                return v2->arrays[index];
            }
            return blob.arrays[index];
        }

        static void validate_ref(const SpqrViewArrayRefDisk &ref, std::uint64_t total_bytes,
                                 std::uint64_t item_size, std::size_t item_alignment,
                                 const char *detail)
        {
            if (ref.count == 0)
                return;
            if (item_size == 0)
                fail(detail);
            if (ref.offset > total_bytes || ref.offset % alignof(SpqrViewHeaderDisk) != 0 ||
                ref.offset % item_alignment != 0 ||
                ref.count > (total_bytes - ref.offset) / item_size)
            {
                fail(detail);
            }
        }

        template <class T>
        static const T *column_data(const std::uint8_t *blob_bytes, const SpqrViewArrayRefDisk &ref)
        {
            return ref.count == 0 ? nullptr : reinterpret_cast<const T *>(blob_bytes + ref.offset);
        }

        static void validate_prefix_column(const std::uint32_t *offsets, std::uint64_t offset_count,
                                           std::uint64_t payload_count, const char *detail)
        {
            if (offset_count == 0 || offsets == nullptr || offsets[0] != 0 ||
                offsets[static_cast<std::size_t>(offset_count - 1u)] != payload_count)
            {
                fail(detail);
            }
            for (std::uint64_t i = 1; i != offset_count; ++i)
            {
                const std::uint32_t previous = offsets[static_cast<std::size_t>(i - 1u)];
                const std::uint32_t current = offsets[static_cast<std::size_t>(i)];
                if (previous > current || current > payload_count)
                    fail(detail);
            }
        }

        static const SpqrViewArrayRefDisk &block_array_ref(const SpqrTreeBlockBlobHeaderDisk &blob,
                                                           std::uint32_t version,
                                                           SpqrBlockArray array)
        {
            return array_ref(blob, version, static_cast<std::size_t>(array));
        }

        static bool block_array_present(const SpqrTreeBlockBlobHeaderDisk &blob,
                                        std::uint32_t version, SpqrBlockArray array)
        {
            return block_array_ref(blob, version, array).count != 0;
        }

        static bool sp_reduction_child_ref_ok(std::uint64_t child, std::uint64_t edge_count,
                                              std::uint64_t macro_count) noexcept
        {
            constexpr std::uint64_t tag = 0x8000000000000000ull;
            constexpr std::uint64_t mask = 0x7fffffffffffffffull;
            const std::uint64_t payload = child & mask;
            return (child & tag) != 0 ? payload < macro_count : payload < edge_count;
        }

        static void require_ref_count(const SpqrTreeBlockBlobHeaderDisk &blob,
                                      std::uint32_t version, SpqrBlockArray array,
                                      std::uint64_t expected, const char *detail)
        {
            if (block_array_ref(blob, version, array).count != expected)
                fail(detail);
        }

        static bool sp_reduction_core_tree_present(const SpqrTreeBlockBlobHeaderDisk &blob,
                                                   std::uint32_t version)
        {
            for (std::size_t i =
                     static_cast<std::size_t>(SpqrBlockArray::sp_reduction_core_tree_header);
                 i <= static_cast<std::size_t>(
                          SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts);
                 ++i)
            {
                if (array_ref(blob, version, i).count != 0)
                    return true;
            }
            return false;
        }

        static void validate_sp_reduction_core_tree_columns(const std::uint8_t *blob_bytes,
                                                            const SpqrTreeBlockBlobHeaderDisk &blob,
                                                            std::uint32_t version,
                                                            const SpReductionStatsRecord &stats)
        {
            const bool present = sp_reduction_core_tree_present(blob, version);
            if (!present)
            {
                if (stats.core_edges_count != 0 && stats.fully_sp_reducible == 0)
                {
                    fail("has missing residual-core SPQR tree");
                }
                return;
            }

            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_tree_header, 1,
                              "has invalid residual-core SPQR tree header count");
            const auto &header_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_tree_header);
            const auto *const core_header =
                column_data<SpReductionCoreTreeHeaderRecord>(blob_bytes, header_ref);
            const std::uint64_t node_count = core_header->node_count;
            if (node_count == 0 || core_header->root >= node_count)
            {
                fail("has invalid residual-core SPQR tree root");
            }
            if (stats.core_nodes == 0)
            {
                fail("has residual-core SPQR tree without core nodes");
            }

            const std::uint64_t prefix_count =
                checked_add(node_count, 1, "has invalid residual-core SPQR tree prefix count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_tree_node_types,
                              node_count, "has invalid residual-core SPQR node-type count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_tree_node_parents,
                              node_count, "has invalid residual-core SPQR parent count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_tree_child_offsets,
                              prefix_count, "has invalid residual-core SPQR child-offset count");
            require_ref_count(blob, version,
                              SpqrBlockArray::sp_reduction_core_tree_skeleton_offsets, prefix_count,
                              "has invalid residual-core SPQR skeleton-offset count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_tree_mapping_offsets,
                              prefix_count, "has invalid residual-core SPQR mapping-offset count");
            require_ref_count(
                blob, version, SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts,
                node_count, "has invalid residual-core SPQR skeleton-node-count count");

            const auto &child_offsets_ref = block_array_ref(
                blob, version, SpqrBlockArray::sp_reduction_core_tree_child_offsets);
            const auto &children_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_tree_children);
            const auto &skeleton_offsets_ref = block_array_ref(
                blob, version, SpqrBlockArray::sp_reduction_core_tree_skeleton_offsets);
            const auto &skeleton_edges_ref = block_array_ref(
                blob, version, SpqrBlockArray::sp_reduction_core_tree_skeleton_edges);
            const auto &mapping_offsets_ref = block_array_ref(
                blob, version, SpqrBlockArray::sp_reduction_core_tree_mapping_offsets);
            const auto &mappings_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_tree_mappings);
            const auto *const child_offsets =
                column_data<std::uint32_t>(blob_bytes, child_offsets_ref);
            const auto *const children = column_data<std::uint32_t>(blob_bytes, children_ref);
            const auto *const skeleton_offsets =
                column_data<std::uint32_t>(blob_bytes, skeleton_offsets_ref);
            const bool packed_core_edges = packed_core_spqr_edges(version, blob.reserved);
            const bool packed_core_edges16 = packed_core_spqr_edges_u22_26(version, blob.reserved);
            if (packed_core_edges16 && !packed_core_edges)
            {
                fail("has 16-byte residual-core edges without packed-u31 flag");
            }
            const auto *const skeleton_edges =
                packed_core_edges
                    ? nullptr
                    : column_data<SpqrSkeletonEdgeRecord>(blob_bytes, skeleton_edges_ref);
            const auto *const packed_skeleton_edges =
                (!packed_core_edges || packed_core_edges16)
                    ? nullptr
                    : column_data<PackedSpqrSkeletonEdgeRecord>(blob_bytes, skeleton_edges_ref);
            const auto *const packed_skeleton_edges16 =
                !packed_core_edges16
                    ? nullptr
                    : column_data<PackedSpqrSkeletonEdge16Record>(blob_bytes, skeleton_edges_ref);
            const auto *const mapping_offsets =
                column_data<std::uint32_t>(blob_bytes, mapping_offsets_ref);
            const auto *const mappings = column_data<std::uint32_t>(blob_bytes, mappings_ref);
            const auto *const parents = column_data<std::uint32_t>(
                blob_bytes, block_array_ref(blob, version,
                                            SpqrBlockArray::sp_reduction_core_tree_node_parents));
            const auto *const skeleton_node_counts = column_data<std::uint32_t>(
                blob_bytes,
                block_array_ref(blob, version,
                                SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts));

            validate_prefix_column(child_offsets, prefix_count, children_ref.count,
                                   "has invalid residual-core SPQR child offsets");
            validate_prefix_column(skeleton_offsets, prefix_count, skeleton_edges_ref.count,
                                   "has invalid residual-core SPQR skeleton offsets");
            validate_prefix_column(mapping_offsets, prefix_count, mappings_ref.count,
                                   "has invalid residual-core SPQR mapping offsets");

            if (parents[core_header->root] != invalid_id)
            {
                fail("has invalid residual-core SPQR root parent");
            }
            for (std::uint64_t i = 0; i != node_count; ++i)
            {
                const std::uint32_t parent = parents[static_cast<std::size_t>(i)];
                if (parent != invalid_id && parent >= node_count)
                {
                    fail("has invalid residual-core SPQR parent");
                }
            }
            for (std::uint64_t i = 0; i != children_ref.count; ++i)
            {
                if (children[static_cast<std::size_t>(i)] >= node_count)
                {
                    fail("has invalid residual-core SPQR child");
                }
            }
            for (std::uint64_t i = 0; i != mappings_ref.count; ++i)
            {
                if (mappings[static_cast<std::size_t>(i)] >= stats.input_nodes)
                {
                    fail("has invalid residual-core SPQR mapping");
                }
            }

            const auto core_edge_at = [&](std::uint64_t edge_index, std::uint32_t owner)
            {
                if (!packed_core_edges)
                {
                    return skeleton_edges[static_cast<std::size_t>(edge_index)];
                }
                SpqrSkeletonEdgeRecord edge{};
                const auto at = static_cast<std::size_t>(edge_index);
                std::uint32_t payload = 0, virtual_id = invalid_id, aux = invalid_id;
                if (packed_core_edges16)
                {
                    const auto &packed = packed_skeleton_edges16[at];
                    if (!packed.reserved_zero())
                    {
                        fail("has nonzero packed16 residual-core reserved bits");
                    }
                    edge.source = packed.source();
                    edge.target = packed.target();
                    payload = packed.payload();
                    virtual_id = packed.virtual_id();
                    aux = packed.aux();
                }
                else
                {
                    const auto &packed = packed_skeleton_edges[at];
                    edge.source = packed.source;
                    edge.target = packed.target;
                    payload = packed.payload;
                    virtual_id = packed.virtual_id;
                    aux = packed.aux;
                }
                if ((payload & 0x80000000u) == 0u)
                {
                    edge.real_edge = payload;
                    if (virtual_id != invalid_id || aux != invalid_id)
                    {
                        fail("has invalid packed residual-core SPQR real edge");
                    }
                    return edge;
                }
                edge.real_edge = invalid_id;
                edge.virtual_id = virtual_id;
                edge.twin_tree_node = payload & 0x7fffffffu;
                edge.twin_edge_index = aux;
                if (edge.virtual_id == invalid_id || edge.twin_tree_node >= node_count)
                {
                    fail("has invalid packed residual-core SPQR twin node");
                }
                if (parents[owner] != edge.twin_tree_node && parents[edge.twin_tree_node] != owner)
                {
                    fail("has packed residual-core SPQR non-tree virtual edge");
                }
                return edge;
            };

            for (std::uint64_t local_node = 0; local_node != node_count; ++local_node)
            {
                const std::uint64_t skeleton_begin =
                    skeleton_offsets[static_cast<std::size_t>(local_node)];
                const std::uint64_t skeleton_end =
                    skeleton_offsets[static_cast<std::size_t>(local_node + 1u)];
                const std::uint64_t skeleton_node_count =
                    skeleton_node_counts[static_cast<std::size_t>(local_node)];
                if (skeleton_end > skeleton_edges_ref.count)
                {
                    fail("has invalid residual-core SPQR skeleton range");
                }
                for (std::uint64_t edge_index = skeleton_begin; edge_index != skeleton_end;
                     ++edge_index)
                {
                    const std::uint64_t local_edge_index = edge_index - skeleton_begin;
                    const SpqrSkeletonEdgeRecord edge =
                        core_edge_at(edge_index, static_cast<std::uint32_t>(local_node));
                    if (edge.source >= skeleton_node_count || edge.target >= skeleton_node_count)
                    {
                        fail("has invalid residual-core SPQR skeleton endpoint");
                    }
                    if (edge.real_edge != invalid_id)
                    {
                        if (edge.real_edge >= stats.core_edges_count)
                        {
                            fail("has invalid residual-core SPQR real edge");
                        }
                        if (edge.twin_tree_node != invalid_id || edge.twin_edge_index != invalid_id)
                        {
                            fail("has invalid residual-core SPQR real-edge twin");
                        }
                        continue;
                    }
                    if (edge.twin_tree_node == invalid_id || edge.twin_tree_node >= node_count ||
                        edge.twin_edge_index == invalid_id)
                    {
                        fail("has invalid residual-core SPQR virtual twin");
                    }
                    const std::uint64_t twin_node = edge.twin_tree_node;
                    const std::uint64_t twin_begin =
                        skeleton_offsets[static_cast<std::size_t>(twin_node)];
                    const std::uint64_t twin_end =
                        skeleton_offsets[static_cast<std::size_t>(twin_node + 1u)];
                    if (edge.twin_edge_index >= twin_end - twin_begin ||
                        local_edge_index >= invalid_id)
                    {
                        fail("has invalid residual-core SPQR virtual twin index");
                    }
                    const SpqrSkeletonEdgeRecord twin = core_edge_at(
                        twin_begin + edge.twin_edge_index, static_cast<std::uint32_t>(twin_node));
                    if (twin.twin_tree_node != static_cast<std::uint32_t>(local_node) ||
                        twin.twin_edge_index != static_cast<std::uint32_t>(local_edge_index))
                    {
                        fail("has invalid residual-core SPQR virtual twin reciprocity");
                    }
                }
            }
        }

        static void validate_sp_reduction_columns(const std::uint8_t *blob_bytes,
                                                  const SpqrTreeBlockBlobHeaderDisk &blob,
                                                  std::uint32_t version)
        {
            if (version < snapshot_format_version)
                return;

            bool present = false;
            for (std::size_t i = static_cast<std::size_t>(SpqrBlockArray::sp_reduction_nodes);
                 i <= static_cast<std::size_t>(
                          SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts);
                 ++i)
            {
                if (array_ref(blob, version, i).count != 0)
                {
                    present = true;
                    break;
                }
            }
            const bool external_endpoints = version >= external_catalog_format_version &&
                                            (blob.reserved & external_input_endpoints_flag) != 0u;
            const bool external_edge_ids = version >= external_catalog_format_version &&
                                           (blob.reserved & external_input_edge_ids_flag) != 0u;
            const bool packed = packed_sp_reduction(version, blob.reserved);
            const bool packed16 = packed_sp_reduction_node_kind_bit(version, blob.reserved);
            if (packed16 && !packed)
            {
                fail("has 16-byte SP-reduction nodes without packed-u31 flag");
            }
            if (!present)
            {
                if (external_endpoints || external_edge_ids || packed || packed16)
                {
                    fail("has external input flags without an SP-reduction snapshot");
                }
                return;
            }

            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_stats, 1,
                              "has invalid SP-reduction stats count");
            const auto &stats_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_stats);
            const SpReductionStatsRecord &stats =
                column_data<SpReductionStatsRecord>(blob_bytes, stats_ref)[0];
            if (stats.fully_sp_reducible > 1u || stats.reserved[0] != 0 || stats.reserved[1] != 0 ||
                stats.reserved[2] != 0)
            {
                fail("has invalid SP-reduction stats flags");
            }
            if (stats.input_edges != blob.input_edge_count)
            {
                fail("has inconsistent SP-reduction input edge count");
            }
            if (stats.macro_series > stats.macro_count ||
                stats.macro_parallel > stats.macro_count || stats.core_nodes > stats.input_nodes)
            {
                fail("has inconsistent SP-reduction stats");
            }
            constexpr std::uint32_t packed_payload_mask = 0x7fffffffu;
            if (packed && (blob.input_edge_count > packed_payload_mask ||
                           stats.macro_count > packed_payload_mask))
            {
                fail("has oversized packed SP-reduction domain");
            }

            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_nodes, stats.macro_count,
                              "has invalid SP-reduction node count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_edges,
                              stats.core_edges_count, "has invalid SP-reduction core-edge count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_nodes,
                              stats.core_nodes, "has invalid SP-reduction core-node count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_input_endpoints,
                              external_endpoints
                                  ? 0u
                                  : checked_multiply(blob.input_edge_count, 2,
                                                     "has invalid SP-reduction endpoint count"),
                              "has invalid SP-reduction endpoint count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_input_edge_ids,
                              external_edge_ids ? 0u : blob.input_edge_count,
                              "has invalid SP-reduction input-edge id count");
            const auto &core_node_inv_count_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_node_inv);
            if (core_node_inv_count_ref.count != 0u &&
                core_node_inv_count_ref.count != stats.input_nodes)
            {
                fail("has invalid SP-reduction core-node inverse count");
            }

            const auto &nodes_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_nodes);
            const auto &children_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_children);
            const auto &core_edges_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_edges);
            const auto &core_nodes_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_nodes);
            const auto &input_endpoints_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_input_endpoints);
            const auto &input_edge_ids_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_input_edge_ids);
            const auto &core_node_inv_ref =
                block_array_ref(blob, version, SpqrBlockArray::sp_reduction_core_node_inv);
            if (packed && children_ref.count > std::numeric_limits<std::uint32_t>::max())
            {
                fail("has oversized packed SP-reduction child column");
            }
            const auto *const nodes =
                packed ? nullptr : column_data<SpReductionNodeRecord>(blob_bytes, nodes_ref);
            const auto *const packed_nodes =
                (!packed || packed16)
                    ? nullptr
                    : column_data<PackedSpReductionNodeRecord>(blob_bytes, nodes_ref);
            const auto *const packed_nodes16 =
                !packed16 ? nullptr
                          : column_data<PackedSpReductionNode16Record>(blob_bytes, nodes_ref);
            const auto *const children =
                packed ? nullptr : column_data<std::uint64_t>(blob_bytes, children_ref);
            const auto *const packed_children =
                !packed ? nullptr : column_data<std::uint32_t>(blob_bytes, children_ref);
            const auto *const core_edges =
                packed ? nullptr
                       : column_data<SpReductionCoreEdgeRecord>(blob_bytes, core_edges_ref);
            const auto *const packed_core_edges =
                !packed ? nullptr
                        : column_data<PackedSpReductionCoreEdgeRecord>(blob_bytes, core_edges_ref);
            const auto *const core_nodes = column_data<std::uint32_t>(blob_bytes, core_nodes_ref);
            const auto *const input_endpoints =
                column_data<std::uint32_t>(blob_bytes, input_endpoints_ref);
            const auto *const input_edge_ids =
                column_data<std::uint32_t>(blob_bytes, input_edge_ids_ref);
            const auto *const core_node_inv =
                column_data<std::uint32_t>(blob_bytes, core_node_inv_ref);

            for (std::uint64_t i = 0; i != nodes_ref.count; ++i)
            {
                const std::size_t at = static_cast<std::size_t>(i);
                const auto kind =
                    packed16 ? ((packed_nodes16[at].kind_left & 0x80000000u) != 0u ? 2u : 1u)
                             : (packed ? packed_nodes[at].kind : nodes[at].kind);
                const std::array<std::uint8_t, 3> zero_reserved{};
                const auto reserved =
                    packed16 ? zero_reserved
                             : (packed ? packed_nodes[at].reserved : nodes[at].reserved);
                const auto left = packed16 ? packed_nodes16[at].kind_left & 0x7fffffffu
                                           : (packed ? packed_nodes[at].left : nodes[at].left);
                const auto right = packed16 ? packed_nodes16[at].right
                                            : (packed ? packed_nodes[at].right : nodes[at].right);
                const std::uint64_t children_offset =
                    packed16
                        ? packed_nodes16[at].children_offset
                        : (packed ? packed_nodes[at].children_offset : nodes[at].children_offset);
                const std::uint64_t children_count =
                    packed16
                        ? packed_nodes16[at].children_count
                        : (packed ? packed_nodes[at].children_count : nodes[at].children_count);
                if ((kind != 1u && kind != 2u) || reserved[0] != 0 || reserved[1] != 0 ||
                    reserved[2] != 0 || left >= stats.input_nodes || right >= stats.input_nodes ||
                    children_offset > children_ref.count ||
                    children_count > children_ref.count - children_offset)
                {
                    fail("has invalid SP-reduction node");
                }
            }
            for (std::uint64_t i = 0; i != children_ref.count; ++i)
            {
                const std::uint64_t child =
                    packed ? ((packed_children[static_cast<std::size_t>(i)] & 0x80000000u)
                                  ? (0x8000000000000000ull |
                                     (packed_children[static_cast<std::size_t>(i)] &
                                      packed_payload_mask))
                                  : packed_children[static_cast<std::size_t>(i)])
                           : children[static_cast<std::size_t>(i)];
                if (!sp_reduction_child_ref_ok(child, blob.input_edge_count, stats.macro_count))
                {
                    fail("has invalid SP-reduction child reference");
                }
            }
            for (std::uint64_t i = 0; i != core_edges_ref.count; ++i)
            {
                const auto source = packed ? packed_core_edges[static_cast<std::size_t>(i)].source
                                           : core_edges[static_cast<std::size_t>(i)].source;
                const auto target = packed ? packed_core_edges[static_cast<std::size_t>(i)].target
                                           : core_edges[static_cast<std::size_t>(i)].target;
                const auto stored_child =
                    packed ? packed_core_edges[static_cast<std::size_t>(i)].child : 0u;
                const std::uint64_t child =
                    packed ? ((stored_child & 0x80000000u)
                                  ? (0x8000000000000000ull | (stored_child & packed_payload_mask))
                                  : stored_child)
                           : core_edges[static_cast<std::size_t>(i)].child;
                if (source >= stats.input_nodes || target >= stats.input_nodes ||
                    !sp_reduction_child_ref_ok(child, blob.input_edge_count, stats.macro_count))
                {
                    fail("has invalid SP-reduction core edge");
                }
            }
            for (std::uint64_t i = 0; i != input_endpoints_ref.count; ++i)
            {
                if (input_endpoints[static_cast<std::size_t>(i)] >= stats.input_nodes)
                {
                    fail("has invalid SP-reduction input endpoint");
                }
            }
            for (std::uint64_t i = 0; i != input_edge_ids_ref.count; ++i)
            {
                if (input_edge_ids[static_cast<std::size_t>(i)] == invalid_id)
                {
                    fail("has invalid SP-reduction input edge id");
                }
            }
            for (std::uint64_t i = 0; i != core_nodes_ref.count; ++i)
            {
                const std::uint32_t node = core_nodes[static_cast<std::size_t>(i)];
                if (node >= stats.input_nodes)
                {
                    fail("has invalid SP-reduction core node");
                }
                if (core_node_inv_ref.count != 0u && core_node_inv[node] != i)
                {
                    fail("has inconsistent SP-reduction core-node inverse");
                }
            }
            for (std::uint64_t i = 0; i != core_node_inv_ref.count; ++i)
            {
                const std::uint32_t inv = core_node_inv[static_cast<std::size_t>(i)];
                if (inv == invalid_id)
                    continue;
                if (inv >= core_nodes_ref.count || core_nodes[static_cast<std::size_t>(inv)] != i)
                {
                    fail("has inconsistent SP-reduction core-node inverse");
                }
            }

            validate_sp_reduction_core_tree_columns(blob_bytes, blob, version, stats);
        }

        static void validate_s_membership_columns(const std::uint8_t *bytes,
                                                  const SpqrTreeBlockBlobHeaderDisk &blob,
                                                  std::uint32_t version)
        {
            if (version < membership_format_version)
                return;
            const auto &off = block_array_ref(blob, version, SpqrBlockArray::s_membership_offsets);
            const auto &ids = block_array_ref(blob, version, SpqrBlockArray::s_membership_nodes);
            if (off.count == 0u)
            {
                if (ids.count != 0u)
                    fail("has S memberships without offsets");
                return; // optional for caller built static trees
            }
            if (blob.tree_node_count == 0u)
                fail("has S memberships without static tree");
            const auto *offsets = column_data<std::uint32_t>(bytes, off);
            const auto *owners = column_data<std::uint32_t>(bytes, ids);
            validate_prefix_column(offsets, off.count, ids.count,
                                   "has invalid S membership offsets");
            const auto *types = column_data<std::uint8_t>(
                bytes, block_array_ref(blob, version, SpqrBlockArray::node_types));
            for (std::uint64_t v = 0u; v + 1u < off.count; ++v)
            {
                for (auto i = offsets[v]; i < offsets[v + 1u]; ++i)
                {
                    if (owners[i] >= blob.tree_node_count || types[owners[i]] != 0u ||
                        (i != offsets[v] && owners[i - 1u] >= owners[i]))
                        fail("has invalid or unsorted S membership owners");
                }
            }
            const auto *map_offsets = column_data<std::uint32_t>(
                bytes, block_array_ref(blob, version, SpqrBlockArray::mapping_offsets));
            const auto *mappings = column_data<std::uint32_t>(
                bytes, block_array_ref(blob, version, SpqrBlockArray::mappings));
            // Only used by the full check, not by the quick mmap load
            std::vector<std::uint8_t> matched(static_cast<std::size_t>(ids.count), 0u);
            std::uint64_t matches = 0u;
            for (std::uint32_t node = 0u; node < blob.tree_node_count; ++node)
            {
                if (types[node] != 0u)
                    continue;
                for (auto i = map_offsets[node]; i < map_offsets[node + 1u]; ++i)
                {
                    const auto v = mappings[i];
                    if (static_cast<std::uint64_t>(v) + 1u >= off.count ||
                        offsets[v] == offsets[v + 1u])
                        fail("has missing S inverse mapping");
                    const auto *first = owners + offsets[v];
                    const auto *last = owners + offsets[v + 1u];
                    const auto *found = std::lower_bound(first, last, node);
                    if (found == last || *found != node)
                        fail("has missing S membership");
                    auto &flag = matched[static_cast<std::size_t>(found - owners)];
                    if (!flag)
                    {
                        flag = 1u;
                        ++matches;
                    }
                }
            }
            if (matches != ids.count)
                fail("has extraneous S memberships");
        }

        static void validate_microtree_schema(const SpqrTreeBlockBlobHeaderDisk &blob,
                                              std::uint32_t version)
        {
            if (version < microtree_format_version)
                return;
            const auto count = [&](SpqrBlockArray a)
            { return block_array_ref(blob, version, a).count; };
            const auto slots = count(SpqrBlockArray::microtree_slots);
            const auto roots = count(SpqrBlockArray::microtree_roots);
            const auto pre = count(SpqrBlockArray::microtree_preorder);
            const auto post = count(SpqrBlockArray::microtree_postorder);
            if (!slots)
            {
                if (roots || pre || post)
                    fail("has partial microtree columns");
            }
            else if (slots != blob.tree_node_count || roots != slots || !pre || pre != post ||
                     pre >= slots || count(SpqrBlockArray::traversal_preorder) != slots ||
                     count(SpqrBlockArray::traversal_postorder) != slots)
            {
                fail("has invalid microtree column widths");
            }
        }

        static void validate_microtree_columns(const std::uint8_t *bytes,
                                               const SpqrTreeBlockBlobHeaderDisk &blob,
                                               std::uint32_t version)
        {
            if (version < microtree_format_version)
                return;
            const auto u32 = [&](SpqrBlockArray a)
            {
                const auto &r = block_array_ref(blob, version, a);
                return MappedColumn<std::uint32_t>{column_data<std::uint32_t>(bytes, r), r.count};
            };
            const auto u8 = [&](SpqrBlockArray a)
            {
                const auto &r = block_array_ref(blob, version, a);
                return MappedColumn<std::uint8_t>{column_data<std::uint8_t>(bytes, r), r.count};
            };
            validate_spqr_microtrees(
                blob.root, u8(SpqrBlockArray::node_types), u32(SpqrBlockArray::node_parents),
                u32(SpqrBlockArray::child_offsets), u32(SpqrBlockArray::children),
                u32(SpqrBlockArray::skeleton_node_counts), u32(SpqrBlockArray::skeleton_offsets),
                u32(SpqrBlockArray::traversal_preorder), u32(SpqrBlockArray::traversal_postorder),
                u32(SpqrBlockArray::microtree_slots), u8(SpqrBlockArray::microtree_roots),
                u32(SpqrBlockArray::microtree_preorder), u32(SpqrBlockArray::microtree_postorder));
        }

        static void validate_block_schema(const std::uint8_t *blob_bytes,
                                          const SpqrTreeBlockBlobHeaderDisk &blob,
                                          std::uint32_t version)
        {
            const auto ref = [&](SpqrBlockArray array) -> const SpqrViewArrayRefDisk &
            { return array_ref(blob, version, static_cast<std::size_t>(array)); };
            validate_navigation_schema(blob, version);
            validate_microtree_schema(blob, version);

            if ((blob.reserved & ~flags_for_version(version)) != 0u)
            {
                fail("has unsupported block flags");
            }
            const std::uint64_t tree_nodes = blob.tree_node_count;
            const std::uint64_t input_edges_count = blob.input_edge_count;
            if (tree_nodes > std::numeric_limits<std::uint32_t>::max() ||
                input_edges_count > std::numeric_limits<std::uint32_t>::max())
            {
                fail("has v2-incompatible local counts");
            }
            if (tree_nodes == 0)
            {
                for (std::size_t i = 0; i != array_count_for_version(version); ++i)
                {
                    const bool is_sp_reduction_array =
                        version >= snapshot_format_version &&
                        i >= static_cast<std::size_t>(SpqrBlockArray::sp_reduction_nodes) &&
                        i <= static_cast<std::size_t>(
                                 SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts);
                    if (!is_sp_reduction_array && array_ref(blob, version, i).count != 0)
                    {
                        fail("has non-empty static arrays for a snapshot-only block");
                    }
                }
                validate_sp_reduction_columns(blob_bytes, blob, version);
                return;
            }

            const std::uint64_t prefix_count =
                checked_add(tree_nodes, 1, "has invalid tree prefixes");
            if (ref(SpqrBlockArray::node_types).count != tree_nodes ||
                ref(SpqrBlockArray::node_parents).count != tree_nodes ||
                ref(SpqrBlockArray::skeleton_node_counts).count != tree_nodes ||
                ref(SpqrBlockArray::child_offsets).count != prefix_count ||
                ref(SpqrBlockArray::skeleton_offsets).count != prefix_count ||
                ref(SpqrBlockArray::mapping_offsets).count != prefix_count ||
                ref(SpqrBlockArray::edge_to_tree_node).count != input_edges_count)
            {
                fail("has inconsistent core tree columns");
            }

            const auto *const child_offsets =
                column_data<std::uint32_t>(blob_bytes, ref(SpqrBlockArray::child_offsets));
            validate_prefix_column(child_offsets, prefix_count, ref(SpqrBlockArray::children).count,
                                   "has invalid child offsets");
            const auto *const skeleton_offsets =
                column_data<std::uint32_t>(blob_bytes, ref(SpqrBlockArray::skeleton_offsets));
            validate_prefix_column(skeleton_offsets, prefix_count,
                                   ref(SpqrBlockArray::skeleton_edges).count,
                                   "has invalid skeleton offsets");
            const auto *const mapping_offsets =
                column_data<std::uint32_t>(blob_bytes, ref(SpqrBlockArray::mapping_offsets));
            validate_prefix_column(mapping_offsets, prefix_count,
                                   ref(SpqrBlockArray::mappings).count,
                                   "has invalid mapping offsets");

            const auto *const parents =
                column_data<std::uint32_t>(blob_bytes, ref(SpqrBlockArray::node_parents));
            const auto *const children =
                column_data<std::uint32_t>(blob_bytes, ref(SpqrBlockArray::children));
            for (std::uint64_t i = 0; i != tree_nodes; ++i)
            {
                if (parents[static_cast<std::size_t>(i)] != invalid_id &&
                    parents[static_cast<std::size_t>(i)] >= tree_nodes)
                {
                    fail("has invalid tree parents");
                }
            }
            for (std::uint64_t i = 0; i != ref(SpqrBlockArray::children).count; ++i)
            {
                if (children[static_cast<std::size_t>(i)] >= tree_nodes)
                {
                    fail("has invalid tree children");
                }
            }

            const auto *const edge_owners =
                column_data<std::uint32_t>(blob_bytes, ref(SpqrBlockArray::edge_to_tree_node));
            for (std::uint64_t i = 0; i != input_edges_count; ++i)
            {
                const std::uint32_t owner = edge_owners[static_cast<std::size_t>(i)];
                if (owner != invalid_id && owner >= tree_nodes)
                {
                    fail("has invalid input edge owners");
                }
            }

            validate_s_membership_columns(blob_bytes, blob, version);
            validate_microtree_columns(blob_bytes, blob, version);
            validate_sp_reduction_columns(blob_bytes, blob, version);
        }

        static void validate_block_schema_shallow(const SpqrTreeBlockBlobHeaderDisk &blob,
                                                  std::uint32_t version)
        {
            validate_microtree_schema(blob, version);
            const auto ref = [&](SpqrBlockArray array) -> const SpqrViewArrayRefDisk &
            { return array_ref(blob, version, static_cast<std::size_t>(array)); };
            validate_navigation_schema(blob, version);

            if ((blob.reserved & ~flags_for_version(version)) != 0u)
            {
                fail("has unsupported block flags");
            }
            const std::uint64_t tree_nodes = blob.tree_node_count;
            const std::uint64_t input_edges_count = blob.input_edge_count;
            if (tree_nodes > std::numeric_limits<std::uint32_t>::max() ||
                input_edges_count > std::numeric_limits<std::uint32_t>::max())
            {
                fail("has v2-incompatible local counts");
            }
            if (tree_nodes == 0)
            {
                for (std::size_t i = 0; i != array_count_for_version(version); ++i)
                {
                    const bool is_sp_reduction_array =
                        version >= snapshot_format_version &&
                        i >= static_cast<std::size_t>(SpqrBlockArray::sp_reduction_nodes) &&
                        i <= static_cast<std::size_t>(
                                 SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts);
                    if (!is_sp_reduction_array && array_ref(blob, version, i).count != 0)
                    {
                        fail("has non-empty static arrays for a snapshot-only block");
                    }
                }
                return;
            }

            const std::uint64_t prefix_count =
                checked_add(tree_nodes, 1, "has invalid tree prefixes");
            if (ref(SpqrBlockArray::node_types).count != tree_nodes ||
                ref(SpqrBlockArray::node_parents).count != tree_nodes ||
                ref(SpqrBlockArray::skeleton_node_counts).count != tree_nodes ||
                ref(SpqrBlockArray::child_offsets).count != prefix_count ||
                ref(SpqrBlockArray::skeleton_offsets).count != prefix_count ||
                ref(SpqrBlockArray::mapping_offsets).count != prefix_count ||
                ref(SpqrBlockArray::edge_to_tree_node).count != input_edges_count)
            {
                fail("has inconsistent core tree columns");
            }
        }

        static void validate_navigation_schema(const SpqrTreeBlockBlobHeaderDisk &blob,
                                               std::uint32_t version)
        {
            if (version < navigation_format_version)
                return;
            const auto &pre = array_ref(
                blob, version, static_cast<std::size_t>(SpqrBlockArray::traversal_preorder));
            for (const auto array :
                 {SpqrBlockArray::traversal_preorder, SpqrBlockArray::traversal_postorder,
                  SpqrBlockArray::parent_edge, SpqrBlockArray::parent_twin_edge})
            {
                const auto size = array_ref(blob, version, static_cast<std::size_t>(array)).count;
                if (size != pre.count || (size != 0u && size != blob.tree_node_count))
                    fail("has inconsistent generic navigation columns");
            }
        }

        static void validate_layout(const std::uint8_t *header_bytes,
                                    const SpqrViewHeaderDisk &header, bool full_validate)
        {
            if (header.version != format_version)
            {
                fail("has an unsupported layout version");
            }
            if ((header.flags & has_static_tree_flag) == 0 ||
                (header.flags & ~has_static_tree_flag) != 0)
            {
                fail("has unsupported flags");
            }
            if (header.block_catalog.count != header.tree_block_count)
            {
                fail("has an inconsistent tree-block count");
            }
            validate_ref(header.block_catalog, header.total_bytes, sizeof(SpqrTreeBlockRecord),
                         alignof(SpqrTreeBlockRecord), "has an invalid block catalogue");

            const auto *const records = header.block_catalog.count == 0
                                            ? nullptr
                                            : reinterpret_cast<const SpqrTreeBlockRecord *>(
                                                  header_bytes + header.block_catalog.offset);
            std::uint32_t previous_block = 0;
            std::uint64_t previous_blob_end = checked_add(
                header.block_catalog.offset,
                checked_multiply(header.block_catalog.count, sizeof(SpqrTreeBlockRecord),
                                 "has an invalid block catalogue size"),
                "has an invalid block catalogue end");
            const std::uint64_t blob_header_bytes = blob_header_bytes_for_version(header.version);
            const std::size_t mapped_array_count = array_count_for_version(header.version);
            for (std::uint64_t block_index = 0; block_index != header.block_catalog.count;
                 ++block_index)
            {
                const SpqrTreeBlockRecord &block = records[static_cast<std::size_t>(block_index)];
                if (block.block == invalid_id || block.reserved != 0)
                {
                    fail("has an invalid block catalogue entry");
                }
                if (block_index != 0 && block.block <= previous_block)
                {
                    fail("has an unsorted block catalogue");
                }
                previous_block = block.block;
                if (block.blob_size == 0)
                    continue;
                if (block.blob_offset % alignof(SpqrViewHeaderDisk) != 0 ||
                    block.blob_size % alignof(SpqrViewHeaderDisk) != 0 ||
                    block.blob_offset < previous_blob_end || block.blob_size < blob_header_bytes ||
                    !contains_range(block.blob_offset, block.blob_size, header.total_bytes))
                {
                    fail("has an invalid block blob");
                }
                previous_blob_end = checked_add(block.blob_offset, block.blob_size,
                                                "has an invalid block blob end");
                const auto *const blob_bytes = header_bytes + block.blob_offset;
                const auto *const blob =
                    reinterpret_cast<const SpqrTreeBlockBlobHeaderDisk *>(blob_bytes);
                if ((blob->reserved & ~flags_for_version(header.version)) != 0u ||
                    (blob->tree_node_count == 0 && blob->root != invalid_id) ||
                    (blob->tree_node_count != 0 && blob->root >= blob->tree_node_count))
                {
                    fail("has an invalid block blob header");
                }
                for (std::size_t i = 0; i != mapped_array_count; ++i)
                {
                    const auto array = static_cast<SpqrBlockArray>(i);
                    const auto &ref = array_ref(*blob, header.version, i);
                    validate_ref(ref, block.blob_size,
                                 element_size(array, header.version, blob->reserved),
                                 element_alignment(array, header.version, blob->reserved),
                                 "has an invalid block array");
                }
                std::uint64_t previous_array_end = blob_header_bytes;
                for (std::size_t i = 0; i != mapped_array_count; ++i)
                {
                    const auto &ref = array_ref(*blob, header.version, i);
                    if (ref.count == 0)
                        continue;
                    const auto array = static_cast<SpqrBlockArray>(i);
                    const std::uint64_t column_bytes = checked_multiply(
                        ref.count, element_size(array, header.version, blob->reserved),
                        "has an invalid block array size");
                    if (ref.offset < previous_array_end)
                    {
                        fail("has overlapping block arrays");
                    }
                    previous_array_end =
                        checked_add(ref.offset, column_bytes, "has an invalid block array end");
                }
                if (full_validate)
                {
                    validate_block_schema(blob_bytes, *blob, header.version);
                }
                else
                {
                    validate_block_schema_shallow(*blob, header.version);
                }
            }
        }

        const std::uint8_t *header_bytes_ = nullptr;
        const SpqrViewHeaderDisk *header_ = nullptr;
    };

}

// Reads a mapped topology section in place. Keep the bytes alive while it is used
namespace spqr_partition_index
{
    namespace topology_view
    {

        using spqr_view::topology_section_type;

        inline constexpr std::array<char, 8> magic = {'B', 'F', 'T', 'O', 'P', 'O', 'L', 'G'};
        inline constexpr std::uint32_t format_version_v1 = 1;
        inline constexpr std::uint32_t format_version = 2;
        // Format 3 keeps the header, array order and 8 byte alignment of format 2, but packs three columns.
        // edge_records hold u32 source, u32 target and u32 (source_edge_id | orientation<<30).
        // csr_offsets are u32, and csr_arcs hold u32 neighbor and u32 (edge | self_loop_flags<<30).
        // Format 2 is written instead when ids >= 2^30 or offsets do not fit in 32 bits
        inline constexpr std::uint32_t format_version_v3 = 3;
        inline constexpr std::uint32_t invalid_id = std::numeric_limits<std::uint32_t>::max();

        inline constexpr std::uint64_t has_components_flag = 1ull << 0;
        inline constexpr std::uint64_t has_nodes_flag = 1ull << 1;
        inline constexpr std::uint64_t has_edges_flag = 1ull << 2;
        inline constexpr std::uint64_t has_component_csr_flag = 1ull << 3;
        inline constexpr std::uint64_t has_block_input_order_flag = 1ull << 4;
        inline constexpr std::uint64_t has_cut_incidence_flag = 1ull << 5;
        inline constexpr std::uint64_t has_self_loop_incidences_flag = 1ull << 6;
        // Optional per node flags (tip, cut, bad block), so a reload does not rescan every block
        inline constexpr std::uint64_t has_snarl_ready_node_metadata_flag = 1ull << 7;
        // Optional degree code for each node, so reload can rebuild plus and minus degrees without a scan
        inline constexpr std::uint64_t has_block_node_degree_codes_flag = 1ull << 8;
        // Optional per vertex counts of edges on each side. Describes the graph only, not results
        inline constexpr std::uint64_t has_exact_block_degrees_flag = 1ull << 9;
        inline constexpr std::uint64_t required_header_flags =
            has_components_flag | has_nodes_flag | has_edges_flag | has_component_csr_flag |
            has_block_input_order_flag | has_cut_incidence_flag;
        inline constexpr std::uint64_t known_header_flags =
            required_header_flags | has_self_loop_incidences_flag |
            has_snarl_ready_node_metadata_flag | has_block_node_degree_codes_flag |
            has_exact_block_degrees_flag;

        inline constexpr std::uint32_t node_tip_flag = 1u << 0;
        inline constexpr std::uint32_t node_cut_flag = 1u << 1;
        inline constexpr std::uint32_t node_trash_flag = 1u << 2;
        inline constexpr std::uint32_t allowed_node_flags =
            node_tip_flag | node_cut_flag | node_trash_flag;
        inline constexpr std::uint32_t node_snarl_ready_valid_mask = 1u << 31;
        inline constexpr std::uint32_t node_snarl_ready_bad_class_shift = 29;
        inline constexpr std::uint32_t node_snarl_ready_bad_class_mask =
            3u << node_snarl_ready_bad_class_shift;
        inline constexpr std::uint32_t node_snarl_ready_last_bad_mask =
            (1u << node_snarl_ready_bad_class_shift) - 1u;

        inline constexpr std::uint8_t block_node_degree_saturated_max = 3u;
        inline constexpr std::uint8_t block_node_degree_plus_mask = 0x03u;
        inline constexpr std::uint8_t block_node_degree_minus_shift = 2u;
        inline constexpr std::uint8_t block_node_degree_minus_mask =
            static_cast<std::uint8_t>(0x03u << block_node_degree_minus_shift);

        inline constexpr std::uint8_t decode_block_node_degree_plus(std::uint8_t code) noexcept
        {
            return static_cast<std::uint8_t>(code & block_node_degree_plus_mask);
        }

        inline constexpr std::uint8_t decode_block_node_degree_minus(std::uint8_t code) noexcept
        {
            return static_cast<std::uint8_t>((code & block_node_degree_minus_mask) >>
                                             block_node_degree_minus_shift);
        }

        inline constexpr std::uint8_t arc_self_loop_first_flag = 1u << 0;
        inline constexpr std::uint8_t arc_self_loop_second_flag = 1u << 1;
        inline constexpr std::uint8_t allowed_arc_flags =
            arc_self_loop_first_flag | arc_self_loop_second_flag;

        // Offsets count from the start of the aligned TopologyViewHeaderDisk
        struct TopologyViewArrayRefDisk
        {
            std::uint64_t offset = 0;
            std::uint64_t count = 0;
        };

        // Lets the topology data be used in place even when the enclosing file does not align it
        struct TopologyViewPreambleDisk
        {
            std::array<char, 8> magic{};
            std::uint32_t version = 0;
            std::uint32_t header_offset = 0;
        };

        enum class TopologyViewArray : std::uint32_t
        {
            components = 0,
            node_records,
            edge_records,
            csr_offsets,
            csr_arcs,
            blocks,
            block_nodes,
            block_node_degree_codes,
            block_input_edge_ids,
            block_input_orientations,
            block_input_endpoints,
            cuts,
            cut_incidences,
            count
        };

        inline constexpr std::size_t topology_view_array_count =
            static_cast<std::size_t>(TopologyViewArray::count);

        struct alignas(8) TopologyViewHeaderDisk
        {
            std::array<char, 8> magic{};
            std::uint32_t version = 0;
            std::uint32_t header_bytes = 0;
            std::uint64_t total_bytes = 0;
            std::uint64_t shard_index = 0;
            std::uint64_t shard_offset = 0;
            std::uint64_t shard_size = 0;
            std::uint64_t flags = 0;
            std::uint64_t component_count = 0;
            std::uint64_t node_count = 0;
            std::uint64_t edge_count = 0;
            std::uint64_t block_count = 0;
            std::uint64_t arc_count = 0;
            std::uint64_t cut_count = 0;
            std::uint64_t cut_incidence_count = 0;
            std::array<TopologyViewArrayRefDisk, topology_view_array_count> arrays{};
        };

        struct TopologyComponentRecord
        {
            std::uint64_t node_begin = 0;
            std::uint64_t node_end = 0;
            std::uint64_t edge_begin = 0;
            std::uint64_t edge_end = 0;
            std::uint64_t block_begin = 0;
            std::uint64_t block_end = 0;
            std::uint64_t cut_begin = 0;
            std::uint64_t cut_end = 0;
        };

        struct TopologyNodeRecord
        {
            std::uint32_t flags = 0;
            // with the snarl flag, bit 31 = valid, bits 29-30 = bad block count (0, 1, 2+)
            // bits 0-28 = last bad block when the count is 1, otherwise zero
            std::uint32_t reserved = 0;
        };

        struct TopologyEdgeRecord
        {
            std::uint32_t source = invalid_id;
            std::uint32_t target = invalid_id;
            std::uint32_t source_edge_id = invalid_id;
            std::uint8_t orientation = 0;
            std::uint8_t reserved0 = 0;
            std::uint8_t reserved1 = 0;
            std::uint8_t reserved2 = 0;
        };

        // The source node is the CSR row. A self loop has two records, told apart by a flag
        struct TopologyArcRecord
        {
            std::uint32_t neighbor = invalid_id;
            std::uint32_t edge = invalid_id;
            std::uint8_t flags = 0;
            std::uint8_t reserved0 = 0;
            std::uint8_t reserved1 = 0;
            std::uint8_t reserved2 = 0;
        };

        // endpoints are indices into the block's node range, not section node ids
        struct TopologyEndpointRecord
        {
            std::uint32_t source = invalid_id;
            std::uint32_t target = invalid_id;
        };

        // Ranges into the shared block columns. Input edges keep the order they were built in
        struct TopologyBlockRecord
        {
            std::uint32_t block = invalid_id;
            std::uint32_t component = invalid_id;
            std::uint64_t node_begin = 0;
            std::uint64_t node_end = 0;
            std::uint64_t input_edge_begin = 0;
            std::uint64_t input_edge_end = 0;
        };

        struct TopologyCutRecord
        {
            std::uint32_t node = invalid_id;
            std::uint32_t component = invalid_id;
            std::uint64_t incidence_begin = 0;
            std::uint64_t incidence_end = 0;
        };

        struct TopologyCutIncidenceRecord
        {
            std::uint32_t block = invalid_id;
            std::uint32_t block_local = invalid_id;
        };

        static_assert(sizeof(TopologyViewArrayRefDisk) == 16,
                      "TOPOLOGY array references must be stable");
        static_assert(sizeof(TopologyViewPreambleDisk) == 16, "TOPOLOGY preamble must be stable");
        static_assert(sizeof(TopologyComponentRecord) == 64,
                      "TOPOLOGY component records must be stable");
        static_assert(sizeof(TopologyNodeRecord) == 8, "TOPOLOGY node records must be stable");
        static_assert(sizeof(TopologyEdgeRecord) == 16, "TOPOLOGY edge records must be stable");
        static_assert(sizeof(TopologyArcRecord) == 12, "TOPOLOGY CSR arcs must be stable");
        static_assert(sizeof(TopologyEndpointRecord) == 8,
                      "TOPOLOGY endpoint records must be stable");
        static_assert(sizeof(TopologyBlockRecord) == 40, "TOPOLOGY block records must be stable");
        static_assert(sizeof(TopologyCutRecord) == 24, "TOPOLOGY cut records must be stable");
        static_assert(sizeof(TopologyCutIncidenceRecord) == 8,
                      "TOPOLOGY cut incidences must be stable");

        struct TopologyViewData
        {
            std::uint64_t shard_index = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t shard_offset = 0;
            std::uint64_t shard_size = 0;
            std::uint64_t flags = 0;

            std::vector<TopologyComponentRecord> components;
            std::vector<TopologyNodeRecord> nodes;
            std::vector<TopologyEdgeRecord> edges;
            std::vector<std::uint64_t> csr_offsets;
            std::vector<TopologyArcRecord> csr_arcs;

            std::vector<TopologyBlockRecord> blocks;
            std::vector<std::uint32_t> block_nodes;
            std::vector<std::uint8_t> block_node_degree_codes;
            std::vector<std::uint32_t> block_input_edge_ids;
            std::vector<std::uint8_t> block_input_orientations;
            std::vector<TopologyEndpointRecord> block_input_endpoints;

            std::vector<TopologyCutRecord> cuts;
            std::vector<TopologyCutIncidenceRecord> cut_incidences;
        };

        void validate_topology_view_data(const TopologyViewData &data);
        void write_topology_view(std::ostream &out, const TopologyViewData &data);

        // Each callback must write values * element_size(array) bytes, no more and no less
        struct TopologyViewStreamColumn
        {
            std::uint64_t values = 0;
            void (*write)(std::ostream &out, const void *context, std::uint64_t bytes) = nullptr;
            const void *context = nullptr;
        };

        struct TopologyViewStreamData
        {
            std::uint64_t shard_index = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t shard_offset = 0;
            std::uint64_t shard_size = 0;
            std::uint64_t flags = 0;

            std::array<TopologyViewStreamColumn, topology_view_array_count> columns{};
        };

        void validate_topology_view_stream_data(const TopologyViewStreamData &data);
        void write_topology_view(std::ostream &out, const TopologyViewStreamData &data);

        // Graph arrays go in data(). Add blocks one at a time and free each one after
        struct TopologyViewBlockColumns
        {
            std::uint32_t component = 0;

            const std::uint32_t *nodes = nullptr;
            std::uint64_t node_count = 0;
            // optional, and if missing but the flag is on, zero codes are added
            const std::uint8_t *block_node_degree_codes = nullptr;

            const std::uint32_t *input_edge_ids = nullptr;
            const std::uint8_t *input_orientations = nullptr;
            const TopologyEndpointRecord *input_endpoints = nullptr;
            std::uint64_t input_edge_count = 0;
        };

        class TopologyViewBuilder final
        {
          public:
            TopologyViewBuilder() = default;

            TopologyViewData &begin(std::uint64_t flags = 0);
            TopologyViewData &begin_from(TopologyViewData seed);
            void set_shard_binding(std::uint64_t shard_index, std::uint64_t shard_offset,
                                   std::uint64_t shard_size);
            void set_flags(std::uint64_t flags);

            TopologyViewData &data();
            const TopologyViewData &data() const;

            void reserve_blocks(std::uint64_t block_count, std::uint64_t block_node_count = 0,
                                std::uint64_t block_input_edge_count = 0);
            std::uint32_t append_block(const TopologyViewBlockColumns &block);

            void validate_ready_to_write() const;
            TopologyViewData finish();

          private:
            void require_active() const;

            TopologyViewData data_{};
            bool active_ = false;
        };

        // keeps each column in a temp file, for builders that cannot hold it all in RAM
        class SpooledTopologyViewCollector final
        {
          public:
            // The caller gives the temp folder. It is checked, and files are created with mode 0600
            explicit SpooledTopologyViewCollector(const std::string &spool_directory);
            ~SpooledTopologyViewCollector();

            SpooledTopologyViewCollector(const SpooledTopologyViewCollector &) = delete;
            SpooledTopologyViewCollector &operator=(const SpooledTopologyViewCollector &) = delete;
            SpooledTopologyViewCollector(SpooledTopologyViewCollector &&) noexcept;
            SpooledTopologyViewCollector &operator=(SpooledTopologyViewCollector &&) noexcept;

            void set_shard_binding(std::uint64_t shard_index, std::uint64_t shard_offset,
                                   std::uint64_t shard_size) noexcept;
            void set_flags(std::uint64_t flags);
            std::uint64_t flags() const noexcept;
            std::uint64_t count(TopologyViewArray array) const;
            void reset();

            void append_component(const TopologyComponentRecord &record);
            void append_node(const TopologyNodeRecord &record);
            void append_edge(const TopologyEdgeRecord &record);
            void append_csr_offset(std::uint64_t offset);
            void append_csr_arc(const TopologyArcRecord &record);
            void append_block(const TopologyBlockRecord &record);
            void append_block_node(std::uint32_t node);
            void append_block_node_degree_code(std::uint8_t code);
            void append_block_input_edge_id(std::uint32_t edge_id);
            void append_block_input_orientation(std::uint8_t orientation);
            void append_block_input_endpoint(const TopologyEndpointRecord &record);
            void append_block_input_edge(std::uint32_t edge_id, std::uint8_t orientation,
                                         const TopologyEndpointRecord &endpoints);
            void append_cut(const TopologyCutRecord &record);
            void append_cut_incidence(const TopologyCutIncidenceRecord &record);

            TopologyViewStreamData stream_data() const;
            void validate() const;
            void write(std::ostream &out) const;

          private:
            class Impl;
            Impl &impl();
            const Impl &impl() const;

            std::unique_ptr<Impl> impl_;
        };

        // Just a pointer and a count. The mapped bytes must outlive it
        template <class T> struct MappedColumn
        {
            const T *data = nullptr;
            std::uint64_t size = 0;

            const T &at(std::uint64_t index) const
            {
                if (index >= size)
                    throw std::out_of_range("TOPOLOGY column index");
                return data[static_cast<std::size_t>(index)];
            }

            bool empty() const noexcept { return size == 0; }
        };

        // Format 2 reads records in place. Format 3 unpacks one record per call, with no allocation
        struct MappedTopologyEdgeColumn
        {
            const TopologyEdgeRecord *data = nullptr;
            const void *packed_data = nullptr;
            std::uint64_t size = 0;

            TopologyEdgeRecord at(std::uint64_t index) const;
            bool empty() const noexcept { return size == 0; }
        };

        struct MappedTopologyCsrOffsetColumn
        {
            const std::uint64_t *data = nullptr;
            const void *packed_data = nullptr;
            std::uint64_t size = 0;

            std::uint64_t at(std::uint64_t index) const;
            bool empty() const noexcept { return size == 0; }
        };

        struct MappedTopologyArcColumn
        {
            const TopologyArcRecord *data = nullptr;
            const void *packed_data = nullptr;
            std::uint64_t size = 0;

            TopologyArcRecord at(std::uint64_t index) const;
            bool empty() const noexcept { return size == 0; }
        };

        struct MappedExactBlockDegrees
        {
            const void *data = nullptr;
            std::uint64_t size = 0;
            std::uint32_t word_bytes = 0;
            bool empty() const noexcept { return size == 0; }
            std::array<std::uint64_t, 2> at(std::uint64_t index) const
            {
                if (index >= size || data == nullptr)
                    throw std::out_of_range("exact block degree index");
                if (word_bytes == 4u)
                {
                    const auto *pair = static_cast<const std::uint32_t *>(data) + 2u * index;
                    return {pair[0], pair[1]};
                }
                if (word_bytes != 8u)
                    throw std::logic_error("exact block degree width");
                const auto *pair = static_cast<const std::uint64_t *>(data) + 2u * index;
                return {pair[0], pair[1]};
            }
        };

        struct LiveTopologyLogicalBinding
        {
            std::uint64_t shard_index = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t global_node_count = 0;
            std::uint64_t global_node_begin = 0;
            ShardCounts counts{};
            MappedColumn<std::uint64_t> local_to_global{};
        };

        namespace binding_detail
        {
            // Gives each topology view a unique id, for both 32 and 64 bit readers. Never stored in a file
            std::uint64_t next_id();
        }

        class MappedTopologyView
        {
          public:
            MappedTopologyView() = default;

            static const SectionDescriptor *find_section(const Reader &reader,
                                                         std::uint64_t shard_index);
            static MappedTopologyView bind(const void *mapped_file, std::uint64_t mapped_file_size,
                                           const SectionDescriptor &section,
                                           const ShardDescriptor &shard,
                                           std::uint64_t expected_shard_index);
            // Reads the caller's arrays, so the data and its id map must stay alive.
            // Runs a slow full check, so call it once per index part before the workers start, then share it
            static MappedTopologyView bind_owned_once(const TopologyViewData &data,
                                                      const LiveTopologyLogicalBinding &binding);
            static std::optional<MappedTopologyView> try_bind(const void *mapped_file,
                                                              std::uint64_t mapped_file_size,
                                                              const Reader &reader,
                                                              std::uint64_t shard_index);

            bool valid() const noexcept { return header_ != nullptr || use_header_storage_; }
            // Copies share this id. Each new bind gets a new id, even at the same address
            std::uint64_t binding_id() const noexcept { return binding_id_; }
            bool physical_binding() const noexcept { return !live_logical_binding_; }
            std::uint64_t logical_global_node_count() const;
            std::uint64_t logical_global_node_begin() const;
            MappedColumn<std::uint64_t> logical_local_to_global() const;
            const TopologyViewHeaderDisk &header() const;
            const SectionDescriptor &section() const;
            const ShardDescriptor &shard() const;
            const ShardCounts &counts() const noexcept { return shard_.counts; }

            bool identity_mapping() const noexcept { return identity_mapping_; }
            std::uint64_t global_node(std::uint64_t local_node) const;

            MappedColumn<TopologyComponentRecord> components() const;
            MappedColumn<TopologyNodeRecord> nodes() const;
            MappedTopologyEdgeColumn edges() const;
            MappedTopologyCsrOffsetColumn csr_offsets() const;
            MappedTopologyArcColumn csr_arcs() const;
            MappedColumn<TopologyBlockRecord> blocks() const;
            MappedColumn<std::uint32_t> block_nodes() const;
            MappedColumn<std::uint8_t> block_node_degree_codes() const;
            MappedExactBlockDegrees exact_block_degrees() const noexcept { return exact_degrees_; }
            MappedColumn<std::uint32_t> block_input_edge_ids() const;
            MappedColumn<std::uint8_t> block_input_orientations() const;
            MappedColumn<TopologyEndpointRecord> block_input_endpoints() const;
            MappedColumn<TopologyCutRecord> cuts() const;
            MappedColumn<TopologyCutIncidenceRecord> cut_incidences() const;
            // call after the last reader and before the caller frees the column, because reads then fail
            void forget_owned_column(TopologyViewArray array);

          private:
            struct OwnedColumnRef
            {
                const void *data = nullptr;
                std::uint64_t size = 0;
            };

            template <class T> MappedColumn<T> column(TopologyViewArray array) const
            {
                if (!valid())
                    throw std::runtime_error("TOPOLOGY is not bound");
                const std::size_t index = static_cast<std::size_t>(array);
                if (use_owned_columns_)
                {
                    const auto &owned = owned_columns_[index];
                    return {static_cast<const T *>(owned.data), owned.size};
                }
                const auto &hdr = header();
                const auto &ref = hdr.arrays[index];
                const std::uint8_t *const first = header_bytes_ + ref.offset;
                return {reinterpret_cast<const T *>(first), ref.count};
            }

            const std::uint8_t *file_bytes_ = nullptr;
            std::uint64_t file_size_ = 0;
            SectionDescriptor section_{};
            ShardDescriptor shard_{};
            const std::uint8_t *header_bytes_ = nullptr;
            const std::uint8_t *mapping_bytes_ = nullptr;
            const std::uint64_t *mapping_words_ = nullptr;
            const TopologyViewHeaderDisk *header_ = nullptr;
            TopologyViewHeaderDisk header_storage_{};
            std::array<OwnedColumnRef, topology_view_array_count> owned_columns_{};
            bool use_header_storage_ = false;
            bool use_owned_columns_ = false;
            std::uint64_t mapping_count_ = 0;
            std::uint64_t global_node_count_ = 0;
            std::uint64_t global_node_begin_ = 0;
            bool identity_mapping_ = false;
            bool live_logical_binding_ = false;
            MappedExactBlockDegrees exact_degrees_{};
            std::uint64_t binding_id_ = 0u;
        };

        // Identity of the open topology data. Block callbacks check they all see the same one
        // Holds only addresses and numbers, not a pointer, so it can be cleared later
        class LiveTopologyFacadeIdentity
        {
          public:
            void capture_once(const MappedTopologyView &facade, std::uint64_t expected_shard_index,
                              std::uint64_t expected_global_node_count);
            void require_same(const MappedTopologyView &facade) const;
            void release_after_join();
            bool active() const noexcept { return active_; }

          private:
            std::array<const void *, topology_view_array_count> column_data_{};
            std::array<std::uint64_t, topology_view_array_count> column_sizes_{};
            const std::uint64_t *mapping_data_ = nullptr;
            std::uint64_t mapping_count_ = 0;
            std::uint64_t shard_index_ = 0;
            std::uint64_t global_node_count_ = 0;
            std::uint64_t global_node_begin_ = 0;
            bool active_ = false;
        };

        // Writes columns that were already checked. Uses format version 3 when that loses nothing
        void write_topology_view_owned_validated(std::ostream &out, const TopologyViewData &data,
                                                 const MappedTopologyView &validated,
                                                 std::uint64_t shard_index,
                                                 std::uint64_t shard_offset,
                                                 std::uint64_t shard_size);

    }
}

// Read only access to one SPQR tree block in the mapped file, without copying
namespace spqr_partition_index::spqr_view
{
    class BorrowedSpqrTree;
    class CompactSpqrTree;
}

namespace haplobubble
{
    struct GenericSpqrTreeView;
    GenericSpqrTreeView
    borrow_generic_spqr_tree(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree);
}

namespace spqr_partition_index::spqr_view
{

    // read only span that doesn't own its bytes, and it must not outlive the mapped file
    template <class T> class BorrowedSpqrSpan
    {
      public:
        constexpr BorrowedSpqrSpan() noexcept = default;

        constexpr BorrowedSpqrSpan(const T *data, std::uint64_t size) noexcept
            : data_(data), size_(size)
        {
        }

        const T *data() const noexcept { return data_; }
        std::uint64_t size() const noexcept { return size_; }
        bool empty() const noexcept { return size_ == 0; }

        const T *begin() const noexcept { return data_; }
        const T *end() const noexcept
        {
            return data_ == nullptr || size_ == 0 ? data_ : data_ + static_cast<std::size_t>(size_);
        }

        const T &at(std::uint64_t index) const
        {
            if (data_ == nullptr || index >= size_)
            {
                throw std::out_of_range("borrowed SPQRVIEW span index");
            }
            return data_[static_cast<std::size_t>(index)];
        }

        BorrowedSpqrSpan subspan(std::uint64_t begin_index, std::uint64_t end_index) const
        {
            if (begin_index > end_index || end_index > size_)
            {
                throw std::out_of_range("borrowed SPQRVIEW span range");
            }
            if (data_ == nullptr)
            {
                if (begin_index == 0 && end_index == 0)
                    return {};
                throw std::out_of_range("borrowed SPQRVIEW span data");
            }
            return {data_ + static_cast<std::size_t>(begin_index), end_index - begin_index};
        }

      private:
        const T *data_ = nullptr;
        std::uint64_t size_ = 0;
    };

    template <> class BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>
    {
      public:
        BorrowedSpqrSpan() noexcept = default;
        BorrowedSpqrSpan(const SpqrSkeletonEdgeRecord *data, std::uint64_t size,
                         const PackedSpqrSkeletonEdgeRecord *packed = nullptr,
                         const std::uint32_t *triangle = nullptr, std::uint32_t triangle_begin = 0u,
                         std::uint32_t parallel_node = invalid_id) noexcept
            : column_{data, size, packed}, recipe_(reinterpret_cast<std::uintptr_t>(triangle)),
              triangle_begin_(triangle_begin), parallel_node_(parallel_node)
        {
        }
        const SpqrSkeletonEdgeRecord *data() const noexcept { return column_.data; }
        const PackedSpqrSkeletonEdgeRecord *packed_data() const noexcept { return column_.packed; }
        bool native_rigid_backed() const noexcept { return native_reader() != nullptr; }
        std::uint64_t size() const noexcept { return column_.size; }
        bool empty() const noexcept { return column_.empty(); }
        SpqrSkeletonEdgeRecord at(std::uint64_t index) const
        {
            if (const auto *reader = native_reader())
            {
                if (index >= size())
                    throw std::out_of_range("native rigid edge index");
                SpCompressNativeRigidEdge edge{};
                if (!sp_compress_native_rigid_reader_edge_ffi(
                        reader, static_cast<std::uint32_t>(triangle_begin_ + index), &edge))
                    throw std::runtime_error("invalid native rigid edge recipe");
                return {edge.source,     edge.target,         edge.real_edge,
                        edge.virtual_id, edge.twin_tree_node, edge.twin_edge_index};
            }
            const std::uint32_t *const recipe = triangle();
            if (!recipe)
                return column_.at(index);
            if (index >= size())
                throw std::out_of_range("macro triangle edge");
            if (triangle_begin_ & parallel_recipe_flag)
                return parallel_edge(recipe, parallel_node_, (triangle_begin_ >> 29u) & 3u,
                                     (triangle_begin_ & ((1u << 29u) - 1u)) + index);
            const auto edge = triangle_begin_ + index;
            if (edge < 2u)
                return {static_cast<std::uint32_t>(edge),
                        static_cast<std::uint32_t>(edge + 1u),
                        recipe[3u + edge],
                        invalid_id,
                        invalid_id,
                        invalid_id};
            return {0u, 2u, invalid_id, recipe[7], recipe[5], recipe[6]};
        }
        BorrowedSpqrSpan subspan(std::uint64_t begin, std::uint64_t end) const
        {
            if (begin > end || end > size())
                throw std::out_of_range("indexed SPQR edge span");
            if (const auto *reader = native_reader())
            {
                auto result = native_rigid(reader, static_cast<std::uint32_t>(end - begin));
                result.triangle_begin_ = static_cast<std::uint32_t>(triangle_begin_ + begin);
                return result;
            }
            return {column_.data ? column_.data + begin : nullptr,       end - begin,
                    column_.packed ? column_.packed + begin : nullptr,   triangle(),
                    static_cast<std::uint32_t>(triangle_begin_ + begin), parallel_node_};
        }
        static constexpr std::uint32_t parallel_recipe_flag = 1u << 31u;
        static BorrowedSpqrSpan native_rigid(const SpCompressNativeRigidReader *reader,
                                             std::uint32_t count)
        {
            const auto word = reinterpret_cast<std::uintptr_t>(reader);
            if (word & native_recipe_tag)
                throw std::invalid_argument("native rigid reader is not pointer-aligned");
            BorrowedSpqrSpan result(nullptr, count);
            result.recipe_ = reader ? (word | native_recipe_tag) : 0u;
            return result;
        }
        static SpqrSkeletonEdgeRecord parallel_edge(const std::uint32_t *recipe, std::uint32_t node,
                                                    std::uint32_t parent_edge, std::uint64_t edge)
        {
            if (edge >= 3u)
                throw std::out_of_range("three-edge parallel macro index");
            const auto neighbor = recipe[2u + 2u * edge], detail = recipe[3u + 2u * edge];
            if (neighbor == invalid_id)
                return {0u, 1u, detail, invalid_id, invalid_id, invalid_id};
            return {0u, 1u, invalid_id, edge == parent_edge ? node : neighbor, neighbor, detail};
        }
        struct Iterator
        {
            const BorrowedSpqrSpan *span;
            std::uint64_t index;
            SpqrSkeletonEdgeRecord operator*() const { return span->at(index); }
            Iterator &operator++()
            {
                ++index;
                return *this;
            }
            bool operator!=(const Iterator &other) const { return index != other.index; }
        };
        Iterator begin() const { return {this, 0u}; }
        Iterator end() const { return {this, size()}; }

      private:
        IndexedSpqrEdgeColumn column_{};
        // A triangle recipe and an R node reader are never both set, so they share one pointer
        // Bit 0 set means the R node reader (both are 4 byte aligned). Keeps the struct at 40 bytes
        static constexpr std::uintptr_t native_recipe_tag = 1u;
        const std::uint32_t *triangle() const noexcept
        {
            return (recipe_ & native_recipe_tag) ? nullptr
                                                 : reinterpret_cast<const std::uint32_t *>(recipe_);
        }
        const SpCompressNativeRigidReader *native_reader() const noexcept
        {
            return (recipe_ & native_recipe_tag)
                       ? reinterpret_cast<const SpCompressNativeRigidReader *>(recipe_ &
                                                                               ~native_recipe_tag)
                       : nullptr;
        }
        std::uintptr_t recipe_ = 0u;
        std::uint32_t triangle_begin_ = 0u;
        // fits in tail padding, so the struct does not grow
        std::uint32_t parallel_node_ = invalid_id;
    };

    class BorrowedSpqrSkeleton;

    // Lists the edges at a skeleton vertex without allocating. S gives two ordered edge ids
    // P gives all of [0, edge_count), and R reads its CSR arrays
    class SpqrIncidenceView
    {
      public:
        SpqrIncidenceView(BorrowedSpqrSpan<std::uint32_t> span) : span_(span), size_(span.size()) {}
        static SpqrIncidenceView parallel(std::uint32_t count)
        {
            SpqrIncidenceView v({});
            v.mode_ = 1u;
            v.size_ = count;
            return v;
        }
        static SpqrIncidenceView cycle(std::uint32_t first, std::uint32_t second)
        {
            SpqrIncidenceView v({});
            v.mode_ = 2u;
            v.size_ = 2u;
            v.first_ = first;
            v.second_ = second;
            return v;
        }
        std::uint64_t size() const noexcept { return size_; }
        bool empty() const noexcept { return size_ == 0u; }
        std::uint32_t at(std::uint64_t i) const
        {
            if (i >= size_)
                throw std::out_of_range("SPQR incidence index");
            return mode_ == 1u   ? static_cast<std::uint32_t>(i)
                   : mode_ == 2u ? (i == 0u ? first_ : second_)
                                 : span_.at(i);
        }
        struct Iterator
        {
            const SpqrIncidenceView *view;
            std::uint64_t i;
            std::uint32_t operator*() const { return view->at(i); }
            Iterator &operator++()
            {
                ++i;
                return *this;
            }
            bool operator!=(const Iterator &other) const { return i != other.i; }
        };
        Iterator begin() const { return {this, 0u}; }
        Iterator end() const { return {this, size_}; }

      private:
        BorrowedSpqrSpan<std::uint32_t> span_;
        std::uint64_t size_ = 0u;
        std::uint32_t first_ = 0u, second_ = 0u;
        std::uint8_t mode_ = 0u;
    };

    // Most R node code scans edges, not vertex neighbors, so this adjacency list is built on demand
    // The scratch frame that holds this object also keeps its Rust reader alive
    class NativeRigidCsr
    {
      public:
        NativeRigidCsr(const SpCompressNativeRigidReader *reader, std::uint32_t nodes,
                       std::uint32_t edges)
            : reader_(reader), nodes_(nodes), edges_(edges)
        {
        }
        SpqrIncidenceView incidences(std::uint32_t local_node) const;
        // Call only after all reader threads joined, because until then the CSR may still be built on demand
        bool materialized_after_join() const noexcept
        {
            return offsets_.size() == std::size_t(nodes_) + 1u &&
                   incidences_.size() == 2ull * edges_;
        }

      private:
        void build() const;
        const SpCompressNativeRigidReader *reader_;
        std::uint32_t nodes_, edges_;
        mutable std::once_flag once_;
        mutable std::vector<std::uint32_t> offsets_, incidences_;
    };

    // Reads one non empty SpqrBlockView in place. Setting it up and walking it never allocate
    class BorrowedSpqrTree
    {
      public:
        struct TreeArc
        {
            std::uint32_t parent = invalid_id;
            std::uint32_t child = invalid_id;

            bool valid() const noexcept { return parent != invalid_id && child != invalid_id; }
        };

        BorrowedSpqrTree() = default;

        static BorrowedSpqrTree bind(const SpqrBlockView &block);
        // Reads the caller's columns without copying. The block data must outlive it
        static BorrowedSpqrTree bind_owned(const SpqrTreeBlockData &block);
        // Reads a compressed SP tree in place. The tree and its scratch space must outlive every use
        static BorrowedSpqrTree bind_compact(const CompactSpqrTree &tree);
        // Returns a copy for one reader. A compact tree gets its own small scratch space
        BorrowedSpqrTree private_reader() const;
        // Shares scratch memory with the tree it came from, so use it from one thread only
        BorrowedSpqrTree shared_sequential_reader() const;

        bool valid() const noexcept;
        bool compact_backed() const noexcept { return compact_tree_ != nullptr; }
        const CompactSpqrTree *compact_owner() const noexcept { return compact_tree_; }
        // Only trees read from a mapped file have a block_view(). Trees built in memory leave it invalid
        const SpqrBlockView &block_view() const noexcept { return block_; }
        std::uint32_t block() const noexcept;
        // Only changes the block id for this query. The caller must check again that it matches the graph
        BorrowedSpqrTree with_query_block_id(std::uint32_t id) const
        {
            if (!valid() || id == invalid_id || compact_backed())
                throw std::invalid_argument("unsupported logical SPQR block rebinding");
            auto result = *this;
            result.block_id_ = id;
            return result;
        }
        std::uint32_t root() const noexcept { return root_; }
        std::uint32_t tree_node_count() const noexcept { return tree_node_count_; }
        std::uint64_t input_edge_count() const noexcept { return input_edge_count_; }

        // Returns the stored type byte as is
        std::uint8_t node_type(std::uint32_t tree_node) const;

        // raw_parent of the root is invalid_id, and dp_parent of the root is the root itself
        std::uint32_t raw_parent(std::uint32_t tree_node) const;
        std::uint32_t dp_parent(std::uint32_t tree_node) const;

        BorrowedSpqrSpan<std::uint32_t> children(std::uint32_t tree_node) const;
        BorrowedSpqrSpan<std::uint32_t> node_parents() const noexcept { return node_parents_; }
        BorrowedSpqrSpan<std::uint32_t> child_offsets() const noexcept { return child_offsets_; }
        BorrowedSpqrSpan<std::uint32_t> children_flat() const noexcept { return children_; }
        BorrowedSpqrSkeleton skeleton(std::uint32_t tree_node) const;
        std::array<std::uint32_t, 2> parallel_poles(std::uint32_t tree_node) const;
        // Gives a triangle S leaf as 7 words (3 cycle vertices, 2 inputs, parent, twin)
        // Returns false when the caller must fall back
        bool leaf_triangle(std::uint32_t tree_node, std::array<std::uint32_t, 7> &recipe) const;
        BorrowedSpqrSpan<std::uint32_t> traversal_preorder() const noexcept
        {
            return traversal_preorder_;
        }
        BorrowedSpqrSpan<std::uint32_t> traversal_postorder() const noexcept
        {
            return traversal_postorder_;
        }
        BorrowedSpqrSpan<std::uint32_t> microtree_slots() const noexcept
        {
            return microtree_slots_;
        }
        BorrowedSpqrSpan<std::uint8_t> microtree_roots() const noexcept { return microtree_roots_; }
        BorrowedSpqrSpan<std::uint32_t> microtree_preorder() const noexcept
        {
            return microtree_preorder_;
        }
        BorrowedSpqrSpan<std::uint32_t> microtree_postorder() const noexcept
        {
            return microtree_postorder_;
        }

        bool has_transient_parent_edges() const noexcept
        {
            return transient_parent_edge_.size() == tree_node_count_ &&
                   transient_parent_twin_edge_.size() == tree_node_count_;
        }
        std::uint32_t transient_parent_edge(std::uint32_t tree_node) const;
        std::uint32_t transient_parent_twin_edge(std::uint32_t tree_node) const;
        bool has_s_memberships() const noexcept { return !s_membership_offsets_.empty(); }
        BorrowedSpqrSpan<std::uint8_t> real_edge_s_memberships() const noexcept
        {
            return real_edge_s_memberships_;
        }
        BorrowedSpqrSpan<std::uint32_t> s_memberships(std::uint32_t block_vertex) const;

        // invalid TreeArc if the two nodes are not adjacent
        TreeArc arc_between(std::uint32_t first, std::uint32_t second) const;
        TreeArc arc_for_virtual(std::uint32_t tree_node, std::uint32_t local_skeleton_edge) const;

        // self loops and other non tree edges may return invalid_id
        std::uint32_t edge_owner(std::uint64_t input_edge) const;

      private:
        friend class BorrowedSpqrSkeleton;
        friend haplobubble::GenericSpqrTreeView
        haplobubble::borrow_generic_spqr_tree(const BorrowedSpqrTree &tree);

        void require_tree_node(std::uint32_t tree_node) const;
        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> skeleton_edges_for(std::uint32_t tree_node) const;
        BorrowedSpqrSpan<std::uint32_t> mapping_for(std::uint32_t tree_node) const;
        void validate_binding();

        SpqrBlockView block_{};
        bool implicit_sp_csr_ = false;
        BorrowedSpqrSpan<std::uint32_t> traversal_preorder_, traversal_postorder_;
        BorrowedSpqrSpan<std::uint32_t> microtree_slots_, microtree_preorder_, microtree_postorder_;
        BorrowedSpqrSpan<std::uint8_t> microtree_roots_;
        const CompactSpqrTree *compact_tree_ = nullptr;
        std::shared_ptr<CompactSpqrTree> compact_reader_owner_;
        bool shared_sequential_reader_ = false;
        std::uint32_t block_id_ = invalid_id;
        std::uint32_t root_ = invalid_id;
        std::uint32_t tree_node_count_ = 0;
        std::uint64_t input_edge_count_ = 0;

        BorrowedSpqrSpan<std::uint8_t> node_types_{};
        BorrowedSpqrSpan<std::uint32_t> node_parents_{};
        BorrowedSpqrSpan<std::uint32_t> skeleton_node_counts_{};
        BorrowedSpqrSpan<std::uint32_t> child_offsets_{};
        BorrowedSpqrSpan<std::uint32_t> children_{};
        BorrowedSpqrSpan<std::uint32_t> skeleton_offsets_{};
        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> skeleton_edges_{};
        BorrowedSpqrSpan<std::uint32_t> mapping_offsets_{};
        BorrowedSpqrSpan<std::uint32_t> mappings_{};
        BorrowedSpqrSpan<std::uint32_t> skeleton_csr_ranges_{};
        BorrowedSpqrSpan<std::uint32_t> skeleton_csr_offsets_{};
        BorrowedSpqrSpan<std::uint32_t> skeleton_csr_incidences_{};
        BorrowedSpqrSpan<std::uint32_t> edge_to_tree_node_{};
        BorrowedSpqrSpan<std::uint32_t> transient_parent_edge_{};
        BorrowedSpqrSpan<std::uint32_t> transient_parent_twin_edge_{};
        BorrowedSpqrSpan<std::uint32_t> s_membership_offsets_{};
        BorrowedSpqrSpan<std::uint32_t> s_membership_nodes_{};
        BorrowedSpqrSpan<std::uint8_t> real_edge_s_memberships_{};
    };

    // One skeleton. Adjacency entries are local edge ids, and self loop entries are not merged
    class BorrowedSpqrSkeleton
    {
      public:
        struct VirtualTwin
        {
            std::uint32_t tree_node = invalid_id;
            std::uint32_t edge_index = invalid_id;

            bool valid() const noexcept
            {
                return tree_node != invalid_id && edge_index != invalid_id;
            }
        };

        BorrowedSpqrSkeleton() = default;

        bool valid() const noexcept { return tree_node_ != invalid_id; }
        std::uint32_t tree_node() const noexcept { return tree_node_; }
        std::uint32_t node_count() const noexcept { return node_count_; }
        std::uint32_t edge_count() const noexcept
        {
            return implicit_kind_ == 3u || small_parallel()
                       ? 3u
                       : static_cast<std::uint32_t>(edges_.size());
        }

        BorrowedSpqrSpan<std::uint32_t> mapping() const noexcept
        {
            if (implicit_kind_ == 3u)
                return {local_.triangle, 3u};
            return small_parallel() ? BorrowedSpqrSpan<std::uint32_t>{local_.triangle, 2u}
                                    : mapping_;
        }
        std::uint32_t original(std::uint32_t local_node) const;

        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> edges() const noexcept
        {
            if (small_parallel())
                return {nullptr,
                        3u,
                        nullptr,
                        local_.triangle,
                        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>::parallel_recipe_flag |
                            (std::uint32_t(implicit_kind_ >> 3u) << 29u),
                        tree_node_};
            return implicit_kind_ == 3u
                       ? BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>{nullptr, 3u, nullptr,
                                                                  local_.triangle}
                       : edges_;
        }
        // kept inline so reading one field doesn't return the whole 24 byte record
        SpqrSkeletonEdgeRecord edge(std::uint32_t local_edge) const
        {
            if (!valid())
                fail_unbound();
            if (small_parallel())
                return BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>::parallel_edge(
                    local_.triangle, tree_node_, implicit_kind_ >> 3u, local_edge);
            if (implicit_kind_ != 3u)
                return edges_.at(local_edge);
            require_triangle_edge(local_edge);
            if (local_edge < 2u)
                return {local_edge, local_edge + 1u, local_.triangle[3u + local_edge],
                        invalid_id, invalid_id,      invalid_id};
            return {0u, 2u, invalid_id, local_.triangle[7], local_.triangle[5], local_.triangle[6]};
        }
        bool is_virtual(std::uint32_t local_edge) const
        {
            if (implicit_kind_ != 3u)
                return edge(local_edge).real_edge == invalid_id;
            require_triangle_edge(local_edge);
            return local_edge == 2u;
        }
        std::uint32_t real_edge(std::uint32_t local_edge) const
        {
            if (implicit_kind_ != 3u)
                return edge(local_edge).real_edge;
            require_triangle_edge(local_edge);
            return local_edge < 2u ? local_.triangle[3u + local_edge] : invalid_id;
        }
        std::uint32_t virtual_id(std::uint32_t local_edge) const
        {
            return edge(local_edge).virtual_id;
        }

        // twin_edge_index is local to the twin's tree node
        VirtualTwin twin(std::uint32_t local_edge) const;
        VirtualTwin virtual_twin(std::uint32_t local_edge) const { return twin(local_edge); }

        bool has_cyclic_order() const noexcept
        {
            return implicit_kind_ == 1u || implicit_kind_ == 3u;
        }
        // series leaf of two real edges closed by its parent edge
        // the layout is a, middle, b, input0, input1, parent, twin_edge, virtual_id
        const std::uint32_t *leaf_series_recipe() const noexcept
        {
            return implicit_kind_ == 3u ? local_.triangle : nullptr;
        }

        SpqrIncidenceView incidences(std::uint32_t local_node) const;

      private:
        friend class BorrowedSpqrTree;
        friend class CompactSpqrTree;

        [[noreturn]] static void fail_unbound();
        bool small_parallel() const noexcept { return (implicit_kind_ & 7u) == 4u; }
        static void require_triangle_edge(std::uint32_t edge)
        {
            if (edge >= 3u)
                throw std::out_of_range("macro triangle edge");
        }

        BorrowedSpqrSkeleton(std::uint32_t tree_node, std::uint32_t node_count,
                             BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> edges,
                             BorrowedSpqrSpan<std::uint32_t> mapping,
                             BorrowedSpqrSpan<std::uint32_t> csr_offsets,
                             BorrowedSpqrSpan<std::uint32_t> csr_incidences,
                             BorrowedSpqrSpan<std::uint32_t> skeleton_offsets,
                             BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> all_skeleton_edges,
                             std::uint32_t tree_node_count,
                             bool twin_reciprocity_prevalidated = false) noexcept
            : tree_node_(tree_node), node_count_(node_count), edges_(edges), mapping_(mapping),
              local_(csr_offsets, csr_incidences), skeleton_offsets_(skeleton_offsets),
              all_skeleton_edges_(all_skeleton_edges), tree_node_count_(tree_node_count),
              twin_reciprocity_prevalidated_(twin_reciprocity_prevalidated)
        {
        }

        std::uint32_t tree_node_ = invalid_id;
        std::uint32_t node_count_ = 0;
        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> edges_{};
        BorrowedSpqrSpan<std::uint32_t> mapping_{};
        struct CsrColumns
        {
            BorrowedSpqrSpan<std::uint32_t> offsets, incidences;
        };
        // CSR columns and a triangle recipe are never both used, so they share memory
        union LocalStorage
        {
            CsrColumns csr;
            const NativeRigidCsr *native_csr;
            std::uint32_t triangle[8];
            LocalStorage() : csr{} {}
            LocalStorage(BorrowedSpqrSpan<std::uint32_t> offsets,
                         BorrowedSpqrSpan<std::uint32_t> incidences)
                : csr{offsets, incidences}
            {
            }
            explicit LocalStorage(bool) : triangle{} {}
        } local_;
        BorrowedSpqrSpan<std::uint32_t> skeleton_offsets_{};
        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> all_skeleton_edges_{};
        std::uint32_t tree_node_count_ = 0;
        bool twin_reciprocity_prevalidated_ = false;
        // 0 explicit, 1 implicit S, 2 implicit P, 3 direct S3, 5 R node read on demand.
        // 4 in the low bits means direct P3, with the parent local edge in bits 3 and 4 (3 means none)
        std::uint8_t implicit_kind_ = 0u;
        // Compressed trees keep their current scratch alive here. Trees read from a mapped file leave it empty
        std::shared_ptr<const void> scratch_owner_;
    };

}

// Traversal order for one SPQR tree, built once
namespace haplobubble::spqr_topology
{

    // Read only tree arrays used to schedule the walk. They must outlive the walk order and every run
    struct SpqrTraversalColumns
    {
        std::uint32_t block = spqr_partition_index::spqr_view::invalid_id;
        std::uint32_t root = spqr_partition_index::spqr_view::invalid_id;
        std::uint32_t node_count = 0u;
        const std::uint32_t *parents = nullptr;
        const std::uint32_t *child_offsets = nullptr;
        std::uint32_t child_offsets_len = 0u;
        const std::uint32_t *children = nullptr;
        std::uint32_t children_len = 0u;
        // The 64 bit query tree has u64 child offsets though links fit in u32. Set only one of the two
        const std::uint64_t *wide_child_offsets = nullptr;
    };

    class SpqrTraversalPlan
    {
      public:
        using NodeSpan = spqr_partition_index::spqr_view::BorrowedSpqrSpan<std::uint32_t>;

        SpqrTraversalPlan() = default;

        bool valid() const noexcept;
        std::uint32_t block() const noexcept { return block_; }
        std::uint32_t root() const noexcept { return root_; }
        std::uint32_t tree_node_count() const noexcept
        {
            return static_cast<std::uint32_t>(borrowed_parents_.empty() ? parents_.size()
                                                                        : borrowed_parents_.size());
        }
        std::uint32_t tree_arc_count() const noexcept
        {
            return tree_node_count() == 0u ? 0u : tree_node_count() - 1u;
        }

        std::uint32_t parent(std::uint32_t tree_node) const;
        NodeSpan children(std::uint32_t tree_node) const;
        NodeSpan preorder() const noexcept;
        NodeSpan postorder() const noexcept;

        // A traversal plan only runs on the tree it was built from, even if another tree looks the same
        bool bound_to(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree) const;
        bool bound_to(const SpqrTraversalColumns &columns) const;

      private:
        friend SpqrTraversalPlan
        build_spqr_traversal_plan(const spqr_partition_index::spqr_view::BorrowedSpqrTree &);
        friend SpqrTraversalPlan build_spqr_traversal_plan(const SpqrTraversalColumns &);
        friend SpqrTraversalPlan build_borrowed_spqr_traversal_plan(const SpqrTraversalColumns &);
        friend SpqrTraversalPlan borrow_validated_spqr_traversal_plan(const SpqrTraversalColumns &,
                                                                      NodeSpan, NodeSpan);

        std::uint32_t block_ = spqr_partition_index::spqr_view::invalid_id;
        std::uint32_t root_ = spqr_partition_index::spqr_view::invalid_id;
        std::uintptr_t parent_binding_address_ = 0;
        std::uintptr_t child_offsets_binding_address_ = 0;
        bool wide_child_offsets_binding_ = false;
        std::vector<std::uint32_t> parents_;
        std::vector<std::uint32_t> child_offsets_;
        std::vector<std::uint32_t> children_;
        std::vector<std::uint32_t> preorder_;
        std::vector<std::uint32_t> postorder_;
        NodeSpan borrowed_parents_, borrowed_child_offsets_, borrowed_children_;
        spqr_partition_index::spqr_view::BorrowedSpqrSpan<std::uint64_t>
            borrowed_wide_child_offsets_;
        NodeSpan borrowed_preorder_, borrowed_postorder_;
    };

    // Copies only the tree order columns. The rest is read in place from the SPQR tree
    SpqrTraversalPlan
    build_spqr_traversal_plan(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree);
    SpqrTraversalPlan build_spqr_traversal_plan(const SpqrTraversalColumns &columns);

    // Checks the tree and builds its own DFS arrays, but borrows the parent and child arrays.
    // Those arrays must stay alive while the traversal plan is used
    SpqrTraversalPlan build_borrowed_spqr_traversal_plan(const SpqrTraversalColumns &columns);

    // The caller already checked the tree and built these DFS arrays. Keep them all alive.
    // Use the full builder above for unchecked trees
    SpqrTraversalPlan borrow_validated_spqr_traversal_plan(const SpqrTraversalColumns &columns,
                                                           SpqrTraversalPlan::NodeSpan preorder,
                                                           SpqrTraversalPlan::NodeSpan postorder);

    // Fast check before each run. The full check is done once when building the plan
    void require_spqr_traversal_plan_binding(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
        const SpqrTraversalPlan &plan);
    void require_spqr_traversal_plan_binding(const SpqrTraversalColumns &columns,
                                             const SpqrTraversalPlan &plan);

    inline bool spqr_reroot_profile_enabled() noexcept
    {
        return false;
    }

    inline double spqr_reroot_elapsed_seconds(std::chrono::steady_clock::time_point begin) noexcept
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }

    inline void trace_spqr_reroot_phase(std::uint32_t block, const char *phase,
                                        std::uint64_t visits, double seconds)
    {
        if (!spqr_reroot_profile_enabled())
            return;
        std::cerr << "[spqr-reroot-profile] block=" << block << " phase=" << phase
                  << " visits=" << visits << " seconds=" << seconds << '\n';
    }
    // One workspace per worker. reset() keeps capacity, and each node gets a fresh state
    template <class State> class SpqrRerootWorkspace
    {
      public:
        SpqrRerootWorkspace() = default;
        SpqrRerootWorkspace(const SpqrRerootWorkspace &) = delete;
        SpqrRerootWorkspace &operator=(const SpqrRerootWorkspace &) = delete;
        SpqrRerootWorkspace(SpqrRerootWorkspace &&) noexcept = default;
        SpqrRerootWorkspace &operator=(SpqrRerootWorkspace &&) noexcept = default;

        void reserve_nodes(std::size_t count) { states_.reserve(count); }

        void reset(const SpqrTraversalPlan &plan)
        {
            if (!plan.valid())
            {
                throw std::invalid_argument(
                    "cannot reset SPQR reroot workspace from an invalid plan");
            }
            states_.clear();
            states_.resize(static_cast<std::size_t>(plan.tree_node_count()));
        }

        std::size_t size() const noexcept { return states_.size(); }
        std::size_t capacity() const noexcept { return states_.capacity(); }
        bool empty() const noexcept { return states_.empty(); }

        State *data() noexcept { return states_.data(); }
        const State *data() const noexcept { return states_.data(); }

        State &operator[](std::uint32_t tree_node) noexcept
        {
            return states_[static_cast<std::size_t>(tree_node)];
        }
        const State &operator[](std::uint32_t tree_node) const noexcept
        {
            return states_[static_cast<std::size_t>(tree_node)];
        }
        State &at(std::uint32_t tree_node)
        {
            return states_.at(static_cast<std::size_t>(tree_node));
        }
        const State &at(std::uint32_t tree_node) const
        {
            return states_.at(static_cast<std::size_t>(tree_node));
        }

      private:
        std::vector<State> states_;
    };

    // Policy calls postorder() per node (children first), begin_reroot() once for the root,
    // then reroot() per tree arc (parents first). The policy keeps all the state
    template <class State, class Policy>
    SpqrTopologyCertificate
    run_spqr_reroot(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                    const SpqrTraversalPlan &plan, SpqrRerootWorkspace<State> &workspace,
                    RawTopologySink &sink, Policy &policy)
    {
        require_spqr_traversal_plan_binding(tree, plan);
        workspace.reset(plan);

        CountingRawTopologySink counted_sink(sink);
        SpqrTopologyCertificate certificate;
        certificate.tree_nodes = plan.tree_node_count();
        certificate.tree_arcs = plan.tree_arc_count();

        const bool profile = spqr_reroot_profile_enabled() && plan.tree_node_count() >= 1000000u;
        const auto total_begin =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto phase_begin = total_begin;
        std::uint64_t next_report = 1000000u;
        const SpqrTraversalPlan::NodeSpan postorder = plan.postorder();
        for (const std::uint32_t node : postorder)
        {
            policy.postorder(tree, plan, node, workspace, counted_sink);
            ++certificate.postorder_visits;
            if (profile && certificate.postorder_visits >= next_report)
            {
                trace_spqr_reroot_phase(plan.block(), "postorder_progress",
                                        certificate.postorder_visits,
                                        spqr_reroot_elapsed_seconds(phase_begin));
                next_report += 1000000u;
            }
        }
        if (profile)
        {
            trace_spqr_reroot_phase(plan.block(), "postorder_done", certificate.postorder_visits,
                                    spqr_reroot_elapsed_seconds(phase_begin));
        }

        if (profile)
            phase_begin = std::chrono::steady_clock::now();
        policy.begin_reroot(tree, plan, plan.root(), workspace, counted_sink);
        certificate.preorder_visits = 1;
        if (profile)
        {
            trace_spqr_reroot_phase(plan.block(), "begin_reroot_done", 1u,
                                    spqr_reroot_elapsed_seconds(phase_begin));
        }

        if (profile)
            phase_begin = std::chrono::steady_clock::now();
        next_report = 1000000u;
        const SpqrTraversalPlan::NodeSpan preorder = plan.preorder();
        for (std::uint64_t index = 1; index < preorder.size(); ++index)
        {
            const std::uint32_t child = preorder.at(index);
            const std::uint32_t parent = plan.parent(child);
            policy.reroot(tree, plan, parent, child, workspace, counted_sink);
            ++certificate.preorder_visits;
            ++certificate.reroot_edges;
            if (profile && certificate.preorder_visits >= next_report)
            {
                trace_spqr_reroot_phase(plan.block(), "preorder_progress",
                                        certificate.preorder_visits,
                                        spqr_reroot_elapsed_seconds(phase_begin));
                next_report += 1000000u;
            }
        }
        if (profile)
        {
            trace_spqr_reroot_phase(plan.block(), "preorder_done", certificate.preorder_visits,
                                    spqr_reroot_elapsed_seconds(phase_begin));
            trace_spqr_reroot_phase(plan.block(), "total_done",
                                    certificate.postorder_visits + certificate.preorder_visits,
                                    spqr_reroot_elapsed_seconds(total_begin));
        }

        certificate.pair_factors = counted_sink.pair_factors();
        certificate.clique_factors = counted_sink.clique_factors();
        certificate.clique_endpoints = counted_sink.clique_endpoints();
        certificate.clique_exceptions = counted_sink.clique_exceptions();
        certificate.trees = 1;
        return certificate;
    }

    // Same engine for a compressed tree whose visit order columns are passed separately
    template <class Tree, class State, class Policy>
    SpqrTopologyCertificate
    run_compact_spqr_reroot(const Tree &tree, const SpqrTraversalColumns &columns,
                            const SpqrTraversalPlan &plan, SpqrRerootWorkspace<State> &workspace,
                            RawTopologySink &sink, Policy &policy)
    {
        require_spqr_traversal_plan_binding(columns, plan);
        workspace.reset(plan);

        CountingRawTopologySink counted_sink(sink);
        SpqrTopologyCertificate certificate;
        certificate.tree_nodes = plan.tree_node_count();
        certificate.tree_arcs = plan.tree_arc_count();

        const bool profile = spqr_reroot_profile_enabled() && plan.tree_node_count() >= 1000000u;
        const auto total_begin =
            profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto phase_begin = total_begin;
        std::uint64_t next_report = 1000000u;
        const SpqrTraversalPlan::NodeSpan postorder = plan.postorder();
        for (const std::uint32_t node : postorder)
        {
            policy.postorder(tree, plan, node, workspace, counted_sink);
            ++certificate.postorder_visits;
            if (profile && certificate.postorder_visits >= next_report)
            {
                trace_spqr_reroot_phase(plan.block(), "postorder_progress",
                                        certificate.postorder_visits,
                                        spqr_reroot_elapsed_seconds(phase_begin));
                next_report += 1000000u;
            }
        }
        if (profile)
        {
            trace_spqr_reroot_phase(plan.block(), "postorder_done", certificate.postorder_visits,
                                    spqr_reroot_elapsed_seconds(phase_begin));
        }

        if (profile)
            phase_begin = std::chrono::steady_clock::now();
        policy.begin_reroot(tree, plan, plan.root(), workspace, counted_sink);
        certificate.preorder_visits = 1;
        if (profile)
        {
            trace_spqr_reroot_phase(plan.block(), "begin_reroot_done", 1u,
                                    spqr_reroot_elapsed_seconds(phase_begin));
        }

        if (profile)
            phase_begin = std::chrono::steady_clock::now();
        next_report = 1000000u;
        const SpqrTraversalPlan::NodeSpan preorder = plan.preorder();
        for (std::uint64_t index = 1; index < preorder.size(); ++index)
        {
            const std::uint32_t child = preorder.at(index);
            const std::uint32_t parent = plan.parent(child);
            policy.reroot(tree, plan, parent, child, workspace, counted_sink);
            ++certificate.preorder_visits;
            ++certificate.reroot_edges;
            if (profile && certificate.preorder_visits >= next_report)
            {
                trace_spqr_reroot_phase(plan.block(), "preorder_progress",
                                        certificate.preorder_visits,
                                        spqr_reroot_elapsed_seconds(phase_begin));
                next_report += 1000000u;
            }
        }
        if (profile)
        {
            trace_spqr_reroot_phase(plan.block(), "preorder_done", certificate.preorder_visits,
                                    spqr_reroot_elapsed_seconds(phase_begin));
            trace_spqr_reroot_phase(plan.block(), "total_done",
                                    certificate.postorder_visits + certificate.preorder_visits,
                                    spqr_reroot_elapsed_seconds(total_begin));
        }

        certificate.pair_factors = counted_sink.pair_factors();
        certificate.clique_factors = counted_sink.clique_factors();
        certificate.clique_endpoints = counted_sink.clique_endpoints();
        certificate.clique_exceptions = counted_sink.clique_exceptions();
        certificate.trees = 1;
        return certificate;
    }

    // Runs parts of the tree in dependency order for one query. Holds no bubble results

    // Each task is one DFS range below the trunk. Postorder runs tasks before the trunk, preorder after
    // A worker may only change its own node states and scratch
    class SpqrSubtreeSchedule
    {
        static constexpr std::uint32_t invalid = ~std::uint32_t{0};
        struct Task
        {
            std::uint32_t pre_begin, pre_end, post_begin = invalid, post_end = 0;
            std::uint64_t weight;
        };
        const SpqrTraversalPlan &plan_;
        std::uint32_t workers_;
        std::vector<std::uint32_t> trunk_pre_, trunk_post_;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> post_ranges_;
        std::vector<Task> tasks_;

        template <class Fn> void parallel(std::uint64_t count, Fn &&fn) const
        {
            if (workers_ == 1u)
            {
                for (std::uint64_t i = 0; i < count; ++i)
                    fn(0u, i);
                return;
            }
            std::atomic<std::uint64_t> next{0};
            std::atomic<bool> stop{false};
            std::mutex mutex;
            std::exception_ptr error;
            auto run = [&](std::uint32_t lane)
            {
                try
                {
                    while (!stop.load(std::memory_order_relaxed))
                    {
                        auto i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= count)
                            break;
                        fn(lane, i);
                    }
                }
                catch (...)
                {
                    stop.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!error)
                        error = std::current_exception();
                }
            };
            std::vector<std::thread> pool;
            try
            {
                for (std::uint32_t w = 1; w < workers_; ++w)
                    pool.emplace_back(run, w);
            }
            catch (...)
            {
                stop.store(true, std::memory_order_relaxed);
                for (auto &t : pool)
                    t.join();
                throw;
            }
            run(0);
            for (auto &t : pool)
                t.join();
            if (error)
                std::rethrow_exception(error);
        }

      public:
        SpqrSubtreeSchedule(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                            const SpqrTraversalPlan &plan, std::uint32_t workers)
            : SpqrSubtreeSchedule(checked_plan(tree, plan), workers,
                                  [&](std::uint32_t node) -> std::uint64_t
                                  {
                                      // Only a cost guess. Do not open S and P nodes to split tasks, and use edge counts for R nodes
                                      if (tree.compact_backed() && tree.node_type(node) != 2u)
                                          return 4u + 2u * tree.children(node).size();
                                      return 1u + tree.skeleton(node).edge_count();
                                  })
        {
        }

        // A cheap node weight avoids a full pass just to split the work. Build the traversal order first
        template <class NodeWeight>
        SpqrSubtreeSchedule(const SpqrTraversalPlan &plan, std::uint32_t workers,
                            NodeWeight &&node_weight)
            : plan_(plan), workers_(workers)
        {
            if (workers == 0 || !plan.valid())
                throw std::invalid_argument("subtree executor requires a valid plan");
            // one worker uses the stored orders as is, with no tasks, atomics or threads
            if (workers == 1u)
                return;
            const auto n = plan.tree_node_count();
            std::vector<std::uint32_t> owner_;
            owner_.assign(n, 1u); // first used as subtree sizes
            std::vector<std::uint64_t> weight(n);
            for (auto node : plan.postorder())
            {
                weight[node] += node_weight(node);
                if (node != plan.root())
                {
                    auto parent = plan.parent(node);
                    owner_[parent] += owner_[node];
                    weight[parent] += weight[node];
                }
            }
            const auto target = std::max<std::uint64_t>(
                1u, weight[plan.root()] / (static_cast<std::uint64_t>(workers) * 8u));
            const auto pre = plan.preorder();
            for (std::uint32_t i = 0; i < n;)
            {
                auto node = pre.at(i);
                if (weight[node] > target && !plan.children(node).empty())
                {
                    trunk_pre_.push_back(node);
                    ++i;
                }
                else
                {
                    auto end = i + owner_[node];
                    if (!tasks_.empty() && tasks_.back().pre_end == i &&
                        tasks_.back().weight + weight[node] <= target)
                    {
                        tasks_.back().pre_end = end;
                        tasks_.back().weight += weight[node];
                    }
                    else
                    {
                        tasks_.push_back({i, end, invalid, 0u, weight[node]});
                    }
                    i = end;
                }
            }
            std::fill(owner_.begin(), owner_.end(), invalid);
            for (std::uint32_t t = 0; t < tasks_.size(); ++t)
                for (auto i = tasks_[t].pre_begin; i < tasks_[t].pre_end; ++i)
                    owner_[pre.at(i)] = t;
            const auto post = plan.postorder();
            std::uint32_t last = invalid;
            for (std::uint32_t i = 0; i < n; ++i)
            {
                auto node = post.at(i), t = owner_[node];
                if (t == invalid)
                {
                    trunk_post_.push_back(node);
                    continue;
                }
                auto &task = tasks_[t];
                const bool first_range = task.post_begin == invalid;
                if (first_range)
                    task.post_begin = post_ranges_.size();
                else if (last != t)
                    throw std::logic_error("subtree schedule has interleaved tasks");
                if (first_range || post_ranges_.back().second != i)
                    post_ranges_.push_back({i, i + 1u});
                else
                    post_ranges_.back().second = i + 1u;
                task.post_end = post_ranges_.size();
                last = t;
            }
            if (trunk_pre_.size() != trunk_post_.size())
                throw std::logic_error("subtree trunk coverage");
        }
        std::uint32_t workers() const noexcept { return workers_; }
        std::size_t task_count() const noexcept { return tasks_.size(); }
        std::size_t trunk_count() const noexcept { return trunk_pre_.size(); }

        template <class Fn> void postorder(Fn &&fn) const
        {
            auto post = plan_.postorder();
            if (workers_ == 1u)
            {
                for (auto node : post)
                    fn(0u, node);
                return;
            }
            parallel(tasks_.size(),
                     [&](auto lane, auto t)
                     {
                         for (auto range = tasks_[t].post_begin; range < tasks_[t].post_end;
                              ++range)
                             for (auto i = post_ranges_[range].first;
                                  i < post_ranges_[range].second; ++i)
                                 fn(lane, post.at(i));
                     });
            for (auto node : trunk_post_)
                fn(0u, node);
        }
        template <class Fn> void preorder(Fn &&fn) const
        {
            if (workers_ == 1u)
            {
                for (auto node : plan_.preorder())
                    fn(0u, node);
                return;
            }
            for (auto node : trunk_pre_)
                fn(0u, node);
            auto pre = plan_.preorder();
            parallel(tasks_.size(),
                     [&](auto lane, auto t)
                     {
                         for (auto i = tasks_[t].pre_begin; i < tasks_[t].pre_end; ++i)
                             fn(lane, pre.at(i));
                     });
        }
        template <class Fn> void batches(std::uint64_t count, Fn &&fn) const
        {
            parallel(count, std::forward<Fn>(fn));
        }
        template <class Fn> void independent(std::uint64_t count, Fn &&fn) const
        {
            constexpr std::uint64_t chunk = 4096;
            parallel((count + chunk - 1u) / chunk,
                     [&](auto lane, auto task)
                     {
                         auto end = std::min(count, (task + 1u) * chunk);
                         for (auto i = task * chunk; i < end; ++i)
                             fn(lane, i);
                     });
        }

      private:
        static const SpqrTraversalPlan &
        checked_plan(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                     const SpqrTraversalPlan &plan)
        {
            require_spqr_traversal_plan_binding(tree, plan);
            if (tree.compact_backed() && !tree.has_transient_parent_edges())
                throw std::invalid_argument(
                    "subtree executor requires prepared compact navigation");
            return plan;
        }
    };

    inline SpqrTopologyCertificate
    subtree_certificate(const SpqrTraversalPlan &plan,
                        const std::vector<std::unique_ptr<CountingRawTopologySink>> &sinks,
                        const std::vector<std::uint64_t> &post,
                        const std::vector<std::uint64_t> &pre)
    {
        SpqrTopologyCertificate result;
        result.trees = 1;
        result.tree_nodes = plan.tree_node_count();
        result.tree_arcs = plan.tree_arc_count();
        for (std::size_t i = 0; i < sinks.size(); ++i)
        {
            result.postorder_visits += post.at(i);
            result.preorder_visits += pre.at(i);
            result.pair_factors += sinks[i]->pair_factors();
            result.clique_factors += sinks[i]->clique_factors();
            result.clique_endpoints += sinks[i]->clique_endpoints();
            result.clique_exceptions += sinks[i]->clique_exceptions();
        }
        if (result.postorder_visits != result.tree_nodes ||
            result.preorder_visits != result.tree_nodes)
            throw std::logic_error("subtree traversal coverage");
        result.reroot_edges = result.tree_arcs;
        return result;
    }
}

// Lets the SP compression solver read SP reduction data straight from the mapped file
// This data may point into the mapped file or a snapshot, so keep both alive while in use
namespace spqr_partition_index::spqr_view
{

    struct MappedSpReductionSnapshot
    {
        SpCompressTreeView tree{};
        SpCompressSnapshotView snapshot{};
        SpCompressCoreSpqrSnapshot core_spqr{};
        bool has_core_spqr = false;
        const std::uint32_t *core_node_inv = nullptr;
        std::uint32_t core_node_inv_len = 0;
        // Blocks of format version 4 are decoded into the layout Rust expects. Versions 1 to 3 need no copy
        std::vector<SpCompressNode> decoded_nodes;
        std::vector<SpCompressChildRef> decoded_children;
        std::vector<SpCompressCoreEdge> decoded_core_edges;
        std::vector<SkeletonEdge> decoded_core_skeleton_edges;
    };

    // Points to the block's input edge list without copying. Endpoints are (source, target) pairs
    struct SpReductionInputCatalogView
    {
        const std::uint32_t *endpoints = nullptr;
        std::uint64_t endpoints_len = 0;
        const std::uint32_t *edge_ids = nullptr;
        std::uint64_t edge_ids_len = 0;
        // Arcs are in input order, so an arc id is edge_id_begin plus its local index. No id array needed
        bool implicit_dense_edge_ids = false;
        std::uint32_t edge_id_begin = 0;
    };

    // Reads a saved SP reduction. `out` points into itself, so do not move it.
    // Returns false and sets error if the saved data is incomplete
    bool bind_mapped_sp_reduction_snapshot(const SpqrBlockView &block,
                                           MappedSpReductionSnapshot &out,
                                           std::string *error = nullptr);
    bool bind_mapped_sp_reduction_snapshot(const SpqrBlockView &block,
                                           const SpReductionInputCatalogView &input_catalog,
                                           MappedSpReductionSnapshot &out,
                                           std::string *error = nullptr,
                                           bool materialize_wide_tree = true);

    // Same, for arrays built in memory. Keep them alive and unchanged while in use
    bool bind_owned_sp_reduction_snapshot(const SpqrTreeBlockData &block,
                                          MappedSpReductionSnapshot &out,
                                          std::string *error = nullptr);
    bool bind_owned_sp_reduction_snapshot(const SpqrTreeBlockData &block,
                                          const SpReductionInputCatalogView &input_catalog,
                                          MappedSpReductionSnapshot &out,
                                          std::string *error = nullptr,
                                          bool materialize_wide_tree = true);

    // Quick check that the block has a saved SP reduction, before loading it fully
    bool has_mapped_sp_reduction_snapshot(const SpqrBlockView &block);

    // Reads an SPQR tree from a stored compressed snapshot, without changing it.
    // One skeleton is built at a time

    class CompactSpqrSkeleton
    {
      public:
        struct VirtualTwin
        {
            std::uint32_t tree_node = invalid_id;
            std::uint32_t edge_index = invalid_id;

            bool valid() const noexcept { return tree_node != invalid_id; }
        };

        CompactSpqrSkeleton() = default;

        bool valid() const noexcept { return tree_node_ != invalid_id; }
        std::uint32_t tree_node() const noexcept { return tree_node_; }
        std::uint32_t node_count() const noexcept { return view_.node_count; }
        std::uint32_t edge_count() const noexcept { return view_.edges_len; }

        BorrowedSpqrSpan<std::uint32_t> mapping() const noexcept
        {
            return {view_.mapping_ptr, view_.mapping_len};
        }
        std::uint32_t original(std::uint32_t local_node) const;

        BorrowedSpqrSpan<SpCompressLogicalSkeletonEdge> edges() const noexcept
        {
            return {view_.edges_ptr, view_.edges_len};
        }
        const SpCompressLogicalSkeletonEdge &edge(std::uint32_t local_edge) const;
        bool is_virtual(std::uint32_t local_edge) const;
        std::uint32_t real_edge(std::uint32_t local_edge) const;
        VirtualTwin twin(std::uint32_t local_edge) const;
        VirtualTwin virtual_twin(std::uint32_t local_edge) const { return twin(local_edge); }

      private:
        friend class CompactSpqrTree;

        CompactSpqrSkeleton(std::uint32_t tree_node, SpCompressLogicalSkeletonView view) noexcept
            : tree_node_(tree_node), view_(view)
        {
        }

        std::uint32_t tree_node_ = invalid_id;
        SpCompressLogicalSkeletonView view_{};
    };

    class CompactSpqrTree
    {
      public:
        CompactSpqrTree() = default;
        CompactSpqrTree(const CompactSpqrTree &) = delete;
        CompactSpqrTree &operator=(const CompactSpqrTree &) = delete;
        CompactSpqrTree(CompactSpqrTree &&) noexcept = default;
        CompactSpqrTree &operator=(CompactSpqrTree &&) noexcept = default;

        // Always takes over the handle and frees it, even on error
        static CompactSpqrTree bind_handle(std::uint32_t block_id, std::uint32_t input_edge_count,
                                           SpCompressHandle *handle);
        // Takes over a compressed tree that Rust already built
        static CompactSpqrTree bind_plan(std::uint32_t block_id, std::uint32_t input_edge_count,
                                         SpCompressLogicalPlan *plan);
        static CompactSpqrTree bind_owned(std::uint32_t block_id, const SpqrTreeBlockData &block);
        static CompactSpqrTree bind_owned(std::uint32_t block_id, const SpqrTreeBlockData &block,
                                          const SpReductionInputCatalogView &input_catalog);
        static CompactSpqrTree bind_mapped(const SpqrBlockView &block);
        static CompactSpqrTree bind_mapped(const SpqrBlockView &block,
                                           const SpReductionInputCatalogView &input_catalog);

        bool valid() const noexcept;
        // Points into the reduction data, which plan_ keeps alive, so nothing is copied
        const SpCompressNativeMacroView *native_macro_view() const noexcept
        {
            return native_macro_view_.tree.input_endpoints_ptr ? &native_macro_view_ : nullptr;
        }
        const SpqrTree *native_core_tree() const noexcept { return native_macro_view_.core_spqr; }
        std::vector<std::uint32_t> native_macro_p_owners() const;
        std::uint32_t block() const noexcept { return block_id_; }
        std::uint32_t input_edge_count() const noexcept { return input_edge_count_; }
        std::uint32_t root() const noexcept { return view_.root; }
        std::uint32_t tree_node_count() const noexcept { return view_.node_count; }
        std::uint8_t node_type(std::uint32_t tree_node) const;
        haplobubble::spqr_topology::SpqrTraversalColumns traversal_columns() const;
        CompactSpqrSkeleton skeleton(std::uint32_t tree_node) const;
        std::array<std::uint32_t, 2> parallel_poles(std::uint32_t tree_node) const;
        bool leaf_triangle(std::uint32_t tree_node, std::array<std::uint32_t, 7> &recipe) const;
        // Call before sharing the tree between threads. Readers only hold scratch,
        // and the shared SP compression data outlives them all
        void prepare_readers() const;
        // Only a query that holds this tree alone and frees its input may drop this lookup
        std::uint64_t release_core_owner_index_for_consuming_query();
        // Use the block's endpoint rows in place instead of a copy. The rows must outlive this tree
        // Returns the bytes freed, or 0 if the copy was kept
        std::uint64_t borrow_input_endpoints_for_consuming_query(const std::uint32_t *rows,
                                                                 std::uint64_t pairs);
        // Heap bytes held by this object, including the reduction plan and core cache
        std::uint64_t retained_heap_bytes() const;
        // Shares the compressed tree with the minimum reader, without rebuilding or copying it
        std::shared_ptr<SpCompressLogicalPlan> private_minimum_plan_lease() const noexcept
        {
            return plan_;
        }
        CompactSpqrTree make_reader() const;
        BorrowedSpqrSpan<std::uint32_t> parent_edges() const;
        BorrowedSpqrSpan<std::uint32_t> parent_twin_edges() const;
        BorrowedSpqrSpan<std::uint8_t> real_edge_s_memberships() const;
        // Builds one skeleton in reusable scratch, without expanding the whole tree
        BorrowedSpqrSkeleton borrowed_skeleton(std::uint32_t tree_node) const;
        // After reader threads join, return the CSR of an R node only if it is cached. Never build one
        std::optional<BorrowedSpqrSkeleton>
        borrow_prepared_rigid_csr_after_join(std::uint32_t tree_node) const;
        // Lazy O(E) table, built on first call. Hot paths avoid it
        std::uint32_t edge_owner(std::uint32_t input_edge) const;
        void validate_virtual_twins() const;

      private:
        struct PlanDeleter
        {
            void operator()(SpCompressLogicalPlan *plan) const noexcept;
        };
        using PlanPtr = std::shared_ptr<SpCompressLogicalPlan>;
        struct ReaderDeleter
        {
            void operator()(SpCompressLogicalReader *reader) const noexcept;
        };
        using ReaderPtr = std::unique_ptr<SpCompressLogicalReader, ReaderDeleter>;

        static CompactSpqrTree bind_snapshot(std::uint32_t block_id, std::uint32_t input_edge_count,
                                             const SpCompressSnapshotView &snapshot);
        void validate_binding() const;

        std::uint32_t block_id_ = invalid_id;
        std::uint32_t input_edge_count_ = 0u;
        PlanPtr plan_{};
        SpCompressNativeMacroView native_macro_view_{};
        mutable ReaderPtr reader_{};
        SpCompressLogicalPlanView view_{};
        mutable std::uint32_t cached_skeleton_node_ = invalid_id;
        mutable SpCompressLogicalSkeletonView cached_skeleton_{};
        mutable std::uint32_t cached_triangle_node_ = invalid_id;
        mutable std::array<std::uint32_t, 8> cached_triangle_{};

        struct BorrowedStorage
        {
            struct NativeRigidDeleter
            {
                void operator()(SpCompressNativeRigidReader *reader) const noexcept;
            };
            std::uint32_t node = invalid_id;
            std::uint8_t implicit_kind = 0u;
            std::vector<std::uint32_t> mapping, offsets, incidences, cursor;
            std::vector<SpqrSkeletonEdgeRecord> edges;
            // Member order matters, because the reader is freed before its plan
            PlanPtr native_plan;
            std::unique_ptr<SpCompressNativeRigidReader, NativeRigidDeleter> native_reader;
            SpCompressNativeRigidView native_view{};
            std::unique_ptr<NativeRigidCsr> native_csr;
        };
        struct SharedCoreCache
        {
            std::mutex mutex;
            // Only R node data is cached here. S and P node data is small and lives in each reader's scratch
            std::unordered_map<std::uint32_t, std::shared_ptr<BorrowedStorage>> cores;
            std::array<std::shared_ptr<BorrowedStorage>, 2> large_series;
            std::array<std::atomic<std::uint32_t>, 2> large_series_nodes{{invalid_id, invalid_id}};
        };
        // Made only by the bind functions, and empty slots (like one per bridge) have no cache
        std::shared_ptr<SharedCoreCache> core_cache_{};
        mutable std::array<std::shared_ptr<BorrowedStorage>, 2> borrowed_slots_;
        void fill_borrowed_storage(std::uint32_t node, BorrowedStorage &storage) const;
        void retain_large_series(const std::shared_ptr<BorrowedStorage> &storage) const;
        BorrowedSpqrSkeleton storage_view(const std::shared_ptr<BorrowedStorage> &storage) const;
        mutable std::vector<std::uint32_t> edge_owners_;
    };

}

// Reads a partitioned index file in place with mmap, without copying it into memory
namespace spqr_partition_index
{

    class MappedOuterV4Index
    {
      public:
        struct ByteSpan
        {
            const std::uint8_t *data = nullptr;
            std::uint64_t size = 0;

            bool empty() const noexcept { return size == 0; }
            std::uint8_t at(std::uint64_t index) const;
        };

        struct U64Span
        {
            const std::uint8_t *bytes = nullptr;
            std::uint64_t size = 0;

            bool empty() const noexcept { return size == 0; }
            bool aligned() const noexcept;
            const std::uint64_t *aligned_data() const noexcept;
            std::uint64_t at(std::uint64_t index) const;
        };

        struct MappedShard
        {
            ShardDescriptor descriptor{};
            std::uint64_t mapping_count = 0;
            std::uint64_t mapping_offset = 0;
            std::uint64_t payload_offset = 0;
            std::uint64_t payload_size = 0;
            bool identity_mapping = false;
        };

        struct MappedSection
        {
            SectionDescriptor descriptor{};
        };

        using SectionShardIndexCallback = std::function<bool(
            const MappedSection &section, ByteSpan section_payload, std::uint64_t &shard_index)>;

        MappedOuterV4Index() = default;
        explicit MappedOuterV4Index(const std::string &path);
        ~MappedOuterV4Index();

        MappedOuterV4Index(const MappedOuterV4Index &) = delete;
        MappedOuterV4Index &operator=(const MappedOuterV4Index &) = delete;

        MappedOuterV4Index(MappedOuterV4Index &&other) noexcept;
        MappedOuterV4Index &operator=(MappedOuterV4Index &&other) noexcept;

        static MappedOuterV4Index open(const std::string &path) { return MappedOuterV4Index(path); }

        void close() noexcept;
        bool valid() const noexcept { return data_ != nullptr; }

        const std::string &path() const noexcept { return path_; }
        std::uint64_t file_size() const noexcept { return file_size_; }
        std::uint64_t directory_offset() const noexcept { return directory_offset_; }
        const GlobalCounts &global_counts() const noexcept { return global_counts_; }

        std::uint64_t shard_count() const noexcept;
        std::uint64_t section_count() const noexcept;
        const std::vector<MappedShard> &shards() const noexcept { return shards_; }
        const std::vector<MappedSection> &sections() const noexcept { return sections_; }

        ByteSpan mapped_bytes() const noexcept { return {data_, file_size_}; }

        const MappedShard &shard(std::uint64_t shard_index) const;
        const MappedSection &section(std::uint64_t section_index) const;

        U64Span shard_mapping(std::uint64_t shard_index) const;
        U64Span shard_mapping(const MappedShard &shard) const;
        ByteSpan shard_payload(std::uint64_t shard_index) const;
        ByteSpan shard_payload(const MappedShard &shard) const;

        ByteSpan section_payload(std::uint64_t section_index) const;
        ByteSpan section_payload(const MappedSection &section) const;

        const MappedSection *find_unique_section(const SectionType &type) const;
        const MappedSection *
        find_section_for_shard(const SectionType &type, std::uint64_t shard_index,
                               const SectionShardIndexCallback &read_shard_index) const;

        // Optional cache for section types read with one decoder per part. Headers are checked once
        // All callers of a section type must decode it the same way
        const MappedSection *
        find_indexed_section_for_shard(const SectionType &type, std::uint64_t shard_index,
                                       const SectionShardIndexCallback &read_shard_index) const;

        static std::uint32_t read_u32(ByteSpan bytes, std::uint64_t offset, const char *context);
        static std::uint64_t read_u64(ByteSpan bytes, std::uint64_t offset, const char *context);

      private:
        struct SectionLookupCache;
        std::shared_ptr<SectionLookupCache> section_lookup_cache_;
        void parse_outer_v4();
        void require_open() const;
        ByteSpan span_at(std::uint64_t offset, std::uint64_t size) const;

        std::string path_;
        int fd_ = -1;
        const std::uint8_t *data_ = nullptr;
        std::size_t mapping_size_ = 0;
        std::uint64_t file_size_ = 0;
        std::uint64_t directory_offset_ = 0;
        GlobalCounts global_counts_{};
        std::vector<MappedShard> shards_;
        std::vector<MappedSection> sections_;
    };

    class MappedPartitionViews
    {
      public:
        struct ShardViews
        {
            const MappedOuterV4Index::MappedShard *shard = nullptr;
            const MappedOuterV4Index::MappedSection *spqr_section = nullptr;
            const MappedOuterV4Index::MappedSection *topology_section = nullptr;
            spqr_view::SpqrView spqr;
            topology_view::MappedTopologyView topology;

            bool valid() const noexcept
            {
                return shard != nullptr && spqr.valid() && topology.valid();
            }
        };

        MappedPartitionViews() = default;
        explicit MappedPartitionViews(const std::string &path);

        MappedPartitionViews(const MappedPartitionViews &) = delete;
        MappedPartitionViews &operator=(const MappedPartitionViews &) = delete;
        MappedPartitionViews(MappedPartitionViews &&) noexcept = default;
        MappedPartitionViews &operator=(MappedPartitionViews &&) noexcept = default;

        static MappedPartitionViews open(const std::string &path)
        {
            return MappedPartitionViews(path);
        }

        bool valid() const noexcept { return index_.valid(); }
        const MappedOuterV4Index &index() const noexcept { return index_; }
        std::uint64_t shard_count() const noexcept { return index_.shard_count(); }

        const MappedOuterV4Index::MappedSection *
        find_spqr_view_section(std::uint64_t shard_index) const;
        const MappedOuterV4Index::MappedSection *
        find_topology_section(std::uint64_t shard_index) const;
        ShardViews bind_shard(std::uint64_t shard_index) const;
        std::optional<ShardViews> try_bind_shard(std::uint64_t shard_index) const;

      private:
        MappedOuterV4Index index_;
    };

    // Reads the node names section of a mapped index file in place, without copying it

    // a node name, read in place without copying, must not outlive the mmap
    class BorrowedGlobalNodeName
    {
      public:
        enum class Kind : std::uint8_t
        {
            string,
            numeric,
        };

        static BorrowedGlobalNodeName from_string(std::string_view value) noexcept;
        static BorrowedGlobalNodeName from_numeric(std::uint64_t value) noexcept;

        Kind kind() const noexcept { return kind_; }
        bool is_string() const noexcept { return kind_ == Kind::string; }
        bool is_numeric() const noexcept { return kind_ == Kind::numeric; }

        std::string_view string_view_value() const;
        std::uint64_t numeric_value() const;

        friend bool operator==(const BorrowedGlobalNodeName &left,
                               const BorrowedGlobalNodeName &right) noexcept;
        friend bool operator!=(const BorrowedGlobalNodeName &left,
                               const BorrowedGlobalNodeName &right) noexcept
        {
            return !(left == right);
        }

      private:
        Kind kind_ = Kind::string;
        std::uint64_t numeric_ = 0;
        std::string_view string_{};
    };

    // hashes the printed name, so number 12 and string "12" are equal and hash the same
    struct BorrowedGlobalNodeNameHash
    {
        std::size_t operator()(const BorrowedGlobalNodeName &value) const noexcept;
    };

    struct GlobalNameAliasCertificate
    {
        std::uint64_t ordinal_count = 0;
        std::uint64_t canonical_name_count = 0;
        std::uint64_t aliased_ordinal_count = 0;
        std::uint64_t alias_class_count = 0;

        bool injective() const noexcept { return aliased_ordinal_count == 0; }
        bool has_aliases() const noexcept { return !injective(); }
    };

    // Reads the stored node names in place. The mapping must outlive it and every name it returns.
    // The u64 offsets sit at unaligned offsets 28 and 44, so read them with memcpy
    class MappedGlobalNodeNamesView
    {
      public:
        using ByteSpan = MappedOuterV4Index::ByteSpan;

        MappedGlobalNodeNamesView() = default;
        explicit MappedGlobalNodeNamesView(ByteSpan payload);

        static MappedGlobalNodeNamesView bind_shallow(ByteSpan payload)
        {
            return MappedGlobalNodeNamesView(payload);
        }

        bool valid() const noexcept { return valid_; }
        std::uint32_t source_version() const noexcept { return source_version_; }
        gfa_wide::NodeNameMode mode() const noexcept { return mode_; }
        std::uint64_t count() const noexcept { return count_; }
        std::uint64_t trash_begin() const noexcept { return trash_begin_; }
        std::uint64_t numeric_base() const noexcept { return numeric_base_; }
        bool has_stored_names() const noexcept { return mode_ == gfa_wide::NodeNameMode::stored; }

        BorrowedGlobalNodeName name(std::uint64_t ordinal) const;

        // Numeric names take O(1) memory. Stored names cost one 64 bit hash and two 32 bit order entries each
        GlobalNameAliasCertificate alias_certificate() const;

      private:
        void parse(ByteSpan payload);
        void require_valid() const;
        std::uint64_t stored_offset(std::uint64_t index) const;

        ByteSpan payload_{};
        bool valid_ = false;
        std::uint32_t source_version_ = 0;
        gfa_wide::NodeNameMode mode_ = gfa_wide::NodeNameMode::stored;
        std::uint64_t count_ = 0;
        std::uint64_t trash_begin_ = 0;
        std::uint64_t numeric_base_ = 0;
        std::uint64_t offsets_offset_ = 0;
        std::uint64_t offset_count_ = 0;
        std::uint64_t bytes_offset_ = 0;
        std::uint64_t byte_count_ = 0;
    };

}

// Reads the directed graph (both orientations of each node) from a mapped file
// Holds only the graph, blocks, degrees and SPQR trees. No bubble or haplotype data
namespace spqr_partition_index::split_view
{

    // The last NUL is padding, and versions are stored in the section header, not here
    inline constexpr SectionType dir_spqr_section_type = {'D', 'I', 'R', 'S', 'P', 'Q', 'R', '\0'};
    inline constexpr std::array<char, 8> magic = {'B', 'F', 'D', 'I', 'R', 'S', 'P', 'Q'};
    inline constexpr std::uint32_t format_version = 1;
    inline constexpr std::uint32_t semantic_version = 1;
    inline constexpr std::uint32_t invalid_id = std::numeric_limits<std::uint32_t>::max();
    inline constexpr std::uint64_t invalid_u64 = std::numeric_limits<std::uint64_t>::max();

    enum class GraphProfile : std::uint32_t
    {
        oriented_bidirected = 1,
        oriented_directed = 2
    };

    enum class SplitViewWriteMode : std::uint32_t
    {
        full_all_superbubbles = 1,
        tree_traversal_only = 2
    };

    // Each bit promises a property of the stored data, it is not a cache
    // Reloading for `all` fails if any required bit is missing
    inline constexpr std::uint64_t canonical_interleaved_projection_capability = 1ull << 0;
    inline constexpr std::uint64_t deduplicated_out_csr_capability = 1ull << 1;
    inline constexpr std::uint64_t exact_global_degrees_capability = 1ull << 2;
    inline constexpr std::uint64_t component_ranges_capability = 1ull << 3;
    inline constexpr std::uint64_t block_decomposition_capability = 1ull << 4;
    inline constexpr std::uint64_t exact_block_degrees_capability = 1ull << 5;
    inline constexpr std::uint64_t raw_arc_provenance_capability = 1ull << 6;
    inline constexpr std::uint64_t embedded_spqr_view_v2_capability = 1ull << 7;
    inline constexpr std::uint64_t whole_block_structure_capability = 1ull << 8;
    inline constexpr std::uint64_t tree_traversal_capability = 1ull << 9;
    // Set in tree only files. block_arcs then holds the arc list, and the global arcs column is left out
    inline constexpr std::uint64_t block_arcs_authoritative_capability = 1ull << 10;
    // Small record format. Degrees and arc ids come from the block arc list,
    // so each saved record keeps only split_vertex (4 B) and source and target (8 B)
    inline constexpr std::uint64_t compact_block_records_capability = 1ull << 11;
    inline constexpr std::uint64_t all_superbubbles_capabilities =
        canonical_interleaved_projection_capability | deduplicated_out_csr_capability |
        exact_global_degrees_capability | component_ranges_capability |
        block_decomposition_capability | exact_block_degrees_capability |
        raw_arc_provenance_capability | embedded_spqr_view_v2_capability |
        whole_block_structure_capability;
    inline constexpr std::uint64_t legacy_tree_traversal_capabilities =
        canonical_interleaved_projection_capability | component_ranges_capability |
        block_decomposition_capability | exact_block_degrees_capability |
        raw_arc_provenance_capability | embedded_spqr_view_v2_capability |
        tree_traversal_capability;
    inline constexpr std::uint64_t block_arc_tree_traversal_capabilities =
        canonical_interleaved_projection_capability | component_ranges_capability |
        block_decomposition_capability | exact_block_degrees_capability |
        embedded_spqr_view_v2_capability | tree_traversal_capability |
        block_arcs_authoritative_capability;
    inline constexpr std::uint64_t tree_traversal_capabilities =
        block_arc_tree_traversal_capabilities | compact_block_records_capability;
    inline constexpr std::uint64_t known_capabilities =
        all_superbubbles_capabilities | legacy_tree_traversal_capabilities |
        block_arc_tree_traversal_capabilities | tree_traversal_capabilities;

    inline constexpr std::uint8_t reverse_complement_arc_flag = 1u << 0;
    inline constexpr std::uint8_t allowed_arc_flags = reverse_complement_arc_flag;

    struct SplitViewArrayRefDisk
    {
        std::uint64_t offset = 0;
        std::uint64_t count = 0;
    };

    struct SplitViewPreambleDisk
    {
        std::array<char, 8> magic{};
        std::uint32_t version = 0;
        std::uint32_t header_offset = 0;
    };

    enum class SplitViewArray : std::uint32_t
    {
        vertex_degrees = 0,
        out_offsets,
        arcs,
        components,
        blocks,
        block_vertices,
        block_arcs,
        embedded_spqr_view,
        count
    };

    inline constexpr std::size_t split_view_array_count =
        static_cast<std::size_t>(SplitViewArray::count);

    struct alignas(8) SplitViewHeaderDisk
    {
        std::array<char, 8> magic{};
        std::uint32_t version = 0;
        std::uint32_t header_bytes = 0;
        std::uint64_t total_bytes = 0;
        std::uint64_t shard_index = invalid_u64;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t capabilities = 0;
        std::uint32_t semantic_version = 0;
        GraphProfile graph_profile = GraphProfile::oriented_bidirected;
        std::uint64_t raw_node_count = 0;
        std::uint64_t raw_edge_count = 0;
        std::uint64_t split_vertex_count = 0;
        std::uint64_t arc_count = 0;
        std::uint64_t component_count = 0;
        std::uint64_t block_count = 0;
        std::array<SplitViewArrayRefDisk, split_view_array_count> arrays{};
    };

    // Split vertex i is local node i/2, even is forward (+) and odd is reverse (-)
    // Only the degrees are stored here
    struct SplitVertexDegreeRecord
    {
        std::uint32_t global_in = 0;
        std::uint32_t global_out = 0;
    };

    // The source is given by the out_offsets range. Targets only go up within it.
    // raw_edge and flags tell which original arc is kept when parallel arcs merge
    struct SplitArcRecord
    {
        std::uint32_t target = invalid_id;
        std::uint32_t raw_edge = invalid_id;
        std::uint8_t flags = 0;
        std::array<std::uint8_t, 3> reserved{};
    };

    // Each component covers one range of the global arrays, in component order
    struct alignas(8) SplitComponentRecord
    {
        std::uint64_t vertex_begin = 0;
        std::uint64_t vertex_end = 0;
        std::uint64_t arc_begin = 0;
        std::uint64_t arc_end = 0;
        std::uint64_t block_begin = 0;
        std::uint64_t block_end = 0;
    };

    // block_vertices and block_arcs keep the local order used to build the SPQR block
    struct alignas(8) SplitBlockRecord
    {
        std::uint32_t component = invalid_id;
        std::uint32_t spqr_block = invalid_id;
        std::uint64_t vertex_begin = 0;
        std::uint64_t vertex_end = 0;
        std::uint64_t arc_begin = 0;
        std::uint64_t arc_end = 0;
    };

    struct SplitBlockVertexRecord
    {
        std::uint32_t split_vertex = invalid_id;
        std::uint32_t local_in = 0;
        std::uint32_t local_out = 0;
    };

    struct SplitBlockArcRecord
    {
        std::uint32_t source = invalid_id; // block local vertex
        std::uint32_t target = invalid_id; // block local vertex
        std::uint32_t arc = invalid_id;    // dense global arc id
    };

    struct CompactSplitBlockVertexRecordDisk
    {
        std::uint32_t split_vertex = invalid_id;
    };

    struct CompactSplitBlockArcRecordDisk
    {
        std::uint32_t source = invalid_id;
        std::uint32_t target = invalid_id;
    };

    static_assert(sizeof(CompactSplitBlockVertexRecordDisk) == 4u);
    static_assert(sizeof(CompactSplitBlockArcRecordDisk) == 8u);

    class SplitBlockVertexColumn
    {
      public:
        const SplitBlockVertexRecord *data = nullptr;
        const CompactSplitBlockVertexRecordDisk *compact_data = nullptr;
        std::uint64_t size = 0u;

        bool empty() const noexcept { return size == 0u; }
        SplitBlockVertexRecord at(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("DIRSPQR block vertex index");
            if (data != nullptr)
                return data[static_cast<std::size_t>(index)];
            if (compact_data == nullptr)
            {
                throw std::runtime_error("DIRSPQR block vertex column is unbound");
            }
            return {compact_data[static_cast<std::size_t>(index)].split_vertex, 0u, 0u};
        }
        // Reads only the vertex. The small record format stores no degrees
        std::uint32_t split_vertex_at(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("DIRSPQR block vertex index");
            if (data != nullptr)
            {
                return data[static_cast<std::size_t>(index)].split_vertex;
            }
            if (compact_data == nullptr)
            {
                throw std::runtime_error("DIRSPQR block vertex column is unbound");
            }
            return compact_data[static_cast<std::size_t>(index)].split_vertex;
        }
        SplitBlockVertexColumn subspan(std::uint64_t begin, std::uint64_t end) const
        {
            if (begin > end || end > size)
            {
                throw std::out_of_range("DIRSPQR block vertex subspan");
            }
            SplitBlockVertexColumn result = *this;
            if (result.data != nullptr)
                result.data += static_cast<std::size_t>(begin);
            if (result.compact_data != nullptr)
            {
                result.compact_data += static_cast<std::size_t>(begin);
            }
            result.size = end - begin;
            return result;
        }
    };

    class SplitBlockArcColumn
    {
      public:
        const SplitBlockArcRecord *data = nullptr;
        const CompactSplitBlockArcRecordDisk *compact_data = nullptr;
        std::uint64_t size = 0u;
        std::uint64_t global_begin = 0u;

        bool empty() const noexcept { return size == 0u; }
        SplitBlockArcRecord at(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("DIRSPQR block arc index");
            if (data != nullptr)
                return data[static_cast<std::size_t>(index)];
            if (compact_data == nullptr || global_begin > invalid_id - index)
            {
                throw std::runtime_error("DIRSPQR compact block arc column is invalid");
            }
            const auto &record = compact_data[static_cast<std::size_t>(index)];
            return {record.source, record.target, static_cast<std::uint32_t>(global_begin + index)};
        }
        SplitBlockArcColumn subspan(std::uint64_t begin, std::uint64_t end) const
        {
            if (begin > end || end > size)
            {
                throw std::out_of_range("DIRSPQR block arc subspan");
            }
            SplitBlockArcColumn result = *this;
            if (result.data != nullptr)
                result.data += static_cast<std::size_t>(begin);
            if (result.compact_data != nullptr)
            {
                result.compact_data += static_cast<std::size_t>(begin);
            }
            result.global_begin += begin;
            result.size = end - begin;
            return result;
        }
    };

    static_assert(sizeof(SplitViewArrayRefDisk) == 16, "DIRSPQR array references must be stable");
    static_assert(sizeof(SplitViewPreambleDisk) == 16, "DIRSPQR preamble must be stable");
    static_assert(sizeof(SplitViewHeaderDisk) == 240, "DIRSPQR header must be stable");
    static_assert(sizeof(SplitVertexDegreeRecord) == 8, "DIRSPQR degree records must be stable");
    static_assert(sizeof(SplitArcRecord) == 12, "DIRSPQR arc records must be stable");
    static_assert(sizeof(SplitComponentRecord) == 48, "DIRSPQR component records must be stable");
    static_assert(sizeof(SplitBlockRecord) == 40, "DIRSPQR block records must be stable");
    static_assert(sizeof(SplitBlockVertexRecord) == 12,
                  "DIRSPQR block-vertex records must be stable");
    static_assert(sizeof(SplitBlockArcRecord) == 12, "DIRSPQR block-arc records must be stable");

    struct RawProjection
    {
        std::uint64_t raw_ordinal = 0;
        bool reverse = false;
    };

    inline constexpr RawProjection project_split_vertex(std::uint32_t split) noexcept
    {
        return {static_cast<std::uint64_t>(split >> 1u), (split & 1u) != 0};
    }

    struct SplitGraphData
    {
        std::uint64_t shard_index = invalid_u64;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        GraphProfile graph_profile = GraphProfile::oriented_bidirected;
        std::uint64_t raw_node_count = 0;
        std::uint64_t raw_edge_count = 0;

        std::vector<SplitVertexDegreeRecord> vertex_degrees;
        std::vector<std::uint64_t> out_offsets;
        std::vector<SplitArcRecord> arcs;
        std::vector<SplitComponentRecord> components;
        std::vector<SplitBlockRecord> blocks;
        std::vector<SplitBlockVertexRecord> block_vertices;
        std::vector<SplitBlockArcRecord> block_arcs;
    };

    struct SplitViewData
    {
        SplitGraphData graph;
        std::vector<spqr_view::SpqrTreeBlockData> spqr_blocks;
        // Only filled when built directly in memory, and then spqr_blocks stays empty.
        // Never saved
        std::vector<spqr_view::CompactSpqrTree> transient_compact_spqr_blocks;
    };

    // Marks data that passed the full check. Don't move or change it while this lives
    class ValidatedSplitViewData
    {
      public:
        ValidatedSplitViewData(const ValidatedSplitViewData &) = default;
        ValidatedSplitViewData &operator=(const ValidatedSplitViewData &) = default;

        const SplitViewData &data() const noexcept { return *data_; }

      private:
        explicit ValidatedSplitViewData(const SplitViewData &data) noexcept : data_(&data) {}

        friend ValidatedSplitViewData validate_split_view_data_once(const SplitViewData &data);

        const SplitViewData *data_ = nullptr;
    };

    void validate_split_graph_data(const SplitGraphData &data);
    void validate_split_view_data(const SplitViewData &data);
    ValidatedSplitViewData validate_split_view_data_once(const SplitViewData &data);

    // Writes the graph columns, then streams the SPQR data. graph must outlive this,
    // and the stream must be seekable since finish() goes back to patch the header
    class SplitViewStreamWriter final
    {
      public:
        SplitViewStreamWriter(std::ostream &out, const SplitGraphData &graph);
        SplitViewStreamWriter(std::ostream &out, const ValidatedSplitViewData &validated);
        SplitViewStreamWriter(std::ostream &out, const ValidatedSplitViewData &validated,
                              SplitViewWriteMode mode);
        // Writes as it goes. The graph is checked here and each append() checks its block
        SplitViewStreamWriter(std::ostream &out, const SplitGraphData &graph,
                              SplitViewWriteMode mode);
        ~SplitViewStreamWriter();

        SplitViewStreamWriter(const SplitViewStreamWriter &) = delete;
        SplitViewStreamWriter &operator=(const SplitViewStreamWriter &) = delete;

        void append(const spqr_view::SpqrTreeBlockData &tree);
        void append_validated(const ValidatedSplitViewData &validated);
        void finish();

        std::uint64_t header_file_offset() const noexcept { return header_file_offset_; }
        std::uint64_t spqr_header_file_offset() const;
        SplitViewHeaderDisk bound_header(std::uint64_t shard_offset,
                                         std::uint64_t shard_size) const;
        spqr_view::SpqrViewHeaderDisk bound_spqr_header(std::uint64_t shard_offset,
                                                        std::uint64_t shard_size) const;

      private:
        SplitViewStreamWriter(std::ostream &out, const SplitGraphData &graph,
                              bool graph_is_validated, SplitViewWriteMode mode);

        std::ostream *out_ = nullptr;
        const SplitGraphData *graph_ = nullptr;
        SplitViewHeaderDisk header_{};
        std::uint64_t header_file_offset_ = 0;
        std::uint64_t spqr_payload_file_offset_ = 0;
        std::uint64_t appended_blocks_ = 0;
        std::unique_ptr<spqr_view::SpqrViewStreamWriter> spqr_writer_;
        bool finished_ = false;
    };

    void write_split_view(std::ostream &out, const SplitViewData &data);
    void write_split_view_validated(std::ostream &out, const ValidatedSplitViewData &validated);
    void write_split_tree_view_validated(std::ostream &out,
                                         const ValidatedSplitViewData &validated);
    void write_split_tree_view_validated_bound(std::ostream &out,
                                               const ValidatedSplitViewData &validated,
                                               std::uint64_t shard_offset,
                                               std::uint64_t shard_size);

    template <class T> struct MappedColumn
    {
        const T *data = nullptr;
        std::uint64_t size = 0;

        const T &at(std::uint64_t index) const
        {
            if (data == nullptr || index >= size)
            {
                throw std::out_of_range("DIRSPQR column index");
            }
            return data[static_cast<std::size_t>(index)];
        }

        bool empty() const noexcept { return size == 0; }

        MappedColumn subspan(std::uint64_t begin, std::uint64_t end) const
        {
            if (begin > end || end > size)
            {
                throw std::out_of_range("DIRSPQR column subspan");
            }
            if (begin == end)
                return {nullptr, 0};
            return {data + static_cast<std::size_t>(begin), end - begin};
        }
    };

    class SplitView;

    class SplitBlockView
    {
      public:
        SplitBlockView() = default;

        bool valid() const noexcept { return owner_ != nullptr; }
        std::uint64_t index() const noexcept { return index_; }
        const SplitBlockRecord &record() const;
        SplitBlockVertexColumn vertices() const;
        SplitBlockArcColumn arcs() const;
        spqr_view::SpqrBlockView spqr_block() const;
        const spqr_view::SpqrTreeBlockData *owned_spqr_block() const noexcept;
        const spqr_view::CompactSpqrTree *owned_compact_spqr_block() const noexcept;

      private:
        friend class SplitView;
        SplitBlockView(const SplitView *owner, std::uint64_t index) noexcept
            : owner_(owner), index_(index)
        {
        }

        const SplitView *owner_ = nullptr;
        std::uint64_t index_ = 0;
    };

    // Reads one directed SPQR section in place. The caller keeps the mapped file open
    // bind_shallow checks headers and bounds. bind_full_validate also checks every value
    class SplitView
    {
      public:
        SplitView() = default;

        // Reads one component kept by the caller, without copying. The data must stay alive
        static SplitView bind_owned(const SplitViewData &data);
        static SplitView bind_owned(const ValidatedSplitViewData &validated);
        // Only for direct builds. All sizes must be set before calling this
        static SplitView bind_owned_graph_for_streaming(const SplitGraphData &graph);
        static SplitView bind_shallow(const void *section_bytes, std::uint64_t section_size);
        static SplitView bind_full_validate(const void *section_bytes, std::uint64_t section_size);
        static SplitView bind_for_all_superbubbles(const void *section_bytes,
                                                   std::uint64_t section_size,
                                                   GraphProfile expected_profile,
                                                   bool full_validate = false);
        static SplitView bind_for_tree_traversal(const void *section_bytes,
                                                 std::uint64_t section_size,
                                                 GraphProfile expected_profile,
                                                 bool full_validate = false);

        bool valid() const noexcept { return owned_graph_ != nullptr || header_ != nullptr; }
        const SplitViewHeaderDisk &header() const;

        MappedColumn<SplitVertexDegreeRecord> vertex_degrees() const;
        MappedColumn<std::uint64_t> out_offsets() const;
        MappedColumn<SplitArcRecord> arcs() const;
        MappedColumn<SplitComponentRecord> components() const;
        MappedColumn<SplitBlockRecord> blocks() const;
        SplitBlockVertexColumn block_vertices() const;
        SplitBlockArcColumn block_arcs() const;

        RawProjection projection(std::uint32_t split_vertex) const;
        MappedColumn<SplitArcRecord> outgoing(std::uint32_t split_vertex) const;
        std::uint32_t arc_source(std::uint32_t arc) const;

        SplitBlockView block(std::uint64_t index) const;
        const spqr_view::SpqrView &spqr_view() const;

        void require_all_superbubbles(GraphProfile expected_profile) const;
        void require_tree_traversal(GraphProfile expected_profile) const;

      private:
        friend class SplitBlockView;

        static SplitView bind_impl(const void *section_bytes, std::uint64_t section_size,
                                   bool full_validate);

        template <class T> MappedColumn<T> column(SplitViewArray array) const
        {
            if (owned_graph_ != nullptr)
            {
#define BF_OWNED_SPLIT_COLUMN(field)                                                               \
    return                                                                                         \
    {                                                                                              \
        reinterpret_cast<const T *>(owned_graph_->field.data()),                                   \
            static_cast<std::uint64_t>(owned_graph_->field.size())                                 \
    }
                switch (array)
                {
                case SplitViewArray::vertex_degrees:
                    BF_OWNED_SPLIT_COLUMN(vertex_degrees);
                case SplitViewArray::out_offsets:
                    BF_OWNED_SPLIT_COLUMN(out_offsets);
                case SplitViewArray::arcs:
                    BF_OWNED_SPLIT_COLUMN(arcs);
                case SplitViewArray::components:
                    BF_OWNED_SPLIT_COLUMN(components);
                case SplitViewArray::blocks:
                    BF_OWNED_SPLIT_COLUMN(blocks);
                case SplitViewArray::block_vertices:
                    BF_OWNED_SPLIT_COLUMN(block_vertices);
                case SplitViewArray::block_arcs:
                    BF_OWNED_SPLIT_COLUMN(block_arcs);
                case SplitViewArray::embedded_spqr_view:
                case SplitViewArray::count:
                    break;
                }
#undef BF_OWNED_SPLIT_COLUMN
                throw std::runtime_error("invalid DIRSPQR: owned column");
            }
            const auto &checked = header();
            const auto &ref = checked.arrays[static_cast<std::size_t>(array)];
            if (ref.count == 0)
                return {nullptr, 0};
            return {reinterpret_cast<const T *>(header_bytes_ + ref.offset), ref.count};
        }

        const std::uint8_t *header_bytes_ = nullptr;
        const SplitViewHeaderDisk *header_ = nullptr;
        const SplitViewData *owned_ = nullptr;
        const SplitGraphData *owned_graph_ = nullptr;
        SplitViewHeaderDisk header_storage_{};
        spqr_view::SpqrView spqr_{};
    };

    // Finds the directed SPQR section of one index part. Only needed to find all superbubbles
    const MappedOuterV4Index::MappedSection *find_dir_spqr_section(const MappedOuterV4Index &index,
                                                                   std::uint64_t shard_index);

    SplitView bind_dir_spqr_for_shard(const MappedOuterV4Index &index, std::uint64_t shard_index,
                                      GraphProfile expected_profile, bool full_validate = false);

    SplitView bind_dir_spqr_tree_for_shard(const MappedOuterV4Index &index,
                                           std::uint64_t shard_index, GraphProfile expected_profile,
                                           bool full_validate = false);

    SplitView bind_dir_spqr_for_shard(const MappedOuterV4Index &index, std::uint64_t shard_index,
                                      const topology_view::MappedTopologyView &topology,
                                      GraphProfile expected_profile, bool full_validate = false);

    SplitView bind_dir_spqr_tree_for_shard(const MappedOuterV4Index &index,
                                           std::uint64_t shard_index,
                                           const topology_view::MappedTopologyView &topology,
                                           GraphProfile expected_profile,
                                           bool full_validate = false);

}
