// Reads the parts of a .spqri file in place with mmap, without copying them into memory. This keeps memory low on
// big graphs, because a query reads only the parts it needs. There are views for the node names, the topology, the
// SPQR trees, the graph with both orientations of each node and the compressed SPQR trees, and a walk that visits a
// tree from a chosen root.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iosfwd>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "io/partitioned_input.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/spqr_topology_types.hpp"
#include "sp_compress.h"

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
    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::uint64_t *cut_vertices, std::uint64_t cut_count);
    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::vector<std::uint64_t> &cut_vertices);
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
    inline constexpr std::uint32_t current_format_version = 2;

    struct SpqrViewFormatVersion
    {
        friend constexpr bool operator==(std::uint32_t lhs, SpqrViewFormatVersion) noexcept
        {
            return lhs == legacy_format_version || lhs == current_format_version;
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
        count
    };

    inline constexpr std::size_t spqr_block_array_v1_count =
        static_cast<std::size_t>(SpqrBlockArray::edge_to_tree_node) + 1u;
    inline constexpr std::size_t spqr_block_array_count =
        static_cast<std::size_t>(SpqrBlockArray::count);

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
        std::array<SpqrViewArrayRefDisk, spqr_block_array_count> arrays{};
    };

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
    static_assert(sizeof(SpReductionNodeRecord) == 32,
                  "SPQRVIEW compression-node records must be stable");
    static_assert(sizeof(SpReductionCoreEdgeRecord) == 16,
                  "SPQRVIEW compression-core-edge records must be stable");
    static_assert(sizeof(SpReductionStatsRecord) == 44,
                  "SPQRVIEW compression-stats records must be stable");
    static_assert(sizeof(SpReductionCoreTreeHeaderRecord) == 8,
                  "SPQRVIEW compression-core-tree header must be stable");

    struct SpqrTreeBlockData
    {
        std::uint32_t block = invalid_id;
        std::uint32_t root = invalid_id;
        std::uint64_t input_edge_count = 0;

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

        std::vector<SpReductionNodeRecord> sp_reduction_nodes;
        std::vector<std::uint64_t> sp_reduction_children;
        std::vector<SpReductionCoreEdgeRecord> sp_reduction_core_edges;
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

    // same bytes as write_spqr_view(), but writes block by block to save memory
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

        std::ostream *out_ = nullptr;
        SpqrViewHeaderDisk header_{};
        std::uint64_t header_file_offset_ = 0;
        std::uint64_t cursor_ = 0;
        std::uint64_t expected_tree_blocks_ = 0;
        std::uint64_t appended_tree_blocks_ = 0;
        std::uint32_t previous_block_ = 0;
        bool has_previous_block_ = false;
        bool finished_ = false;
    };

    void validate_spqr_view_data(const SpqrViewData &data);
    void validate_spqr_tree_blocks(std::uint64_t shard_index,
                                   const std::vector<SpqrTreeBlockData> &tree_blocks);
    void write_spqr_view(std::ostream &out, const SpqrViewData &data);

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
        MappedColumn<SpqrSkeletonEdgeRecord> skeleton_edges() const
        {
            return column<SpqrSkeletonEdgeRecord>(SpqrBlockArray::skeleton_edges);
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
        MappedColumn<SpReductionNodeRecord> sp_reduction_nodes() const
        {
            return column<SpReductionNodeRecord>(SpqrBlockArray::sp_reduction_nodes);
        }
        MappedColumn<std::uint64_t> sp_reduction_children() const
        {
            return column<std::uint64_t>(SpqrBlockArray::sp_reduction_children);
        }
        MappedColumn<SpReductionCoreEdgeRecord> sp_reduction_core_edges() const
        {
            return column<SpReductionCoreEdgeRecord>(SpqrBlockArray::sp_reduction_core_edges);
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
            return column<SpqrSkeletonEdgeRecord>(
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
        bool has_sp_reduction_snapshot() const
        {
            return !sp_reduction_nodes().empty() || !sp_reduction_core_edges().empty() ||
                   !sp_reduction_stats().empty();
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
            return version >= current_format_version ? spqr_block_array_count
                                                     : spqr_block_array_v1_count;
        }

        const SpqrViewArrayRefDisk &array_ref(const SpqrTreeBlockBlobHeaderDisk &blob,
                                              std::size_t index) const
        {
            if (version_ >= current_format_version)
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

        static std::uint64_t element_size(SpqrBlockArray array)
        {
            switch (array)
            {
            case SpqrBlockArray::node_types:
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
                return sizeof(SpqrSkeletonEdgeRecord);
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
            case SpqrBlockArray::edge_to_tree_node:
                return sizeof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_nodes:
                return sizeof(SpReductionNodeRecord);
            case SpqrBlockArray::sp_reduction_children:
                return sizeof(std::uint64_t);
            case SpqrBlockArray::sp_reduction_core_edges:
                return sizeof(SpReductionCoreEdgeRecord);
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
                return sizeof(SpqrSkeletonEdgeRecord);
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

        static std::size_t element_alignment(SpqrBlockArray array)
        {
            switch (array)
            {
            case SpqrBlockArray::node_types:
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
            case SpqrBlockArray::edge_to_tree_node:
                return alignof(std::uint32_t);
            case SpqrBlockArray::sp_reduction_nodes:
                return alignof(SpReductionNodeRecord);
            case SpqrBlockArray::sp_reduction_children:
                return alignof(std::uint64_t);
            case SpqrBlockArray::sp_reduction_core_edges:
                return alignof(SpReductionCoreEdgeRecord);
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
                return alignof(SpqrSkeletonEdgeRecord);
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
            return version >= current_format_version ? spqr_block_array_count
                                                     : spqr_block_array_v1_count;
        }

        static std::uint64_t blob_header_bytes_for_version(std::uint32_t version) noexcept
        {
            return version >= current_format_version ? sizeof(SpqrTreeBlockBlobHeaderV2Disk)
                                                     : sizeof(SpqrTreeBlockBlobHeaderDisk);
        }

        static const SpqrViewArrayRefDisk &array_ref(const SpqrTreeBlockBlobHeaderDisk &blob,
                                                     std::uint32_t version, std::size_t index)
        {
            if (version >= current_format_version)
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
            const auto *const skeleton_edges =
                column_data<SpqrSkeletonEdgeRecord>(blob_bytes, skeleton_edges_ref);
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
                    const SpqrSkeletonEdgeRecord &edge =
                        skeleton_edges[static_cast<std::size_t>(edge_index)];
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
                    const SpqrSkeletonEdgeRecord &twin =
                        skeleton_edges[static_cast<std::size_t>(twin_begin + edge.twin_edge_index)];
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
            if (version < current_format_version)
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
            if (!present)
                return;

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

            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_nodes, stats.macro_count,
                              "has invalid SP-reduction node count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_edges,
                              stats.core_edges_count, "has invalid SP-reduction core-edge count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_nodes,
                              stats.core_nodes, "has invalid SP-reduction core-node count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_input_endpoints,
                              checked_multiply(blob.input_edge_count, 2,
                                               "has invalid SP-reduction endpoint count"),
                              "has invalid SP-reduction endpoint count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_input_edge_ids,
                              blob.input_edge_count,
                              "has invalid SP-reduction input-edge id count");
            require_ref_count(blob, version, SpqrBlockArray::sp_reduction_core_node_inv,
                              stats.input_nodes,
                              "has invalid SP-reduction core-node inverse count");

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
            const auto *const nodes = column_data<SpReductionNodeRecord>(blob_bytes, nodes_ref);
            const auto *const children = column_data<std::uint64_t>(blob_bytes, children_ref);
            const auto *const core_edges =
                column_data<SpReductionCoreEdgeRecord>(blob_bytes, core_edges_ref);
            const auto *const core_nodes = column_data<std::uint32_t>(blob_bytes, core_nodes_ref);
            const auto *const input_endpoints =
                column_data<std::uint32_t>(blob_bytes, input_endpoints_ref);
            const auto *const input_edge_ids =
                column_data<std::uint32_t>(blob_bytes, input_edge_ids_ref);
            const auto *const core_node_inv =
                column_data<std::uint32_t>(blob_bytes, core_node_inv_ref);

            for (std::uint64_t i = 0; i != nodes_ref.count; ++i)
            {
                const SpReductionNodeRecord &node = nodes[static_cast<std::size_t>(i)];
                if ((node.kind != 1u && node.kind != 2u) || node.reserved[0] != 0 ||
                    node.reserved[1] != 0 || node.reserved[2] != 0 ||
                    node.left >= stats.input_nodes || node.right >= stats.input_nodes ||
                    node.children_offset > children_ref.count ||
                    node.children_count > children_ref.count - node.children_offset)
                {
                    fail("has invalid SP-reduction node");
                }
            }
            for (std::uint64_t i = 0; i != children_ref.count; ++i)
            {
                if (!sp_reduction_child_ref_ok(children[static_cast<std::size_t>(i)],
                                               blob.input_edge_count, stats.macro_count))
                {
                    fail("has invalid SP-reduction child reference");
                }
            }
            for (std::uint64_t i = 0; i != core_edges_ref.count; ++i)
            {
                const SpReductionCoreEdgeRecord &edge = core_edges[static_cast<std::size_t>(i)];
                if (edge.source >= stats.input_nodes || edge.target >= stats.input_nodes ||
                    !sp_reduction_child_ref_ok(edge.child, blob.input_edge_count,
                                               stats.macro_count))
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
                if (core_node_inv[node] != i)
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

        static void validate_block_schema(const std::uint8_t *blob_bytes,
                                          const SpqrTreeBlockBlobHeaderDisk &blob,
                                          std::uint32_t version)
        {
            const auto ref = [&](SpqrBlockArray array) -> const SpqrViewArrayRefDisk &
            { return array_ref(blob, version, static_cast<std::size_t>(array)); };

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
                        version >= current_format_version &&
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

            validate_sp_reduction_columns(blob_bytes, blob, version);
        }

        static void validate_block_schema_shallow(const SpqrTreeBlockBlobHeaderDisk &blob,
                                                  std::uint32_t version)
        {
            const auto ref = [&](SpqrBlockArray array) -> const SpqrViewArrayRefDisk &
            { return array_ref(blob, version, static_cast<std::size_t>(array)); };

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
                        version >= current_format_version &&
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
                if (blob->reserved != 0 ||
                    (blob->tree_node_count == 0 && blob->root != invalid_id) ||
                    (blob->tree_node_count != 0 && blob->root >= blob->tree_node_count))
                {
                    fail("has an invalid block blob header");
                }
                for (std::size_t i = 0; i != mapped_array_count; ++i)
                {
                    const auto array = static_cast<SpqrBlockArray>(i);
                    const auto &ref = array_ref(*blob, header.version, i);
                    validate_ref(ref, block.blob_size, element_size(array),
                                 element_alignment(array), "has an invalid block array");
                }
                std::uint64_t previous_array_end = blob_header_bytes;
                for (std::size_t i = 0; i != mapped_array_count; ++i)
                {
                    const auto &ref = array_ref(*blob, header.version, i);
                    if (ref.count == 0)
                        continue;
                    const auto array = static_cast<SpqrBlockArray>(i);
                    const std::uint64_t column_bytes = checked_multiply(
                        ref.count, element_size(array), "has an invalid block array size");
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
        inline constexpr std::uint64_t required_header_flags =
            has_components_flag | has_nodes_flag | has_edges_flag | has_component_csr_flag |
            has_block_input_order_flag | has_cut_incidence_flag;
        inline constexpr std::uint64_t known_header_flags =
            required_header_flags | has_self_loop_incidences_flag |
            has_snarl_ready_node_metadata_flag | has_block_node_degree_codes_flag;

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

        struct LiveTopologyLogicalBinding
        {
            std::uint64_t shard_index = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t global_node_count = 0;
            std::uint64_t global_node_begin = 0;
            ShardCounts counts{};
            MappedColumn<std::uint64_t> local_to_global{};
        };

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
            bool physical_binding() const noexcept { return !live_logical_binding_; }
            const TopologyViewHeaderDisk &header() const;
            const SectionDescriptor &section() const;
            const ShardDescriptor &shard() const;
            const ShardCounts &counts() const noexcept { return shard_.counts; }

            bool identity_mapping() const noexcept { return identity_mapping_; }
            std::uint64_t global_node(std::uint64_t local_node) const;

            MappedColumn<TopologyComponentRecord> components() const;
            MappedColumn<TopologyNodeRecord> nodes() const;
            MappedColumn<TopologyEdgeRecord> edges() const;
            MappedColumn<std::uint64_t> csr_offsets() const;
            MappedColumn<TopologyArcRecord> csr_arcs() const;
            MappedColumn<TopologyBlockRecord> blocks() const;
            MappedColumn<std::uint32_t> block_nodes() const;
            MappedColumn<std::uint8_t> block_node_degree_codes() const;
            MappedColumn<std::uint32_t> block_input_edge_ids() const;
            MappedColumn<std::uint8_t> block_input_orientations() const;
            MappedColumn<TopologyEndpointRecord> block_input_endpoints() const;
            MappedColumn<TopologyCutRecord> cuts() const;
            MappedColumn<TopologyCutIncidenceRecord> cut_incidences() const;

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
        };

        // Writes already checked arrays as they are. The topology data must still point at them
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

    class BorrowedSpqrSkeleton;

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

        bool valid() const noexcept;
        // Only trees read from a mapped file have a block_view(). Trees built in memory leave it invalid
        const SpqrBlockView &block_view() const noexcept { return block_; }
        std::uint32_t block() const noexcept;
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
        BorrowedSpqrSkeleton skeleton(std::uint32_t tree_node) const;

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
            return static_cast<std::uint32_t>(edges_.size());
        }

        BorrowedSpqrSpan<std::uint32_t> mapping() const noexcept { return mapping_; }
        std::uint32_t original(std::uint32_t local_node) const;

        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> edges() const noexcept { return edges_; }
        const SpqrSkeletonEdgeRecord &edge(std::uint32_t local_edge) const;
        bool is_virtual(std::uint32_t local_edge) const;
        std::uint32_t real_edge(std::uint32_t local_edge) const;
        std::uint32_t virtual_id(std::uint32_t local_edge) const;

        // twin_edge_index is local to the twin's tree node
        VirtualTwin twin(std::uint32_t local_edge) const;
        VirtualTwin virtual_twin(std::uint32_t local_edge) const { return twin(local_edge); }

        BorrowedSpqrSpan<std::uint32_t> incidences(std::uint32_t local_node) const;

      private:
        friend class BorrowedSpqrTree;

        BorrowedSpqrSkeleton(std::uint32_t tree_node, std::uint32_t node_count,
                             BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> edges,
                             BorrowedSpqrSpan<std::uint32_t> mapping,
                             BorrowedSpqrSpan<std::uint32_t> csr_offsets,
                             BorrowedSpqrSpan<std::uint32_t> csr_incidences,
                             BorrowedSpqrSpan<std::uint32_t> skeleton_offsets,
                             BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> all_skeleton_edges,
                             std::uint32_t tree_node_count) noexcept
            : tree_node_(tree_node), node_count_(node_count), edges_(edges), mapping_(mapping),
              csr_offsets_(csr_offsets), csr_incidences_(csr_incidences),
              skeleton_offsets_(skeleton_offsets), all_skeleton_edges_(all_skeleton_edges),
              tree_node_count_(tree_node_count)
        {
        }

        std::uint32_t tree_node_ = invalid_id;
        std::uint32_t node_count_ = 0;
        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> edges_{};
        BorrowedSpqrSpan<std::uint32_t> mapping_{};
        BorrowedSpqrSpan<std::uint32_t> csr_offsets_{};
        BorrowedSpqrSpan<std::uint32_t> csr_incidences_{};
        BorrowedSpqrSpan<std::uint32_t> skeleton_offsets_{};
        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> all_skeleton_edges_{};
        std::uint32_t tree_node_count_ = 0;
    };

}

// Traversal order for one SPQR tree, built once
namespace haplobubble::spqr_topology
{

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
            return static_cast<std::uint32_t>(parents_.size());
        }
        std::uint32_t tree_arc_count() const noexcept
        {
            return static_cast<std::uint32_t>(children_.size());
        }

        std::uint32_t parent(std::uint32_t tree_node) const;
        NodeSpan children(std::uint32_t tree_node) const;
        NodeSpan preorder() const noexcept;
        NodeSpan postorder() const noexcept;

        // A traversal plan only runs on the tree it was built from, even if another tree looks the same
        bool bound_to(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree) const;

      private:
        friend SpqrTraversalPlan
        build_spqr_traversal_plan(const spqr_partition_index::spqr_view::BorrowedSpqrTree &);

        std::uint32_t block_ = spqr_partition_index::spqr_view::invalid_id;
        std::uint32_t root_ = spqr_partition_index::spqr_view::invalid_id;
        std::uintptr_t parent_binding_address_ = 0;
        std::uintptr_t child_offsets_binding_address_ = 0;
        std::vector<std::uint32_t> parents_;
        std::vector<std::uint32_t> child_offsets_;
        std::vector<std::uint32_t> children_;
        std::vector<std::uint32_t> preorder_;
        std::vector<std::uint32_t> postorder_;
    };

    // Copies only the tree order columns. The rest is read in place from the SPQR tree
    SpqrTraversalPlan
    build_spqr_traversal_plan(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree);

    // Fast check before each run. The full check is done once when building the plan
    void require_spqr_traversal_plan_binding(
        const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
        const SpqrTraversalPlan &plan);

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

        const SpqrTraversalPlan::NodeSpan postorder = plan.postorder();
        for (const std::uint32_t node : postorder)
        {
            policy.postorder(tree, plan, node, workspace, counted_sink);
            ++certificate.postorder_visits;
        }

        policy.begin_reroot(tree, plan, plan.root(), workspace, counted_sink);
        certificate.preorder_visits = 1;

        const SpqrTraversalPlan::NodeSpan preorder = plan.preorder();
        for (std::uint64_t index = 1; index < preorder.size(); ++index)
        {
            const std::uint32_t child = preorder.at(index);
            const std::uint32_t parent = plan.parent(child);
            policy.reroot(tree, plan, parent, child, workspace, counted_sink);
            ++certificate.preorder_visits;
            ++certificate.reroot_edges;
        }

        certificate.pair_factors = counted_sink.pair_factors();
        certificate.clique_factors = counted_sink.clique_factors();
        certificate.clique_endpoints = counted_sink.clique_endpoints();
        certificate.clique_exceptions = counted_sink.clique_exceptions();
        certificate.trees = 1;
        return certificate;
    }

}

// reads the saved SP compression data straight from the mapped .spqri file, without copies
// pointers stay valid only while MappedPartitionViews is alive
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
    };

    // returns false if the saved SP compression data is only partly there
    // out points into itself, so do not move it after the call
    bool bind_mapped_sp_reduction_snapshot(const SpqrBlockView &block,
                                           MappedSpReductionSnapshot &out,
                                           std::string *error = nullptr);

    // Quick check that the block has a saved SP reduction, before loading it fully
    bool has_mapped_sp_reduction_snapshot(const SpqrBlockView &block);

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

        static std::uint32_t read_u32(ByteSpan bytes, std::uint64_t offset, const char *context);
        static std::uint64_t read_u64(ByteSpan bytes, std::uint64_t offset, const char *context);

      private:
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
    inline constexpr std::uint64_t all_superbubbles_capabilities =
        canonical_interleaved_projection_capability | deduplicated_out_csr_capability |
        exact_global_degrees_capability | component_ranges_capability |
        block_decomposition_capability | exact_block_degrees_capability |
        raw_arc_provenance_capability | embedded_spqr_view_v2_capability |
        whole_block_structure_capability;
    inline constexpr std::uint64_t known_capabilities = all_superbubbles_capabilities;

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
                              bool graph_is_validated);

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
        MappedColumn<SplitBlockVertexRecord> vertices() const;
        MappedColumn<SplitBlockArcRecord> arcs() const;
        spqr_view::SpqrBlockView spqr_block() const;
        const spqr_view::SpqrTreeBlockData *owned_spqr_block() const noexcept;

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
        static SplitView bind_shallow(const void *section_bytes, std::uint64_t section_size);
        static SplitView bind_full_validate(const void *section_bytes, std::uint64_t section_size);
        static SplitView bind_for_all_superbubbles(const void *section_bytes,
                                                   std::uint64_t section_size,
                                                   GraphProfile expected_profile,
                                                   bool full_validate = false);

        bool valid() const noexcept { return owned_ != nullptr || header_ != nullptr; }
        const SplitViewHeaderDisk &header() const;

        MappedColumn<SplitVertexDegreeRecord> vertex_degrees() const;
        MappedColumn<std::uint64_t> out_offsets() const;
        MappedColumn<SplitArcRecord> arcs() const;
        MappedColumn<SplitComponentRecord> components() const;
        MappedColumn<SplitBlockRecord> blocks() const;
        MappedColumn<SplitBlockVertexRecord> block_vertices() const;
        MappedColumn<SplitBlockArcRecord> block_arcs() const;

        RawProjection projection(std::uint32_t split_vertex) const;
        MappedColumn<SplitArcRecord> outgoing(std::uint32_t split_vertex) const;
        std::uint32_t arc_source(std::uint32_t arc) const;

        SplitBlockView block(std::uint64_t index) const;
        const spqr_view::SpqrView &spqr_view() const;

        void require_all_superbubbles(GraphProfile expected_profile) const;

      private:
        friend class SplitBlockView;

        static SplitView bind_impl(const void *section_bytes, std::uint64_t section_size,
                                   bool full_validate);

        template <class T> MappedColumn<T> column(SplitViewArray array) const
        {
            if (owned_ != nullptr)
            {
#define BF_OWNED_SPLIT_COLUMN(field)                                                               \
    return                                                                                         \
    {                                                                                              \
        reinterpret_cast<const T *>(owned_->graph.field.data()),                                   \
            static_cast<std::uint64_t>(owned_->graph.field.size())                                 \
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
        SplitViewHeaderDisk header_storage_{};
        spqr_view::SpqrView spqr_{};
    };

    // Finds the directed SPQR section of one index part. Only needed to find all superbubbles
    const MappedOuterV4Index::MappedSection *find_dir_spqr_section(const MappedOuterV4Index &index,
                                                                   std::uint64_t shard_index);

    SplitView bind_dir_spqr_for_shard(const MappedOuterV4Index &index, std::uint64_t shard_index,
                                      GraphProfile expected_profile, bool full_validate = false);

    SplitView bind_dir_spqr_for_shard(const MappedOuterV4Index &index, std::uint64_t shard_index,
                                      const topology_view::MappedTopologyView &topology,
                                      GraphProfile expected_profile, bool full_validate = false);

}
