// File format of a partitioned .spqri index. A big graph is cut into parts, so its SPQR trees can be built and read
// part by part without holding them all in memory. It also keeps the links between blocks and cut nodes, and says
// which parts need 64 bit ids.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iosfwd>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// A small file format that holds the parts of a partitioned .spqri
namespace spqr_partition_index
{

    namespace detail
    {
        inline std::uint64_t remaining_stream_size(std::istream &in)
        {
            const auto begin = in.tellg();
            if (begin == std::streampos(-1))
                throw std::runtime_error("cannot size stream");
            in.seekg(0, std::ios::end);
            const auto end = in.tellg();
            in.seekg(begin);
            if (!in || end == std::streampos(-1) || end < begin)
            {
                throw std::runtime_error("cannot size stream");
            }
            return static_cast<std::uint64_t>(end - begin);
        }

        // Finds repeated mappings in one part of the index and can be reused for the next part.
        // insert() checks inside the caller's loop
        class MappingUniquenessWorkspace
        {
          public:
            MappingUniquenessWorkspace() = default;

            void reset(std::uint64_t count, std::uint64_t global_node_count = 0);
            bool insert(std::uint64_t value);

          private:
            static std::uint64_t mix(std::uint64_t value) noexcept;
            static std::size_t table_capacity(std::size_t count);

            std::vector<std::uint64_t> slots_;
            std::uint64_t bitmap_node_count_ = 0;
            std::size_t active_size_ = 0;
            bool dense_ = false;
            bool has_empty_slot_value_ = false;
        };

        // Local ids must not repeat in one part of the index. Different parts may share global nodes
        void require_injective_mapping(const std::uint64_t *values, std::uint64_t count,
                                       const char *duplicate_error,
                                       std::uint64_t global_node_count = 0);
    }

    inline constexpr std::uint32_t format_version = 4;

    bool is_partitioned(const std::string &path);

    struct GlobalCounts
    {
        std::uint64_t nodes = 0;
        std::uint64_t edges = 0;
        std::uint64_t components = 0;
        std::uint64_t blocks = 0;
    };

    struct ShardCounts
    {
        std::uint64_t nodes = 0;
        std::uint64_t edges = 0;
        std::uint64_t components = 0;
        std::uint64_t blocks = 0;
    };

    struct ShardDescriptor
    {
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
        ShardCounts counts;
    };

    using SectionType = std::array<char, 8>;

    struct SectionDescriptor
    {
        SectionType type{};
        std::uint64_t offset = 0;
        std::uint64_t size = 0;
    };

    struct Shard
    {
        ShardCounts counts;
        std::vector<std::uint64_t> local_to_global;
        std::vector<std::uint8_t> payload;
        bool identity_mapping = false;
    };

    struct Section
    {
        SectionType type{};
        std::vector<std::uint8_t> payload;
    };

    class Reader;

    class Writer
    {
      public:
        Writer(const std::string &path, GlobalCounts global_counts);
        ~Writer();

        Writer(const Writer &) = delete;
        Writer &operator=(const Writer &) = delete;

        void add_shard(const ShardCounts &counts, const std::vector<std::uint64_t> &local_to_global,
                       const std::vector<std::uint8_t> &payload);

        void add_shard(const ShardCounts &counts, const std::vector<std::uint64_t> &local_to_global,
                       std::istream &payload, std::uint64_t payload_size);
        void add_shard(const ShardCounts &counts, const std::vector<std::uint64_t> &local_to_global,
                       const std::function<void(std::ostream &)> &write_payload);
        void add_shard(const ShardCounts &counts, const std::uint64_t *local_to_global,
                       std::uint64_t mapping_count,
                       const std::function<void(std::ostream &)> &write_payload);
        // Converts the local 32 bit ids to 64 bit while writing, a bounded batch at a time
        void add_compact_mapping_shard(const ShardCounts &counts,
                                       const std::vector<std::uint32_t> &local_to_global,
                                       const std::function<void(std::ostream &)> &write_payload);
        void add_identity_shard(const ShardCounts &counts,
                                const std::function<void(std::ostream &)> &write_payload);

        // Copy one part of the index without building its mapping, checking bounds and repeats
        void copy_empty_shard(const Reader &source, std::uint64_t shard_index);

        void add_section(const SectionType &type, const std::vector<std::uint8_t> &payload);
        void add_section(const SectionType &type, std::istream &payload,
                         std::uint64_t payload_size);
        void add_section(const SectionType &type,
                         const std::function<void(std::ostream &)> &write_payload);

        // Open a section to fill later through the returned stream
        // Nothing else can be added until end_section()
        std::ostream &begin_section(const SectionType &type);
        void end_section();

        // Overwrite bytes already written, and the write position is kept
        void patch(std::uint64_t offset, const void *data, std::uint64_t size);

        void set_global_counts(GlobalCounts counts);
        void finish();

        bool finished() const noexcept;
        const std::vector<ShardDescriptor> &shards() const noexcept;

      private:
        bool section_open() const noexcept;
        template <class Node>
        void add_mapped_shard(const ShardCounts &, const Node *, std::uint64_t,
                              const std::function<void(std::ostream &)> &);
        void write_shard_prefix(const ShardCounts &counts,
                                const std::vector<std::uint64_t> &local_to_global,
                                std::uint64_t payload_size);

        std::string path_;
        std::string temporary_path_;
        GlobalCounts global_counts_;
        std::vector<ShardDescriptor> shards_;
        std::vector<SectionDescriptor> sections_;
        bool finished_ = false;

        std::ofstream output_;
    };

    class Reader
    {
      public:
        explicit Reader(const std::string &path);

        const GlobalCounts &global_counts() const noexcept;
        const std::vector<ShardDescriptor> &shards() const noexcept;
        const std::vector<SectionDescriptor> &sections() const noexcept;

        Shard read_shard(std::uint64_t shard_index) const;
        Section read_section(std::uint64_t section_index) const;
        void copy_payload(std::uint64_t shard_index, std::ostream &out) const;
        void copy_section(std::uint64_t section_index, std::ostream &out) const;
        void validate() const;

      private:
        friend class Writer;
        const ShardDescriptor &shard_descriptor(std::uint64_t shard_index) const;
        const SectionDescriptor &section_descriptor(std::uint64_t section_index) const;

        std::string path_;
        std::uint32_t version_ = format_version;
        GlobalCounts global_counts_;
        std::vector<ShardDescriptor> shards_;
        std::vector<SectionDescriptor> sections_;
    };

    // Links between blocks and cut vertices, shared by all parts of the graph

    inline constexpr std::array<char, 8> block_cut_section_type = {'B', 'L', 'O', 'C',
                                                                   'K', 'C', 'U', 'T'};
    inline constexpr std::array<char, 8> block_cut_degrees_section_type = {'C', 'U', 'T', 'D',
                                                                           'E', 'G', 'R', 'E'};
    inline constexpr std::uint32_t block_cut_wide_spqr_flag = 1;

    struct BlockCutComponent
    {
        std::uint64_t first_block = 0;
        std::uint64_t block_count = 0;
    };

    struct BlockCutBlock
    {
        std::uint64_t shard = 0;
        std::uint32_t flags = 0;
    };

    struct BlockCutVertex
    {
        std::uint64_t global_node = 0;
        std::uint64_t first_incidence = 0;
        std::uint64_t incidence_count = 0;
    };

    struct BlockCutIncidence
    {
        std::uint64_t block = 0;
        std::uint64_t local_node = 0;
    };

    struct BlockCutManifest
    {
        std::vector<BlockCutComponent> components;
        std::vector<BlockCutBlock> blocks;
        std::vector<BlockCutVertex> cuts;
        std::vector<BlockCutIncidence> incidences;

        void validate(std::uint64_t global_nodes,
                      const std::vector<std::uint64_t> &shard_nodes) const;
        void write(std::ostream &out) const;
        static BlockCutManifest read(std::istream &in);
        static BlockCutManifest read(std::istream &in, std::uint64_t size);
    };

    void write_block_cut_manifest_prefix(std::ostream &out,
                                         const std::vector<BlockCutComponent> &components,
                                         const std::vector<BlockCutBlock> &blocks,
                                         std::uint64_t cut_count, std::uint64_t incidence_count);

}

// The component section (WIDECOMP) has a 48 byte header with 64 bit counts and root.
// Format 1 stores all ids in 64 bit. Format 2 may mark local ids and global node ids as 32 bit.
// Edge counts stay 64 bit
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace spqr_partition_index::wide_component_format
{

    inline constexpr std::array<char, 8> magic = {'B', 'F', 'W', 'C', 'O', 'M', 'P', '\0'};
    inline constexpr std::uint32_t legacy_version = 1u;
    inline constexpr std::uint32_t compact_version = 2u;
    inline constexpr std::uint32_t identity_flag = 1u;
    inline constexpr std::uint32_t local_u32_flag = 2u;
    inline constexpr std::uint32_t mapping_u32_flag = 4u;
    inline constexpr std::uint64_t header_bytes = 48u;
    inline constexpr std::uint64_t u32_node_limit = std::uint64_t{1} << 32u;

    inline std::uint64_t checked_add(std::uint64_t left, std::uint64_t right)
    {
        if (right > UINT64_MAX - left)
        {
            throw std::runtime_error("wide graph component is too large");
        }
        return left + right;
    }

    inline std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right)
    {
        if (left != 0u && right > UINT64_MAX / left)
        {
            throw std::runtime_error("wide graph component is too large");
        }
        return left * right;
    }

    struct Layout
    {
        std::uint32_t source_version = 0u;
        std::uint32_t flags = 0u;
        std::uint64_t root = 0u, nodes = 0u, edges = 0u, cuts = 0u;
        std::uint64_t cut_offset = 0u, edge_offset = 0u, size = 0u;
        unsigned local_bytes = 8u, mapping_bytes = 8u, edge_bytes = 17u;
        bool identity = false;
    };

    inline Layout layout(std::uint32_t version, std::uint32_t flags, std::uint64_t root,
                         std::uint64_t nodes, std::uint64_t edges, std::uint64_t cuts,
                         std::uint64_t size, std::uint64_t global_nodes)
    {
        if (version != legacy_version && version != compact_version)
        {
            throw std::runtime_error("unsupported wide graph component");
        }
        const std::uint32_t allowed = version == legacy_version
                                          ? identity_flag
                                          : identity_flag | local_u32_flag | mapping_u32_flag;
        if ((flags & ~allowed) != 0u ||
            ((flags & identity_flag) != 0u && (flags & mapping_u32_flag) != 0u))
        {
            throw std::runtime_error("invalid wide graph component flags");
        }
        Layout result;
        result.source_version = version;
        result.flags = flags;
        result.identity = (flags & identity_flag) != 0u;
        result.root = root;
        result.nodes = nodes;
        result.edges = edges;
        result.cuts = cuts;
        result.local_bytes = (flags & local_u32_flag) != 0u ? 4u : 8u;
        result.mapping_bytes = (flags & mapping_u32_flag) != 0u ? 4u : 8u;
        result.edge_bytes = 2u * result.local_bytes + 1u;
        if (nodes == 0u || edges == 0u || nodes > global_nodes || cuts > nodes ||
            root >= global_nodes || (result.identity && root >= nodes) ||
            ((result.local_bytes == 4u || result.mapping_bytes == 4u) && nodes > u32_node_limit))
        {
            throw std::runtime_error("invalid wide graph component counts");
        }
        result.cut_offset = checked_add(
            header_bytes, result.identity ? 0u : checked_multiply(nodes, result.mapping_bytes));
        result.edge_offset =
            checked_add(result.cut_offset, checked_multiply(cuts, result.local_bytes));
        result.size = checked_add(result.edge_offset, checked_multiply(edges, result.edge_bytes));
        if (result.size != size)
        {
            throw std::runtime_error("invalid wide graph component size");
        }
        return result;
    }

    template <class Bytes>
    std::uint64_t read_le(const Bytes &bytes, std::uint64_t offset, unsigned count)
    {
        if (count > 8u || offset > bytes.size || count > bytes.size - offset)
        {
            throw std::runtime_error("truncated wide graph component");
        }
        std::uint64_t value = 0u;
        for (unsigned i = 0u; i < count; ++i)
        {
            value |= std::uint64_t(bytes.at(offset + i)) << (8u * i);
        }
        return value;
    }

    // Reads only the header, with no big allocation. The caller checks mappings, cuts and edges
    template <class Bytes> Layout read_layout(const Bytes &bytes, std::uint64_t global_nodes)
    {
        if (bytes.size < header_bytes)
        {
            throw std::runtime_error("truncated wide graph component");
        }
        for (unsigned i = 0u; i < magic.size(); ++i)
        {
            if (bytes.at(i) != static_cast<unsigned char>(magic[i]))
            {
                throw std::runtime_error("unsupported wide graph component");
            }
        }
        return layout(static_cast<std::uint32_t>(read_le(bytes, 8u, 4u)),
                      static_cast<std::uint32_t>(read_le(bytes, 12u, 4u)), read_le(bytes, 16u, 8u),
                      read_le(bytes, 24u, 8u), read_le(bytes, 32u, 8u), read_le(bytes, 40u, 8u),
                      bytes.size, global_nodes);
    }

}

// Reads a big graph component in place from the index file, without copying it.
namespace spqr_partition_index
{

    // Reads both component file formats without copying. The bytes must stay alive
    template <class Bytes> class WideGraphComponentView : public wide_component_format::Layout
    {
      public:
        Bytes bytes;
        std::uint64_t global_nodes = 0u;

        WideGraphComponentView(Bytes input, std::uint64_t global)
            : wide_component_format::Layout(wide_component_format::read_layout(input, global)),
              bytes(input), global_nodes(global)
        {
        }

        std::uint64_t global(std::uint64_t vertex) const
        {
            if (vertex >= nodes)
                throw std::out_of_range("wide component query vertex");
            const auto value =
                identity ? vertex
                         : wide_component_format::read_le(
                               bytes, wide_component_format::header_bytes + mapping_bytes * vertex,
                               mapping_bytes);
            if (value >= global_nodes)
                throw std::out_of_range("wide component query global vertex");
            return value;
        }

        std::uint64_t cut(std::uint64_t ordinal) const
        {
            if (ordinal >= cuts)
                throw std::out_of_range("wide component query cut");
            return wide_component_format::read_le(bytes, cut_offset + local_bytes * ordinal,
                                                  local_bytes);
        }

        std::array<std::uint64_t, 3> edge(std::uint64_t ordinal) const
        {
            if (ordinal >= edges)
                throw std::out_of_range("wide component query edge");
            const auto offset = edge_offset + edge_bytes * ordinal;
            return {wide_component_format::read_le(bytes, offset, local_bytes),
                    wide_component_format::read_le(bytes, offset + local_bytes, local_bytes),
                    bytes.at(offset + 2u * local_bytes)};
        }
    };

}

// Checks id widths for queries only. It doesn't include the Source header,
// so no graph is built just to check limits
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace spqr_partition_index::wide_width
{

    enum class Width
    {
        narrow,
        edge64
    };
    // Metadata alone can't choose 32 bit ids, because a flat array may still overflow 32 bits
    enum class Probe
    {
        needs_exact_preparation,
        edge64_required
    };
    inline constexpr std::uint64_t u32_max = UINT32_MAX;
    inline constexpr std::uint64_t narrow_component_edges_max = u32_max - 1u;
    inline constexpr std::uint64_t u64_component_edges_max = UINT64_MAX - 1u;
    inline constexpr std::uint64_t no_edge = UINT64_MAX;
    // matches node_snarl_ready_bad_class_shift == 29 in spqr64_index_reader.hpp
    inline constexpr std::uint64_t last_query_block_max = (std::uint64_t{1} << 29u) - 1u;

    constexpr bool narrow_component_edges(std::uint64_t value) noexcept
    {
        return value <= narrow_component_edges_max;
    }
    constexpr bool narrow_column_count(std::uint64_t value) noexcept
    {
        return value <= u32_max;
    }
    constexpr bool narrow_id(std::uint64_t value) noexcept
    {
        return value < u32_max;
    }
    constexpr bool narrow_optional_edge_id(std::uint64_t value) noexcept
    {
        return value == no_edge || narrow_id(value);
    }
    // Vertex ids must fit in 32 bits. Edge ids may not, because leaf ids share a 64 bit value with a tag
    inline Width compression_source_width(std::uint64_t global_nodes, std::uint64_t component_nodes,
                                          std::uint64_t component_edges)
    {
        if (!narrow_id(global_nodes) || !narrow_id(component_nodes) ||
            component_nodes > global_nodes)
            throw std::overflow_error("wide compression unsupported source vertex domain");
        if (component_edges >= (std::uint64_t{1} << 63u))
            throw std::overflow_error("wide compression source edge IDs overlap the macro tag");
        return narrow_component_edges(component_edges) ? Width::narrow : Width::edge64;
    }
    inline std::uint64_t checked_add(std::uint64_t a, std::uint64_t b)
    {
        if (b > UINT64_MAX - a)
            throw std::overflow_error("wide width u64 addition");
        return a + b;
    }
    inline std::uint64_t checked_twice(std::uint64_t a)
    {
        if (a > UINT64_MAX / 2u)
            throw std::overflow_error("wide width u64 incidence count");
        return 2u * a;
    }
    inline void require_retained_id(std::uint64_t value)
    {
        if (!narrow_id(value))
            throw std::overflow_error("wide width unsupported retained node/tree/local-edge id");
    }
    inline void require_retained_optional_id(std::uint64_t value)
    {
        if (value != no_edge)
            require_retained_id(value);
    }
    inline void require_retained_count(std::uint64_t value)
    {
        if (!narrow_column_count(value))
            throw std::overflow_error("wide width unsupported retained local count");
    }
    inline void require_component_edge64_count(std::uint64_t value)
    {
        if (value > u64_component_edges_max)
            throw std::overflow_error("wide width unsupported component edge count");
    }

    // Counted after mapping back to the source graph, not read from the stored summary
    // Missing ids are no_edge
    struct ProjectedSummary
    {
        std::uint64_t graph_nodes = 0, tree_nodes = 0;
        std::uint64_t input_edges = 0, skeleton_edges = 0, mappings = 0, children = 0;
        std::uint64_t max_child_end = 0, max_skeleton_end = 0, max_mapping_end = 0;
        std::uint64_t max_real_edge = no_edge, max_virtual_id = no_edge;
        std::uint64_t r_offset_count = 0, r_incidence_count = 0;
        std::uint64_t max_local_skeleton_edges = 0, max_local_skeleton_nodes = 0;
        // The 64 bit source does not widen these ids
        std::uint64_t max_endpoint = 0, max_mapping = 0;
        std::uint64_t max_twin_tree = 0, max_twin_edge = 0;
    };

    inline Width projected_width(const ProjectedSummary &s)
    {
        require_retained_id(s.graph_nodes);
        require_retained_id(s.tree_nodes);
        require_retained_count(s.max_local_skeleton_edges);
        require_retained_count(s.max_local_skeleton_nodes);
        require_retained_id(s.max_endpoint);
        require_retained_id(s.max_mapping);
        require_retained_id(s.max_twin_tree);
        require_retained_id(s.max_twin_edge);
        require_component_edge64_count(s.input_edges);
        const bool fits =
            narrow_column_count(s.input_edges) && narrow_column_count(s.skeleton_edges) &&
            narrow_column_count(s.mappings) && narrow_column_count(s.children) &&
            narrow_column_count(s.max_child_end) && narrow_column_count(s.max_skeleton_end) &&
            narrow_column_count(s.max_mapping_end) && narrow_optional_edge_id(s.max_real_edge) &&
            narrow_optional_edge_id(s.max_virtual_id) && narrow_column_count(s.r_offset_count) &&
            narrow_column_count(s.r_incidence_count);
        return fits ? Width::narrow : Width::edge64;
    }

    inline void include_optional_max(std::uint64_t &out, std::uint64_t value)
    {
        if (value != no_edge && (out == no_edge || value > out))
            out = value;
    }
    inline void include_max(std::uint64_t &out, std::uint64_t value)
    {
        if (value > out)
            out = value;
    }

    // Call it on the same WideSpqrPayload object that the build will use.
    // Nothing is decoded or copied, but validate() needs scratch the size of the tree
    template <class Payload> ProjectedSummary measure_projected_payload(const Payload &p)
    {
        p.validate();
        if (p.node_count != p.source_node_count || p.sources.size() != p.source_edge_count)
            throw std::invalid_argument("wide width requires source-projected payload");
        ProjectedSummary s;
        s.graph_nodes = p.node_count;
        s.tree_nodes = p.tree_node_types.size();
        s.input_edges = p.sources.size();
        s.skeleton_edges = p.skeleton_edges.size();
        s.mappings = p.node_mapping.size();
        s.children = p.tree_children.size();
        for (auto v : p.tree_child_offsets)
            include_max(s.max_child_end, v);
        for (auto v : p.skeleton_offsets)
            include_max(s.max_skeleton_end, v);
        for (auto v : p.node_mapping_offsets)
            include_max(s.max_mapping_end, v);
        require_retained_id(p.root);
        for (auto v : p.tree_node_parents)
            require_retained_optional_id(v);
        for (auto v : p.tree_children)
            require_retained_id(v);
        for (auto v : p.node_mapping)
            include_max(s.max_mapping, v);
        for (std::size_t n = 0; n < p.tree_node_types.size(); ++n)
        {
            const auto edges = p.skeleton_offsets.at(n + 1u) - p.skeleton_offsets.at(n);
            include_max(s.max_local_skeleton_edges, edges);
            include_max(s.max_local_skeleton_nodes, p.skeleton_node_counts.at(n));
            if (p.tree_node_types[n] == 2u)
            {
                s.r_offset_count =
                    checked_add(s.r_offset_count, checked_add(p.skeleton_node_counts[n], 1u));
                s.r_incidence_count = checked_add(s.r_incidence_count, checked_twice(edges));
            }
        }
        for (const auto &e : p.skeleton_edges)
        {
            include_max(s.max_endpoint, e.src);
            include_max(s.max_endpoint, e.dst);
            include_optional_max(s.max_real_edge, e.real_edge);
            include_optional_max(s.max_virtual_id, e.virtual_id);
            require_retained_optional_id(e.twin_tree_node);
            require_retained_optional_id(e.twin_edge);
            if (e.twin_tree_node != no_edge)
                include_max(s.max_twin_tree, e.twin_tree_node);
            if (e.twin_edge != no_edge)
                include_max(s.max_twin_edge, e.twin_edge);
        }
        // S membership rows can't exceed the mapping count checked above, so they fit,
        // and topology CSR counts are u64 and are not checked here
        (void)projected_width(s); // throws early if the ids are too big
        return s;
    }

    // Use one per whole component, not per index part, and add all its blocks and bridges.
    // finish() is only correct after the caller's own structure checks passed
    class ComponentWidths
    {
        std::uint64_t edges_ = 0, blocks_ = 0;
        Width width_ = Width::narrow;

      public:
        explicit ComponentWidths(std::uint64_t nodes) { require_retained_id(nodes); }
        void append_block(std::uint64_t original_edges)
        {
            if (blocks_ > last_query_block_max)
                throw std::overflow_error("wide width unsupported query block metadata domain");
            const auto next_edges = checked_add(edges_, original_edges);
            require_component_edge64_count(next_edges);
            edges_ = next_edges;
            ++blocks_;
            if (!narrow_component_edges(edges_))
                width_ = Width::edge64;
        }
        void append_missing_bridges(std::uint64_t exact_bridge_count)
        {
            if (exact_bridge_count > last_query_block_max + 1u - blocks_)
                throw std::overflow_error(
                    "wide width unsupported bridge/query block metadata domain");
            const auto next_edges = checked_add(edges_, exact_bridge_count);
            require_component_edge64_count(next_edges);
            edges_ = next_edges;
            blocks_ += exact_bridge_count;
            if (!narrow_component_edges(edges_))
                width_ = Width::edge64;
        }
        void include_projected_tree(const ProjectedSummary &s)
        {
            if (projected_width(s) == Width::edge64)
                width_ = Width::edge64;
        }
        Width finish() const noexcept { return width_; }
        std::uint64_t edges() const noexcept { return edges_; }
        std::uint64_t blocks() const noexcept { return blocks_; }
        void require_complete_edge_coverage(std::uint64_t complete_edges) const
        {
            if (edges_ != complete_edges)
                throw std::invalid_argument("wide width component edge coverage mismatch");
        }
    };

    using CompleteHeader = wide_component_format::Layout;
    // Checks only the fixed header and length. Source64 checks the rest later
    template <class Bytes>
    CompleteHeader validate_complete_header(const Bytes &bytes, std::uint64_t global_nodes)
    {
        require_retained_id(global_nodes);
        auto h = wide_component_format::read_layout(bytes, global_nodes);
        require_retained_id(h.nodes);
        require_component_edge64_count(h.edges);
        return h;
    }
    inline Probe complete_header_probe(const CompleteHeader &h) noexcept
    {
        return narrow_component_edges(h.edges) ? Probe::needs_exact_preparation
                                               : Probe::edge64_required;
    }
    // Call only for 64 bit components. Reads every header, so a bad later one is not missed
    template <class Index> Probe probe_complete_component_headers(const Index &index)
    {
        constexpr std::array<char, 8> type = {'W', 'I', 'D', 'E', 'C', 'O', 'M', 'P'};
        Probe result = Probe::needs_exact_preparation;
        for (const auto &section : index.sections())
            if (section.descriptor.type == type)
            {
                const auto h = validate_complete_header(index.section_payload(section),
                                                        index.global_counts().nodes);
                if (complete_header_probe(h) == Probe::edge64_required)
                    result = Probe::edge64_required;
            }
        return result;
    }
}

// Reads and checks only the header of the stored SPQR data of a big block, without loading the rest.
namespace spqr_partition_index
{

    // checks only the directory and header. No graph rebuild or allocation
    struct WideSpqrEnvelope
    {
        std::uint64_t source_nodes, source_edges, nodes, root, tree_nodes;
    };

    inline WideSpqrEnvelope bind_wide_spqr_envelope(const std::uint8_t *bytes, std::uint64_t size)
    {
        const auto fail = []() { throw std::invalid_argument("invalid wide SPQR envelope"); };
        std::uint64_t position = 0;
        const auto skip = [&](std::uint64_t count, std::uint64_t width)
        {
            if (position > size || (width && count > (size - position) / width))
                fail();
            position += count * width;
        };
        const auto number = [&](unsigned width)
        {
            if (position > size || width > size - position)
                fail();
            std::uint64_t result = 0;
            for (unsigned i = 0; i < width; ++i)
                result |= std::uint64_t(bytes[position++]) << (8 * i);
            return result;
        };
        const auto vector = [&](std::uint64_t width)
        {
            const auto count = number(8);
            skip(count, width);
            return count;
        };
        const auto packed = [&](std::uint64_t count)
        {
            if (!number(4))
                fail();
            // A chunk is just an array of low u32 parts and an array of high u8 parts, with no header
            skip(count, 5);
        };
        if (!bytes || size < 48 || std::memcmp(bytes, "BFWSPQR\0", 8))
            fail();
        position = 8;
        if (number(4) != 3 || number(4) != 1)
            fail();
        WideSpqrEnvelope out{number(8), number(8), number(8), number(8), 0};
        if (out.source_nodes > out.nodes)
            fail();
        const auto edges = number(8), graph_encoding = number(1);
        if (out.source_edges > edges || out.nodes - out.source_nodes != edges - out.source_edges)
            fail();
        if (graph_encoding == 0)
            skip(edges, 16);
        else if (graph_encoding == 1)
        {
            if (edges > std::numeric_limits<std::uint64_t>::max() / 2)
                fail();
            packed(edges * 2);
        }
        else
            fail();
        if (vector(1) != edges)
            fail();
        out.tree_nodes = vector(1);
        if (!out.tree_nodes || out.tree_nodes == std::numeric_limits<std::uint64_t>::max() ||
            out.root >= out.tree_nodes)
            fail();
        if (vector(8) != out.tree_nodes || vector(8) != out.tree_nodes + 1)
            fail();
        const auto children = vector(8);
        if (children != (out.tree_nodes ? out.tree_nodes - 1 : 0))
            fail();
        if (vector(8) != out.tree_nodes + 1 || vector(8) != out.tree_nodes)
            fail();
        const auto skeleton_edges = number(8), skeleton_encoding = number(1);
        if (skeleton_encoding == 0)
            skip(skeleton_edges, 48);
        else if (skeleton_encoding == 1)
        {
            const auto first = number(8), pairs = number(8);
            constexpr auto maximum = (std::uint64_t{1} << 40) - 1;
            if (first > maximum || pairs > maximum - first)
                fail();
            for (unsigned i = 0; i < 4; ++i)
                packed(pairs);
            skip(skeleton_edges, 16);
        }
        else
            fail();
        if (vector(8) != out.tree_nodes + 1)
            fail();
        const auto mappings = number(8), mapping_encoding = number(1);
        if (mapping_encoding == 0)
            skip(mappings, 8);
        else if (mapping_encoding == 1)
            packed(mappings);
        else
            fail();
        if (position != size)
            fail();
        return out;
    }
}

// Tells if a node name was made by BubbleFinder as a placeholder name.
namespace spqr_generated_name
{

    inline bool is_trash_name(std::string_view name, std::uint64_t ordinal)
    {
        if (name.rfind("__BF__", 0) != 0)
            return false;
        const std::string suffix = "N" + std::to_string(ordinal);
        if (name.size() >= suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
        {
            return true;
        }

        std::size_t n_position = 6;
        while (n_position < name.size() && name[n_position] == '_')
            ++n_position;
        if (n_position == name.size() || name[n_position] != 'N' || n_position + 1 == name.size())
            return false;
        for (++n_position; n_position < name.size(); ++n_position)
        {
            if (name[n_position] < '0' || name[n_position] > '9')
                return false;
        }
        return true;
    }

}

// Puts numeric names in sorted text order.
namespace haplobubble::detail
{
    // numbers in [base, base+count) in decimal text order. Skips prefixes outside the range
    inline void append_numeric_name_order(std::uint64_t base, std::uint64_t count,
                                          std::vector<std::uint64_t> &order)
    {
        if (!count)
            return;
        const auto max = std::numeric_limits<std::uint64_t>::max();
        if (base > max - (count - 1u))
            throw std::overflow_error("numeric name range");
        const auto last = base + count - 1u;
        const auto intersects = [&](std::uint64_t prefix)
        {
            auto lo = prefix, hi = prefix;
            while (lo <= last)
            {
                if (hi >= base)
                    return true;
                if (lo > last / 10u)
                    break;
                lo *= 10u;
                hi = hi > (max - 9u) / 10u ? max : hi * 10u + 9u;
            }
            return false;
        };
        const auto visit = [&](const auto &self, std::uint64_t prefix) -> void
        {
            if (!intersects(prefix))
                return;
            if (prefix >= base)
                order.push_back(prefix - base);
            if (prefix > last / 10u)
                return;
            const auto child = prefix * 10u;
            const auto digits = std::min<std::uint64_t>(9u, last - child);
            for (std::uint64_t d = 0u; d <= digits; ++d)
                self(self, child + d);
        };
        if (!base)
            order.push_back(0u);
        for (std::uint64_t digit = 1u; digit <= 9u; ++digit)
            visit(visit, digit);
    }

    // Sorts names fast, using a cached first 8 bytes of each name.
    inline std::uint64_t canonical_name_prefix(std::string_view name) noexcept
    {
        std::uint64_t key = 0;
        for (unsigned i = 0; i < 8; ++i)
            key = (key << 8u) | (i < name.size() ? static_cast<unsigned char>(name[i]) : 0u);
        return key;
    }

    // Compare the cached prefix first, and equal prefixes use the full comparator
    template <class Prefix, class Less>
    void sort_cached_name_order(std::vector<std::uint64_t> &order, unsigned workers, Prefix prefix,
                                Less less)
    {
        const auto n = order.size();
        if (n < 4096u)
        {
            std::sort(order.begin(), order.end(), less);
            return;
        }
        std::vector<std::uint64_t> keys(n), scratch(n);
        for (std::size_t i = 0; i < n; ++i)
            keys[i] = prefix(i);
        for (unsigned shift = 0; shift < 64; shift += 8)
        {
            std::array<std::size_t, 256> offsets{};
            for (auto raw : order)
                ++offsets[(keys[raw] >> shift) & 255u];
            if (std::find(offsets.begin(), offsets.end(), n) != offsets.end())
                continue;
            std::size_t total = 0;
            for (auto &count : offsets)
            {
                const auto old = count;
                count = total;
                total += old;
            }
            for (auto raw : order)
                scratch[offsets[(keys[raw] >> shift) & 255u]++] = raw;
            order.swap(scratch);
        }
        std::vector<std::uint64_t>().swap(scratch);
        workers = std::max(1u, workers);
        const auto lanes = static_cast<unsigned>(
            std::min<std::size_t>(workers, std::max<std::size_t>(1, n / 65536u)));
        std::vector<std::size_t> boundaries(lanes + 1u);
        boundaries.back() = n;
        // Find all boundaries before sorting, so workers never race on the order
        for (unsigned lane = 1; lane < lanes; ++lane)
        {
            const auto target = n * lane / lanes;
            const auto key = keys[order[target]];
            boundaries[lane] = std::upper_bound(order.begin() + target, order.end(), key,
                                                [&](std::uint64_t value, std::uint64_t raw)
                                                { return value < keys[raw]; }) -
                               order.begin();
        }
        std::vector<std::exception_ptr> failures(lanes);
        const auto run = [&](unsigned lane)
        {
            try
            {
                for (auto begin = boundaries[lane]; begin < boundaries[lane + 1];)
                {
                    auto end = begin + 1;
                    while (end < boundaries[lane + 1] && keys[order[end]] == keys[order[begin]])
                        ++end;
                    if (end - begin > 1)
                        std::sort(order.begin() + begin, order.begin() + end, less);
                    begin = end;
                }
            }
            catch (...)
            {
                failures[lane] = std::current_exception();
            }
        };
        std::vector<std::thread> threads;
        try
        {
            for (unsigned lane = 1; lane < lanes; ++lane)
                threads.emplace_back(run, lane);
            run(0);
        }
        catch (...)
        {
            for (auto &thread : threads)
                thread.join();
            throw;
        }
        for (auto &thread : threads)
            thread.join();
        for (auto &failure : failures)
            if (failure)
                std::rethrow_exception(failure);
    }
}

// Fast rank/unrank for decimal names base..base+N-1 (base 0 or 1) in byte order, like
// "1" < "10" < "100" < ... < "2". O(digits) per call, no big memory

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace spqr_partition_index::dense_decimal_names
{

    inline constexpr std::uint64_t max_nodes = 0xffffffffull;
    inline constexpr std::uint64_t invalid_raw = std::numeric_limits<std::uint64_t>::max();

    class DenseDecimalNamespace
    {
      public:
        DenseDecimalNamespace() = default;

        DenseDecimalNamespace(std::uint64_t base, std::uint64_t nodes)
        {
            if (base > 1u || nodes == 0u || nodes > max_nodes)
            {
                throw std::invalid_argument(
                    "dense decimal namespace outside its closed-form domain");
            }
            base_ = base;
            nodes_ = nodes;
            last_ = base + nodes - 1u;
            digits_ = digits(std::max<std::uint64_t>(last_, 1u));
            const unsigned D = digits_;
            // rank(v) for 1 <= v <= last, d = digits(v) (see rank_of_value):
            //   sum_{j>=0} floor(v / 10^j) - R(d) + (d - 1)
            //   + [d < D] (v * 10 R(D-d-1) - 10^d R(D-1-d))
            //   + max(0, min(v * 10^(D-d) - 1, last) - (10^(D-1) - 1))   [d < D]
            //   + (1 - base)
            // where R(k) = (10^k - 1) / 9. Every intermediate is < 10^11.
            for (unsigned d = 1u; d <= D; ++d)
            {
                const bool shorter = d < D;
                constant_[d] =
                    -static_cast<std::int64_t>(repunit(d)) + static_cast<std::int64_t>(d - 1u) +
                    static_cast<std::int64_t>(1u - base) -
                    (shorter ? static_cast<std::int64_t>(power10(d) * repunit(D - 1u - d)) : 0);
                multiplier_[d] = shorter ? static_cast<std::int64_t>(10u * repunit(D - d - 1u)) : 0;
                scale_[d] = shorter ? static_cast<std::int64_t>(power10(D - d)) : 0;
            }
            top_floor_ = static_cast<std::int64_t>(power10(D - 1u)) - 1;
        }

        bool bound() const noexcept { return nodes_ != 0u; }
        std::uint64_t base() const noexcept { return base_; }
        std::uint64_t nodes() const noexcept { return nodes_; }

        // Rank of the node id `raw`, which must be below nodes()
        std::uint32_t rank(std::uint64_t raw) const noexcept
        {
            const std::uint64_t value = raw + base_;
            if (value == 0u)
                return 0u;
            return static_cast<std::uint32_t>(rank_of_value(value));
        }

        std::uint64_t unrank(std::uint64_t rank) const noexcept
        {
            if (rank >= nodes_)
                return invalid_raw;
            std::uint64_t k = rank;
            if (base_ == 0u)
            {
                if (k == 0u)
                    return 0u;
                --k;
            }
            // Walk the decimal trie. A full child holds repunit(m+1) values, the others repunit(m)
            // At most one child is partial
            const std::uint64_t limit = last_ + 1u;
            std::uint64_t prefix = 0u;
            std::uint64_t first_digit = 1u;
            for (unsigned level = 1u; level <= digits_; ++level)
            {
                const unsigned m = digits_ - level;
                const std::uint64_t full = repunit(m + 1u);
                const std::uint64_t below = repunit(m);
                const std::uint64_t first_child = prefix * 10u + first_digit;
                const std::uint64_t full_children_end = limit / power10(m);
                const std::uint64_t full_children =
                    full_children_end <= first_child
                        ? 0u
                        : std::min<std::uint64_t>(full_children_end - first_child,
                                                  10u - first_digit);
                std::uint64_t x = first_digit;
                if (k < full_children * full)
                {
                    x += k / full;
                    k %= full;
                }
                else
                {
                    k -= full_children * full;
                    x += full_children;
                    if (x > 9u)
                        return invalid_raw;
                    const std::uint64_t child = prefix * 10u + x;
                    const std::uint64_t child_low = child * power10(m);
                    const std::uint64_t partial =
                        below + (limit > child_low ? limit - child_low : 0u);
                    if (k >= partial)
                    {
                        if (below == 0u)
                            return invalid_raw;
                        k -= partial;
                        x += 1u + k / below;
                        k %= below;
                        if (x > 9u)
                            return invalid_raw;
                    }
                }
                const std::uint64_t value = prefix * 10u + x;
                if (k == 0u)
                    return value > last_ ? invalid_raw : value - base_;
                --k;
                prefix = value;
                first_digit = 0u;
            }
            return invalid_raw;
        }

        template <class Emit> void for_each_raw_in_rank_order(Emit &&emit) const
        {
            if (nodes_ == 0u)
                return;
            if (base_ == 0u)
                emit(std::uint64_t{0u});
            if (last_ == 0u)
                return;
            const std::uint64_t descend_limit = last_ / 10u;
            std::uint64_t value = 1u;
            for (;;)
            {
                emit(value - base_);
                if (value <= descend_limit)
                {
                    value *= 10u;
                    continue;
                }
                while (value % 10u == 9u || value == last_)
                {
                    value /= 10u;
                    if (value == 0u)
                        return;
                }
                ++value;
            }
        }

        bool self_test() const
        {
            if (!bound())
                return false;
            std::vector<std::uint64_t> raws;
            raws.reserve(4096u + 64u);
            const auto add_value = [&](std::uint64_t value)
            {
                if (value >= base_ && value <= last_)
                    raws.push_back(value - base_);
            };
            for (unsigned k = 0u; k <= digits_; ++k)
            {
                const std::uint64_t p = power10(k);
                for (const std::uint64_t value : {p - 1u, p, p + 1u, 2u * p, 9u * p})
                    add_value(value);
                add_value(repunit(k) * 9u);
            }
            for (std::uint64_t back = 0u; back != 3u && back <= last_; ++back)
                add_value(last_ - back);
            add_value(lexicographic_max());
            constexpr std::uint64_t strides = 2048u;
            for (std::uint64_t i = 0u; i != strides; ++i)
                raws.push_back(nodes_ == 1u ? 0u : i * (nodes_ - 1u) / (strides - 1u));
            for (std::uint64_t i = 0u; i != strides; ++i)
            {
                const std::uint64_t k = nodes_ == 1u ? 0u : i * (nodes_ - 1u) / (strides - 1u);
                const std::uint64_t raw = unrank(k);
                if (raw >= nodes_ || rank(raw) != k)
                    return false;
                raws.push_back(raw);
                if (k + 1u < nodes_)
                {
                    const std::uint64_t next = unrank(k + 1u);
                    if (next >= nodes_ || !(name_less(raw, next)))
                        return false;
                }
            }
            for (const std::uint64_t raw : raws)
            {
                if (raw >= nodes_)
                    return false;
                const std::uint64_t k = rank(raw);
                if (k >= nodes_ || unrank(k) != raw)
                    return false;
            }
            if (unrank(0u) != 0u || unrank(nodes_ - 1u) != lexicographic_max() - base_ ||
                rank(lexicographic_max() - base_) != nodes_ - 1u)
            {
                return false;
            }
            std::sort(raws.begin(), raws.end());
            raws.erase(std::unique(raws.begin(), raws.end()), raws.end());
            std::sort(raws.begin(), raws.end(),
                      [&](std::uint64_t a, std::uint64_t b) { return rank(a) < rank(b); });
            for (std::size_t i = 1u; i < raws.size(); ++i)
            {
                if (rank(raws[i - 1u]) >= rank(raws[i]) || !name_less(raws[i - 1u], raws[i]))
                {
                    return false;
                }
            }
            return true;
        }

        // Numeric value (not the id) of the largest name in text order
        std::uint64_t lexicographic_max() const noexcept
        {
            if (last_ == 0u)
                return 0u;
            std::uint64_t value = std::min<std::uint64_t>(9u, last_);
            while (value <= last_ / 10u)
                value = std::min<std::uint64_t>(value * 10u + 9u, last_);
            return value;
        }

        static constexpr std::uint64_t power10(unsigned k) noexcept
        {
            std::uint64_t result = 1u;
            for (unsigned i = 0u; i != k; ++i)
                result *= 10u;
            return result;
        }

        static constexpr std::uint64_t repunit(unsigned k) noexcept
        {
            return (power10(k) - 1u) / 9u;
        }

      private:
        static unsigned digits(std::uint64_t value) noexcept
        {
            // value < 10^10, since names are <= 2^32
            return 1u + (value >= 10u) + (value >= 100u) + (value >= 1000u) + (value >= 10000u) +
                   (value >= 100000u) + (value >= 1000000u) + (value >= 10000000u) +
                   (value >= 100000000u) + (value >= 1000000000u);
        }

        std::uint64_t rank_of_value(std::uint64_t value) const noexcept
        {
            // Values fit in u32, so the divisions are cheap. The sum needs u64
            const auto narrow = static_cast<std::uint32_t>(value);
            const std::uint64_t prefix_sum = std::uint64_t{narrow} + narrow / 10u + narrow / 100u +
                                             narrow / 1000u + narrow / 10000u + narrow / 100000u +
                                             narrow / 1000000u + narrow / 10000000u +
                                             narrow / 100000000u + narrow / 1000000000u;
            const unsigned d = digits(narrow);
            const auto v = static_cast<std::int64_t>(narrow);
            std::int64_t deepest = v * scale_[d] - 1;
            deepest = std::min(deepest, static_cast<std::int64_t>(last_)) - top_floor_;
            deepest = std::max<std::int64_t>(deepest, 0);
            return static_cast<std::uint64_t>(static_cast<std::int64_t>(prefix_sum) + constant_[d] +
                                              v * multiplier_[d] + deepest);
        }

        bool name_less(std::uint64_t left_raw, std::uint64_t right_raw) const noexcept
        {
            std::array<char, 24> left{};
            std::array<char, 24> right{};
            const auto l = std::to_chars(left.data(), left.data() + left.size(), left_raw + base_);
            const auto r =
                std::to_chars(right.data(), right.data() + right.size(), right_raw + base_);
            return std::string_view(left.data(), static_cast<std::size_t>(l.ptr - left.data())) <
                   std::string_view(right.data(), static_cast<std::size_t>(r.ptr - right.data()));
        }

        std::uint64_t base_ = 0u;
        std::uint64_t nodes_ = 0u;
        std::uint64_t last_ = 0u; // largest name value, base + N - 1
        unsigned digits_ = 0u;    // decimal digits of max(last, 1)
        std::array<std::int64_t, 11> constant_{};
        std::array<std::int64_t, 11> multiplier_{};
        std::array<std::int64_t, 11> scale_{};
        std::int64_t top_floor_ = 0; // 10^(D-1) - 1
    };

}
