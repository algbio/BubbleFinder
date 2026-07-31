// Reads big GFA files with several threads and cuts the graph into parts, so a .spqri index can be built part
// by part.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Reads big GFA files (plain or gzip) with 64 bit node ids and splits the graph into connected components.
namespace gfa_wide
{

    enum class NodeNameMode : std::uint8_t
    {
        stored,
        dense_zero_based,
        dense_one_based,
    };

    class PackedEdgeIndices
    {
      public:
        class Reference
        {
          public:
            Reference(PackedEdgeIndices &owner, std::size_t index) : owner_(owner), index_(index) {}

            Reference &operator=(std::uint64_t value)
            {
                owner_.set(index_, value);
                return *this;
            }

            Reference &operator=(const Reference &value)
            {
                return operator=(static_cast<std::uint64_t>(value));
            }

            operator std::uint64_t() const { return owner_.get(index_); }

          private:
            PackedEdgeIndices &owner_;
            std::size_t index_;
        };

        void resize(std::size_t size)
        {
            low_.resize(size);
            high_.resize(size);
        }

        void clear() noexcept
        {
            std::vector<std::uint32_t>().swap(low_);
            std::vector<std::uint8_t>().swap(high_);
        }

        std::size_t size() const noexcept { return low_.size(); }
        bool empty() const noexcept { return low_.empty(); }
        const std::uint32_t *low_data() const noexcept { return low_.data(); }
        const std::uint8_t *high_data() const noexcept { return high_.data(); }

        Reference operator[](std::size_t index) { return Reference(*this, index); }

        std::uint64_t operator[](std::size_t index) const noexcept { return get(index); }

      private:
        static constexpr std::uint64_t max_value = (std::uint64_t(1) << 40) - 1;

        void set(std::size_t index, std::uint64_t value)
        {
            if (value > max_value)
                throw std::overflow_error("too many wide GFA edges");
            low_[index] = static_cast<std::uint32_t>(value);
            high_[index] = static_cast<std::uint8_t>(value >> 32);
        }

        std::uint64_t get(std::size_t index) const noexcept
        {
            return static_cast<std::uint64_t>(low_[index]) |
                   (static_cast<std::uint64_t>(high_[index]) << 32);
        }

        std::vector<std::uint32_t> low_;
        std::vector<std::uint8_t> high_;
    };

    struct EdgeColumns
    {
        PackedEdgeIndices source;
        PackedEdgeIndices target;
        std::vector<std::uint8_t> orientation;

        std::uint64_t size() const noexcept;
    };

    struct Graph
    {
        std::uint64_t nodes = 0;
        NodeNameMode node_name_mode = NodeNameMode::stored;
        std::vector<std::uint64_t> node_name_offsets;
        std::vector<char> node_name_bytes;
        EdgeColumns edges;

        std::uint64_t node_count() const noexcept;
        std::uint64_t edge_count() const noexcept;
        bool has_stored_node_names() const noexcept;
        bool has_dense_numeric_names() const noexcept;
        std::uint64_t numeric_name_base() const;
        std::string_view node_name(std::uint64_t node) const;
        void set_dense_numeric_names(std::uint64_t base);
    };

    struct ComponentRange
    {
        std::uint64_t root = 0;
        std::uint64_t node_begin = 0;
        std::uint64_t node_count = 0;
        std::uint64_t edge_begin = 0;
        std::uint64_t edge_count = 0;
        bool uses_u32_local_ids = true;
        bool identity_mapping = false;
    };

    struct Partition
    {
        std::vector<ComponentRange> components;
        std::vector<std::uint64_t> local_to_global_nodes;
        std::vector<std::uint32_t> local_sources;
        std::vector<std::uint32_t> local_targets;
        std::vector<std::uint8_t> local_orientations;
        struct WideEdgeColumns
        {
            PackedEdgeIndices source;
            PackedEdgeIndices target;
            std::vector<std::uint8_t> orientation;

            void resize(std::size_t size)
            {
                source.resize(size);
                target.resize(size);
                orientation.resize(size);
            }

            void clear() noexcept
            {
                source.clear();
                target.clear();
                std::vector<std::uint8_t>().swap(orientation);
            }

            std::size_t size() const noexcept { return source.size(); }
            bool empty() const noexcept { return source.empty(); }
        } wide_edge_indices;
    };

    Graph parse_buffer(const char *data, std::size_t size, std::uint32_t threads = 1);
    Graph read_mmap(const std::string &path, std::uint32_t threads = 1);
    bool needs_wide_ids(std::uint64_t nodes, std::uint64_t edges) noexcept;
    std::optional<Graph> read_mmap_if_wide(const std::string &path, std::uint32_t threads = 1);
    Partition partition_connected(const Graph &graph, std::uint32_t threads = 1);
    Partition partition_connected_releasing_edges(Graph &graph, std::uint32_t threads = 1);

}
