// Reads big GFA files with several threads and cuts the graph into parts, so a .spqri index can be built part
// by part.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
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
        dense_numeric,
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

        void resize(std::size_t size) { resize(size, packed_max); }

        void resize(std::size_t size, std::uint64_t max_value)
        {
            storage_ = max_value > packed_max                                  ? Storage::u64
                       : max_value > std::numeric_limits<std::uint32_t>::max() ? Storage::u40
                                                                               : Storage::u32;
            if (uses_u64())
            {
                std::vector<std::uint32_t>().swap(low_);
                std::vector<std::uint8_t>().swap(high_);
                values_.resize(size);
            }
            else
            {
                std::vector<std::uint64_t>().swap(values_);
                low_.resize(size);
                if (uses_u32())
                    std::vector<std::uint8_t>().swap(high_);
                else
                    high_.resize(size);
            }
        }

        void clear() noexcept
        {
            std::vector<std::uint32_t>().swap(low_);
            std::vector<std::uint8_t>().swap(high_);
            std::vector<std::uint64_t>().swap(values_);
            storage_ = Storage::u40;
        }

        void reserve(std::size_t size)
        {
            if (uses_u64())
                values_.reserve(size);
            else
            {
                low_.reserve(size);
                if (!uses_u32())
                    high_.reserve(size);
            }
        }

        void truncate(std::size_t size)
        {
            if (size > this->size())
                throw std::out_of_range("wide GFA column truncation");
            if (uses_u64())
                values_.resize(size);
            else
            {
                low_.resize(size);
                if (!uses_u32())
                    high_.resize(size);
            }
        }

        void reverse()
        {
            if (uses_u64())
                std::reverse(values_.begin(), values_.end());
            else
            {
                std::reverse(low_.begin(), low_.end());
                if (!uses_u32())
                    std::reverse(high_.begin(), high_.end());
            }
        }

        void push_back(std::uint64_t value)
        {
            if (!uses_u64() && value > packed_max)
                promote_u64();
            else if (uses_u32() && value > std::numeric_limits<std::uint32_t>::max())
            {
                high_.resize(low_.size(), 0);
                storage_ = Storage::u40;
            }
            if (uses_u64())
                values_.push_back(value);
            else
            {
                low_.push_back(static_cast<std::uint32_t>(value));
                if (!uses_u32())
                    high_.push_back(static_cast<std::uint8_t>(value >> 32));
            }
        }

        std::size_t size() const noexcept { return uses_u64() ? values_.size() : low_.size(); }
        bool empty() const noexcept { return size() == 0; }
        bool uses_u32() const noexcept { return storage_ == Storage::u32; }
        bool uses_u64() const noexcept { return storage_ == Storage::u64; }
        const std::uint32_t *u32_data() const noexcept
        {
            return uses_u32() ? low_.data() : nullptr;
        }
        const std::uint32_t *low_data() const noexcept
        {
            return uses_u64() ? nullptr : low_.data();
        }
        const std::uint8_t *high_data() const noexcept
        {
            return storage_ == Storage::u40 ? high_.data() : nullptr;
        }
        const std::uint64_t *u64_data() const noexcept
        {
            return uses_u64() ? values_.data() : nullptr;
        }

        Reference operator[](std::size_t index) { return Reference(*this, index); }

        std::uint64_t operator[](std::size_t index) const noexcept { return get(index); }

      private:
        enum class Storage : std::uint8_t
        {
            u32,
            u40,
            u64
        };
        static constexpr std::uint64_t packed_max = (std::uint64_t(1) << 40) - 1;

        void set(std::size_t index, std::uint64_t value)
        {
            if (uses_u64())
            {
                values_[index] = value;
                return;
            }
            if (value > (uses_u32() ? std::numeric_limits<std::uint32_t>::max() : packed_max))
            {
                throw std::overflow_error("wide GFA id does not fit its column");
            }
            low_[index] = static_cast<std::uint32_t>(value);
            if (!uses_u32())
                high_[index] = static_cast<std::uint8_t>(value >> 32);
        }

        std::uint64_t get(std::size_t index) const noexcept
        {
            if (uses_u64())
                return values_[index];
            if (uses_u32())
                return low_[index];
            return static_cast<std::uint64_t>(low_[index]) |
                   (static_cast<std::uint64_t>(high_[index]) << 32);
        }

        void promote_u64()
        {
            values_.resize(low_.size());
            for (std::size_t i = 0; i < low_.size(); ++i)
                values_[i] = get(i);
            std::vector<std::uint32_t>().swap(low_);
            std::vector<std::uint8_t>().swap(high_);
            storage_ = Storage::u64;
        }

        std::vector<std::uint32_t> low_;
        std::vector<std::uint8_t> high_;
        std::vector<std::uint64_t> values_;
        Storage storage_ = Storage::u40;
    };

    struct EdgeColumns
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

        void resize(std::size_t size, std::uint64_t max_node)
        {
            source.resize(size, max_node);
            target.resize(size, max_node);
            orientation.resize(size);
        }

        void clear() noexcept
        {
            source.clear();
            target.clear();
            std::vector<std::uint8_t>().swap(orientation);
        }

        std::uint64_t size() const noexcept;
        bool empty() const noexcept { return source.empty(); }
    };

    struct HaplotypePath
    {
        char kind = 'G';
        std::uint64_t input_ordinal = 0;
        std::string name;
        std::string sample;
        std::string locus;
        std::string metadata;
        std::uint64_t haplotype = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t phase_block = std::numeric_limits<std::uint64_t>::max();
        std::uint8_t sense = 0;
        std::uint64_t range_begin = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t range_end = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t step_begin = 0;
        std::uint64_t step_end = 0;
        bool eligible = true;
    };

    struct HaplotypeSteps
    {
        PackedEdgeIndices nodes;
        std::vector<std::uint8_t> reverse;

        std::size_t size() const noexcept { return nodes.size(); }
        bool empty() const noexcept { return nodes.empty(); }

        void push_back(std::uint64_t node, std::uint8_t is_reverse)
        {
            nodes.push_back(node);
            reverse.push_back(is_reverse);
        }
    };

    struct Graph
    {
        std::uint64_t nodes = 0;
        NodeNameMode node_name_mode = NodeNameMode::stored;
        std::uint64_t dense_name_base = 0;
        std::uint64_t trash_node_begin = std::numeric_limits<std::uint64_t>::max();
        std::vector<std::uint64_t> node_name_offsets;
        std::vector<char> node_name_bytes;
        std::vector<std::uint64_t> node_bp_lengths;
        std::vector<std::uint8_t> node_bp_length_known;
        EdgeColumns edges;
        std::vector<HaplotypePath> haplotype_paths;
        HaplotypeSteps haplotype_steps;
        bool legacy_node_order_identity = false;

        std::uint64_t node_count() const noexcept;
        std::uint64_t edge_count() const noexcept;
        bool has_stored_node_names() const noexcept;
        bool has_dense_numeric_names() const noexcept;
        bool has_numeric_node_names() const noexcept;
        bool node_has_numeric_name(std::uint64_t node) const noexcept;
        std::uint64_t named_node_count() const noexcept;
        std::uint64_t numeric_name_base() const;
        std::uint64_t numeric_node_name(std::uint64_t node) const;
        std::string_view node_name(std::uint64_t node) const;
        std::string node_name_string(std::uint64_t node) const;
        std::string oriented_node_name_string(std::uint64_t node) const;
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
        EdgeColumns wide_edge_indices;
        std::uint64_t isolated_components = 0;
    };

    Graph parse_buffer(const char *data, std::size_t size, std::uint32_t threads = 1,
                       bool retain_source_metadata = false);
    Graph read_mmap(const std::string &path, std::uint32_t threads = 1,
                    bool retain_source_metadata = false);
    // Optional progress callbacks, called once per chunk and not per record.
    // advance() may be called from several threads, so callbacks must be thread safe
    struct ReadProgress
    {
        void *context = nullptr;
        void (*begin)(void *, const char *, std::uint64_t) = nullptr;
        void (*advance)(void *, std::uint64_t) = nullptr;
        void (*pause)(void *) = nullptr;
    };
    // Reads only what haplotype presence needs (which haplotypes visit each node).
    // Keeps each oriented path step and its source but not the W line text, so it can't write full path metadata
    Graph read_mmap_for_haplotype_presence(const std::string &path, std::uint32_t threads = 1,
                                           ReadProgress progress = {});
    Graph read_mmap_with_progress(const std::string &path, std::uint32_t threads,
                                  bool retain_source_metadata, ReadProgress progress);
    // Reads records in file order on one thread, and fills legacy_to_wide with node ids in the order they first appear
    Graph read_mmap_with_legacy_order(const std::string &path,
                                      std::vector<std::uint64_t> &legacy_to_wide,
                                      std::uint32_t threads = 1,
                                      bool retain_source_metadata = false);
    Graph read_gzip(const std::string &path, std::uint32_t threads = 1,
                    bool retain_source_metadata = false);
    std::vector<std::uint64_t> legacy_first_occurrence_order_mmap(const std::string &path,
                                                                  const Graph &graph,
                                                                  std::uint32_t threads = 1);
    std::vector<std::uint64_t> legacy_first_occurrence_order_gzip(const std::string &path,
                                                                  const Graph &graph,
                                                                  std::uint32_t threads = 1);
    inline bool needs_wide_ids(std::uint64_t nodes, std::uint64_t edges) noexcept
    {
        const std::uint64_t max = std::numeric_limits<std::uint32_t>::max() >> 1u;
        return nodes > max || edges > (max - nodes) / 2u;
    }
    std::optional<Graph> read_mmap_if_wide(const std::string &path, std::uint32_t threads = 1,
                                           bool direct_u32_only = false,
                                           bool retain_source_metadata = false);
    std::optional<Graph> read_gzip_if_wide(const std::string &path, std::uint32_t threads = 1,
                                           bool direct_u32_only = false,
                                           bool retain_source_metadata = false);
    Partition partition_connected(const Graph &graph, std::uint32_t threads = 1);
    Partition partition_connected_releasing_edges(Graph &graph, std::uint32_t threads = 1);

}

// Maps GBZ node ids to their place in the graph, with a small version for sparse ids.
namespace gbz_parser_detail
{

    template <class Id> std::uint64_t node_span(Id first, Id last)
    {
        if (first < 0 || last < first)
            throw std::runtime_error("invalid GBZ node id range");
        return static_cast<std::uint64_t>(last) - static_cast<std::uint64_t>(first) + 1;
    }

    template <class Id> std::size_t node_offset(Id node, Id first, std::size_t range)
    {
        if (node < first || node < 0)
            throw std::runtime_error("GBZ edge has an invalid node id");
        const std::uint64_t offset =
            static_cast<std::uint64_t>(node) - static_cast<std::uint64_t>(first);
        if (offset >= range)
            throw std::runtime_error("GBZ edge has an invalid node id");
        return static_cast<std::size_t>(offset);
    }

    inline bool sparse_node_map(std::uint64_t span, std::size_t entries)
    {
        return span > (std::uint64_t(1) << 20) &&
               static_cast<std::uint64_t>(entries) < (span - 1) / 4 + 1;
    }

    template <class Id> class NodeMap
    {
      public:
        NodeMap(Id first, Id last, std::size_t entries, std::uint64_t max_encoded)
            : first_(first), last_(last), max_encoded_(max_encoded),
              sparse_(sparse_node_map(node_span(first, last), entries))
        {
            if (sparse_)
                ranges_.reserve(entries);
            else
            {
                const std::uint64_t span = node_span(first, last);
                if (span > std::numeric_limits<std::size_t>::max())
                {
                    throw std::overflow_error("GBZ node id range is too large");
                }
                dense_.resize(static_cast<std::size_t>(span), max_encoded);
            }
        }

        void add(Id first, Id last, std::uint64_t ordinal)
        {
            if (finished_ || first < first_ || last > last_ || last < first ||
                ordinal >= max_encoded_)
            {
                throw std::runtime_error("invalid GBZ node range");
            }
            if (sparse_)
            {
                ranges_.push_back({first, last, ordinal});
                return;
            }
            const std::size_t begin = node_offset(first, first_, dense_.size());
            const std::size_t end = node_offset(last, first_, dense_.size());
            for (std::size_t i = begin;; ++i)
            {
                if (dense_[i] != 0)
                    throw std::runtime_error("GBZ has duplicate nodes");
                dense_[i] = ordinal + 1;
                if (i == end)
                    break;
            }
        }

        void finish()
        {
            if (finished_)
                return;
            finished_ = true;
            if (!sparse_)
                return;
            std::sort(ranges_.begin(), ranges_.end(), [](const Range &left, const Range &right)
                      { return left.first < right.first; });
            for (std::size_t i = 1; i < ranges_.size(); ++i)
            {
                if (ranges_[i].first <= ranges_[i - 1].last)
                {
                    throw std::runtime_error("GBZ has overlapping node ranges");
                }
            }
        }

        bool find(Id node, std::uint64_t &ordinal) const
        {
            if (!finished_)
                throw std::runtime_error("unfinished GBZ node map");
            if (node < first_ || node > last_)
                return false;
            if (!sparse_)
            {
                const std::uint64_t encoded = dense_[node_offset(node, first_, dense_.size())];
                if (encoded == 0)
                    return false;
                ordinal = encoded - 1;
                return true;
            }
            const auto it =
                std::upper_bound(ranges_.begin(), ranges_.end(), node,
                                 [](Id value, const Range &range) { return value < range.first; });
            if (it == ranges_.begin())
                return false;
            const Range &range = *std::prev(it);
            if (node > range.last)
                return false;
            ordinal = range.ordinal;
            return true;
        }

        std::uint64_t at(Id node) const
        {
            std::uint64_t ordinal = 0;
            if (!find(node, ordinal))
                throw std::runtime_error("GBZ edge has an unknown node");
            return ordinal;
        }

        bool sparse() const noexcept { return sparse_; }

      private:
        struct Range
        {
            Id first, last;
            std::uint64_t ordinal;
        };
        Id first_, last_;
        std::uint64_t max_encoded_;
        bool sparse_;
        bool finished_ = false;
        gfa_wide::PackedEdgeIndices dense_;
        std::vector<Range> ranges_;
    };

}
