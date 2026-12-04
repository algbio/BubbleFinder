// Reads the stored SPQR trees and topology of very big blocks, whose ids do not fit in 32 bits. Normal blocks keep
// 32 bit ids to save memory, so only these blocks pay for 64 bit ids.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iosfwd>
#include <istream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "util/spqr_partition_views.hpp"
#include "sp_compress_logical64.h"
#include "spqr_tree.h"
#include "util/spqr_partition_index.hpp"

// Builds, checks and writes the SPQR data of blocks too big for 32 bit ids.
// SPQR tree data with 64 bit ids, used when one block is too big for a normal part of the index
struct SpqrTree64;
struct SpqrPayloadTree64;
struct SpqrPayloadResult64;
struct SpqrGraphFFI64;
namespace gfa_wide
{
    struct EdgeColumns;
}

namespace spqr_partition_index
{

    struct WideSkeletonEdge
    {
        std::uint64_t src = 0;
        std::uint64_t dst = 0;
        std::uint64_t real_edge = 0;
        std::uint64_t virtual_id = 0;
        std::uint64_t twin_tree_node = 0;
        std::uint64_t twin_edge = 0;
    };

    // Stored trees use 64 bit node mappings, but the query reader can use 32 bit ones
    template <class Mapping> struct WideSpqrTreeColumnsFor
    {
        std::uint64_t source_node_count = 0;
        std::uint64_t source_edge_count = 0;
        std::uint64_t node_count = 0;
        std::uint64_t root = 0;
        std::vector<std::uint8_t> tree_node_types;
        std::vector<std::uint64_t> tree_node_parents;
        std::vector<std::uint64_t> tree_child_offsets;
        std::vector<std::uint64_t> tree_children;
        std::vector<std::uint64_t> skeleton_offsets;
        std::vector<std::uint64_t> node_mapping_offsets;
        std::vector<Mapping> node_mapping;
        std::vector<std::uint64_t> skeleton_node_counts;
    };

    struct WideSpqrTreeColumns : WideSpqrTreeColumnsFor<std::uint64_t>
    {
    };

    struct WideSpqrColumns : WideSpqrTreeColumns
    {
        std::vector<std::uint64_t> sources;
        std::vector<std::uint64_t> targets;
        std::vector<std::uint8_t> orientations;
    };

    struct WideSpqrPayload : WideSpqrColumns
    {
        std::vector<WideSkeletonEdge> skeleton_edges;
        void validate() const;
        void write(std::ostream &out) const;
        static WideSpqrPayload read(std::istream &in);
    };

    struct WideSpqrGraph
    {
        std::uint64_t source_node_count = 0;
        std::uint64_t source_edge_count = 0;
        std::uint64_t node_count = 0;
        std::vector<std::uint64_t> sources;
        std::vector<std::uint64_t> targets;
        std::vector<std::uint8_t> orientations;
    };

    bool is_wide_spqr_payload(std::istream &in);
    WideSpqrGraph read_wide_spqr_graph(std::istream &in);

    WideSpqrPayload make_wide_spqr_payload(const SpqrTree64 *tree, std::uint64_t node_count,
                                           std::vector<std::uint64_t> sources,
                                           std::vector<std::uint64_t> targets,
                                           std::vector<std::uint8_t> orientations);

    WideSpqrPayload make_wide_spqr_payload_from_payload_tree(
        const SpqrPayloadTree64 *tree, std::uint64_t source_node_count,
        std::uint64_t source_edge_count, std::uint64_t node_count,
        std::vector<std::uint64_t> sources, std::vector<std::uint64_t> targets,
        std::vector<std::uint8_t> orientations);

    void write_wide_spqr_payload(std::ostream &out, const SpqrTree64 *tree,
                                 std::uint64_t node_count,
                                 const std::vector<std::uint64_t> &sources,
                                 const std::vector<std::uint64_t> &targets,
                                 const std::vector<std::uint8_t> &orientations);

    std::streampos write_wide_spqr_payload_prefix_from_graph(
        std::ostream &out, const SpqrGraphFFI64 *graph, std::uint64_t source_node_count,
        std::uint64_t source_edge_count, std::uint64_t node_count,
        const std::vector<std::uint8_t> &orientations);

    void finish_wide_spqr_payload_from_graph(std::ostream &out, const SpqrPayloadTree64 *tree,
                                             std::streampos root_position);

    // Takes over result even if writing throws. Do not use or free it after the call
    void finish_wide_spqr_payload_from_graph_consuming(std::ostream &out,
                                                       SpqrPayloadResult64 *result,
                                                       std::streampos root_position);

    // Reads the tree built by Rust and its packed arrays in place, without making u64 copies
    void validate_wide_spqr_payload_tree(const SpqrPayloadTree64 *tree,
                                         std::uint64_t source_node_count,
                                         std::uint64_t source_edge_count, std::uint64_t node_count,
                                         const gfa_wide::EdgeColumns &graph);

    // Call validate_wide_spqr_payload_tree before this
    void write_validated_wide_spqr_payload_tree(std::ostream &out, const SpqrPayloadTree64 *tree,
                                                std::uint64_t source_node_count,
                                                std::uint64_t source_edge_count,
                                                std::uint64_t node_count,
                                                const gfa_wide::EdgeColumns &graph);

    // Reads the SPQR data and source graph of a big block (64 bit ids) straight from the mapped file, without copying.

    // Only rows from split edges need their own entry. The lookup table is capped at 64 MiB
    class WideSourceGraphProjection
    {
      public:
        struct Row
        {
            std::uint64_t original, source, target;
            std::uint8_t orientation;
        };
        struct Location
        {
            std::uint64_t expanded;
            const Row *subdivision;
        };

        template <class Paths>
        explicit WideSourceGraphProjection(std::uint64_t count, const Paths &paths)
        {
            rows_.reserve(paths.size());
            for (const auto &path : paths)
                rows_.push_back({path.original, path.x, path.y, path.orientation});
            const auto buckets = count / bucket_size + (count % bucket_size != 0);
            if (rows_.size() >= 64 && rows_.size() <= UINT32_MAX && buckets < max_buckets)
            {
                starts_.resize(static_cast<std::size_t>(buckets + 1));
                std::uint32_t rank = 0;
                for (std::size_t bucket = 0; bucket < buckets; ++bucket)
                {
                    starts_[bucket] = rank;
                    while (rank < rows_.size() && rows_[rank].original / bucket_size == bucket)
                        ++rank;
                }
                starts_.back() = rank;
            }
        }

        Location at(std::uint64_t edge) const noexcept
        {
            auto first = rows_.begin(), last = rows_.end();
            if (!starts_.empty())
            {
                const auto bucket = static_cast<std::size_t>(edge / bucket_size);
                const auto start = starts_[bucket], end = starts_[bucket + 1];
                if (start == end)
                    return {edge + start, nullptr};
                first += start;
                last = rows_.begin() + end;
            }
            const auto next =
                std::lower_bound(first, last, edge, [](const Row &row, std::uint64_t value)
                                 { return row.original < value; });
            const auto rank = static_cast<std::uint64_t>(next - rows_.begin());
            return {edge + rank, next != last && next->original == edge ? &*next : nullptr};
        }

      private:
        static constexpr std::uint64_t bucket_size = 4096;
        static constexpr std::uint64_t max_buckets = (64u * 1024u * 1024u) / sizeof(std::uint32_t);
        std::vector<Row> rows_;
        std::vector<std::uint32_t> starts_;
    };

    // Reads edge rows straight from the mapped file. Only rows of subdivided edges are replaced
    struct WideDirectQuerySourceRows
    {
        const std::uint8_t *sources = nullptr;
        const std::uint8_t *targets = nullptr;
        const std::uint8_t *orientations = nullptr;
        std::uint64_t chunk_mask = 0u;
        bool packed = false;
        explicit operator bool() const noexcept { return sources != nullptr; }
        std::array<std::uint32_t, 2> endpoints_at(std::uint64_t edge) const noexcept
        {
            // endpoints were already checked to fit u32, so read just the low words
            const auto low = [](const std::uint8_t *bytes)
            {
                std::uint32_t value;
                std::memcpy(&value, bytes, sizeof(value));
                return value;
            };
            if (!packed)
                return {low(sources + 8u * edge), low(targets + 8u * edge)};
            const auto half = 2u * edge;
            const auto target = 4u * half + (half & chunk_mask);
            return {low(sources + target + 4u), low(targets + target)};
        }
        std::array<std::uint32_t, 3> at(std::uint64_t edge) const noexcept
        {
            const auto endpoints = endpoints_at(edge);
            return {endpoints[0], endpoints[1], orientations[edge]};
        }
    };
    template <class Value> class WideSourceGraphColumnView
    {
      public:
        using value_type = Value;
        std::uint64_t size() const noexcept { return size_; }
        bool empty() const noexcept { return size_ == 0; }

        Value operator[](std::uint64_t index) const noexcept
        {
            if (projection_)
            {
                const auto location = projection_->at(index);
                if (location.subdivision)
                {
                    if constexpr (sizeof(Value) == 1)
                        return location.subdivision->orientation;
                    else
                        return source_ ? location.subdivision->source
                                       : location.subdivision->target;
                }
                index = location.expanded;
            }
            return unprojected(index);
        }

        Value at(std::uint64_t index) const
        {
            if (index >= size_)
                throw std::out_of_range("mapped wide SPQR graph column");
            return (*this)[index];
        }

        bool
        jointly_readable(const WideSourceGraphColumnView<std::uint64_t> &targets,
                         const WideSourceGraphColumnView<std::uint8_t> &orientations) const noexcept
        {
            return size_ == targets.size_ && size_ == orientations.size_ &&
                   projection_.get() == targets.projection_.get() &&
                   projection_.get() == orientations.projection_.get();
        }
        WideDirectQuerySourceRows direct_query_rows(
            const WideSourceGraphColumnView<std::uint64_t> &targets,
            const WideSourceGraphColumnView<std::uint8_t> &orientations) const noexcept
        {
            if (!jointly_readable(targets, orientations) || projection_ ||
                chunk_ != targets.chunk_ ||
                (chunk_ && (chunk_ < 2u || (chunk_ & (chunk_ - 1u)) != 0u ||
                            rows_ != targets.rows_ || !source_ || targets.source_)))
                return {};
            return {rows_, targets.rows_, orientations.rows_,
                    chunk_ ? ~std::uint64_t(chunk_ - 1u) : 0u, chunk_ != 0u};
        }
        // look up the subdivision rank once for the whole edge row
        std::array<std::uint64_t, 3>
        joint_row(std::uint64_t index, const WideSourceGraphColumnView<std::uint64_t> &targets,
                  const WideSourceGraphColumnView<std::uint8_t> &orientations) const noexcept
        {
            if (projection_)
            {
                const auto location = projection_->at(index);
                if (location.subdivision)
                {
                    const auto &row = *location.subdivision;
                    return {row.source, row.target, row.orientation};
                }
                index = location.expanded;
            }
            return {unprojected(index), targets.unprojected(index),
                    orientations.unprojected(index)};
        }

        void swap(WideSourceGraphColumnView &other) noexcept
        {
            using std::swap;
            swap(rows_, other.rows_);
            swap(size_, other.size_);
            swap(half_edges_, other.half_edges_);
            swap(chunk_, other.chunk_);
            swap(source_, other.source_);
            swap(projection_, other.projection_);
        }

        bool operator==(const std::vector<Value> &other) const noexcept
        {
            if (size_ != other.size())
                return false;
            for (std::uint64_t i = 0; i < size_; ++i)
                if ((*this)[i] != other[i])
                    return false;
            return true;
        }

      private:
        template <class> friend class WideSourceGraphColumnView;
        template <class> friend struct MappedWideSpqrPayloadFor;
        Value unprojected(std::uint64_t index) const noexcept
        {
            if constexpr (sizeof(Value) == 1)
                return rows_[index];
            else
            {
                if (!chunk_)
                    return word<std::uint64_t>(rows_ + 8 * index);
                const auto half = 2 * index + source_;
                const auto first = (chunk_ & (chunk_ - 1)) == 0 ? half & ~std::uint64_t(chunk_ - 1)
                                                                : (half / chunk_) * chunk_;
                const auto length = std::min<std::uint64_t>(chunk_, half_edges_ - first);
                const auto *batch = rows_ + 5 * first;
                const auto local = half - first;
                const auto value = word<std::uint32_t>(batch + 4 * local) |
                                   (std::uint64_t(batch[4 * length + local]) << 32);
                return value == mask40 ? UINT64_MAX : value;
            }
        }
        template <class Word> static Word word(const std::uint8_t *bytes) noexcept
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            Word result;
            std::memcpy(&result, bytes, sizeof(result));
            return result;
#else
            Word result = 0;
            for (unsigned i = 0; i < sizeof(result); ++i)
                result |= static_cast<Word>(bytes[i]) << (8u * i);
            return result;
#endif
        }
        static constexpr std::uint64_t mask40 = (std::uint64_t{1} << 40) - 1;
        const std::uint8_t *rows_ = nullptr;
        std::uint64_t size_ = 0, half_edges_ = 0;
        std::uint32_t chunk_ = 0;
        bool source_ = false;
        std::shared_ptr<const WideSourceGraphProjection> projection_;
    };

    // The index part must outlive this object. Rows may be unaligned,
    // so don't cast them to structs
    class WideSkeletonEdgeView
    {
      public:
        std::uint64_t size() const noexcept { return size_; }

        WideSkeletonEdge operator[](std::uint64_t index) const { return decode<false>(index); }

        // Once the tree's 32 bit checks pass, virtual edge ids fit in the low words
        WideSkeletonEdge query_edge(std::uint64_t index) const { return decode<true>(index); }

        std::array<std::uint32_t, 2> query_endpoints(std::uint64_t index) const noexcept
        {
            if (!packed_)
            {
                const auto *p = rows_ + 48 * index;
                return {static_cast<std::uint32_t>(word(p)),
                        static_cast<std::uint32_t>(word(p + 8))};
            }
            const auto *p = rows_ + 16 * index;
            const auto low = word(p), high = word(p + 8);
            return {static_cast<std::uint32_t>(low),
                    static_cast<std::uint32_t>((low >> 40) | (high << 24))};
        }

        std::uint64_t real_edge(std::uint64_t index) const noexcept
        {
            if (!packed_)
                return word(rows_ + 48 * index + 16);
            const auto high = word(rows_ + 16 * index + 8);
            return (high >> 56) == 0 ? (high >> 16) & mask40 : UINT64_MAX;
        }

      private:
        template <class> friend struct MappedWideSpqrPayloadFor;
        static WideSkeletonEdgeView read(std::istream &, const std::uint8_t *);

        template <bool Query> WideSkeletonEdge decode(std::uint64_t index) const
        {
            if (!packed_)
            {
                const auto *p = rows_ + 48 * index;
                return {word(p),      word(p + 8),  word(p + 16),
                        word(p + 24), word(p + 32), word(p + 40)};
            }
            const auto *p = rows_ + 16 * index;
            const auto low = word(p), high = word(p + 8);
            WideSkeletonEdge edge{low & mask40, (low >> 40) | ((high & 0xffff) << 24),
                                  UINT64_MAX,   UINT64_MAX,
                                  UINT64_MAX,   UINT64_MAX};
            const auto id = (high >> 16) & mask40;
            const auto kind = high >> 56;
            if (kind == 0 && (Query || id != mask40))
            {
                edge.real_edge = id;
                return edge;
            }
            if ((kind == 2 || kind == 3) &&
                (Query || (id >= first_virtual_ && id - first_virtual_ < pair_count_)))
            {
                const auto pair = id - first_virtual_;
                const auto column = kind == 2 ? 2 : 0;
                edge.virtual_id = id;
                if constexpr (Query)
                {
                    edge.twin_tree_node = pairs_[column].low_at(pair);
                    edge.twin_edge = pairs_[column + 1].low_at(pair);
                }
                else
                {
                    edge.twin_tree_node = pairs_[column].at(pair, pair_count_);
                    edge.twin_edge = pairs_[column + 1].at(pair, pair_count_);
                }
                return edge;
            }
            if (kind == 4 && id == mask40)
                return edge;
            throw std::runtime_error("invalid mapped packed SPQR skeleton state");
        }

        static constexpr std::uint64_t mask40 = (std::uint64_t{1} << 40) - 1;

        template <class Word = std::uint64_t> static Word word(const std::uint8_t *bytes) noexcept
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            Word result;
            std::memcpy(&result, bytes, sizeof(result));
            return result;
#else
            Word result = 0;
            for (unsigned i = 0; i < sizeof(result); ++i)
                result |= static_cast<Word>(bytes[i]) << (8u * i);
            return result;
#endif
        }

        struct U40Column
        {
            const std::uint8_t *bytes = nullptr;
            std::uint32_t chunk = 0;
            std::uint64_t chunk_start(std::uint64_t index) const noexcept
            {
                return (chunk & (chunk - 1)) == 0 ? index & ~std::uint64_t(chunk - 1)
                                                  : (index / chunk) * chunk;
            }
            std::uint32_t low_at(std::uint64_t index) const noexcept
            {
                return word<std::uint32_t>(bytes + 4 * index + chunk_start(index));
            }
            std::uint64_t at(std::uint64_t index, std::uint64_t count) const noexcept
            {
                const auto first = chunk_start(index);
                const auto local = index - first;
                const auto length = count - first < chunk ? count - first : chunk;
                const auto *batch = bytes + 5 * first;
                const auto value = word<std::uint32_t>(batch + 4 * local) |
                                   (std::uint64_t(batch[4 * length + local]) << 32);
                return value == mask40 ? UINT64_MAX : value;
            }
        };

        const std::uint8_t *rows_ = nullptr;
        std::uint64_t size_ = 0, first_virtual_ = 0, pair_count_ = 0;
        std::array<U40Column, 4> pairs_{};
        bool packed_ = false;
    };

    template <class Mapping>
    struct MappedWideSpqrPayloadFor
        : std::conditional_t<std::is_same_v<Mapping, std::uint64_t>, WideSpqrTreeColumns,
                             WideSpqrTreeColumnsFor<Mapping>>
    {
        WideSourceGraphColumnView<std::uint64_t> sources, targets;
        WideSourceGraphColumnView<std::uint8_t> orientations;
        WideSkeletonEdgeView skeleton_edges;
        static MappedWideSpqrPayloadFor read(const std::uint8_t *data, std::uint64_t size);

        // Returns empty unless every node id fits the query's vertex column. Then use read()
        static std::optional<MappedWideSpqrPayloadFor>
        read_if_mapping_fits(const std::uint8_t *data, std::uint64_t size);

        template <class Paths> void project_source_graph(const Paths &paths)
        {
            const auto projection =
                std::make_shared<WideSourceGraphProjection>(this->source_edge_count, paths);
            sources.projection_ = targets.projection_ = orientations.projection_ = projection;
            sources.size_ = targets.size_ = orientations.size_ = this->source_edge_count;
            this->node_count = this->source_node_count;
        }

      private:
        static MappedWideSpqrPayloadFor read_body(std::istream &input, const std::uint8_t *data,
                                                  MappedWideSpqrPayloadFor prefix);
    };

    using MappedWideSpqrPayload = MappedWideSpqrPayloadFor<std::uint64_t>;
    using MappedWideSpqrQueryPayload = MappedWideSpqrPayloadFor<std::uint32_t>;

    // Gets back the input graph of a big block by removing the extra nodes the writer added for parallel edges.

    // Removes only the S3 nodes that the 64 bit writer added for parallel edges.
    // Real degree two vertices stay. Each removed leaf becomes its real edge in the next P node
    namespace wide_query_projection_detail
    {
        template <class Index> struct Path
        {
            Index first, second, original;
            std::uint64_t x, y;
            std::uint8_t orientation;
        };

        // The original edge id is the split edge id minus the second halves at or before it
        template <class Index> class SubdivisionEdgeRank
        {
            static constexpr std::size_t bucket_size = 4096u;
            static constexpr std::size_t max_bucket_entries =
                (64u * 1024u * 1024u) / sizeof(std::uint32_t);
            std::size_t expanded_count_ = 0;
            std::vector<Index> ids_;
            std::vector<std::uint32_t> bucket_starts_;
            bool dense_ = false;

          public:
            SubdivisionEdgeRank() = default;
            SubdivisionEdgeRank(std::size_t expanded_count, const std::vector<Path<Index>> &paths)
                : expanded_count_(expanded_count)
            {
                // Direct table when at least 1 in 16 edges is removed, else a sorted id list
                const auto dense_threshold = expanded_count / 16u + (expanded_count % 16u != 0u);
                dense_ = !paths.empty() && paths.size() >= dense_threshold;
                if (!dense_)
                {
                    ids_.reserve(paths.size());
                    for (const auto &path : paths)
                        ids_.push_back(path.second);
                    const auto buckets =
                        expanded_count / bucket_size + (expanded_count % bucket_size != 0u);
                    // Skip the bucket index when there are very few subdivisions or huge gaps
                    if (paths.size() >= 64u && paths.size() <= UINT32_MAX &&
                        buckets < max_bucket_entries && buckets / 64u < paths.size())
                    {
                        bucket_starts_.resize(buckets + 1u);
                        std::uint32_t rank = 0;
                        for (std::size_t bucket = 0; bucket < buckets; ++bucket)
                        {
                            bucket_starts_[bucket] = rank;
                            while (rank < ids_.size() && ids_[rank] / bucket_size == bucket)
                                ++rank;
                        }
                        bucket_starts_.back() = rank;
                    }
                    return;
                }
                ids_.resize(expanded_count);
                std::size_t path = 0;
                for (std::size_t edge = 0; edge < expanded_count; ++edge)
                {
                    if (path < paths.size() && paths[path].second == edge)
                        ++path;
                    ids_[edge] = static_cast<Index>(edge - path);
                }
            }

            Index at(std::uint64_t edge) const
            {
                if (edge >= expanded_count_)
                    throw std::out_of_range("wide source edge rank");
                if (dense_)
                    return ids_[static_cast<std::size_t>(edge)];
                if (ids_.empty())
                    return static_cast<Index>(edge);
                auto first = ids_.begin(), last = ids_.end();
                if (!bucket_starts_.empty())
                {
                    const auto bucket = static_cast<std::size_t>(edge / bucket_size);
                    const auto start = bucket_starts_[bucket], end = bucket_starts_[bucket + 1u];
                    if (start == end)
                        return static_cast<Index>(edge - start);
                    first += start;
                    last = ids_.begin() + end;
                }
                const auto end = std::upper_bound(first, last, edge);
                return static_cast<Index>(edge - static_cast<std::size_t>(end - ids_.begin()));
            }
        };

        // Callers check the columns and pick the id width first
        template <class Index, class Payload>
        inline std::vector<Path<Index>> collect_paths(const Payload &p)
        {
            std::vector<Path<Index>> paths;
            paths.reserve(p.node_count - p.source_node_count);
            std::size_t e = 0;
            for (Index original = 0; original < p.source_edge_count; ++original)
            {
                if (e >= p.sources.size())
                    throw std::invalid_argument("truncated wide source edge sequence");
                if (p.sources[e] < p.source_node_count && p.targets[e] < p.source_node_count)
                {
                    ++e;
                    continue;
                }
                const bool forward = p.sources[e] < p.source_node_count;
                const auto middle = forward ? p.targets[e] : p.sources[e];
                if (e + 1u >= p.sources.size() || middle != p.source_node_count + paths.size())
                    throw std::invalid_argument("invalid anonymous wide vertex sequence");
                // Check the direction rule the writer used for paths, and don't guess sides.
                // Any other encoding fails
                const auto x = forward ? p.sources[e] : p.targets[e];
                const auto y = forward ? p.targets[e + 1] : p.sources[e + 1];
                if ((forward ? p.sources[e + 1] : p.targets[e + 1]) != middle || x == y ||
                    x >= p.source_node_count || y >= p.source_node_count ||
                    ((p.orientations[e] >> (forward ? 1u : 0u)) & 1u) != (forward ? 1u : 0u) ||
                    ((p.orientations[e + 1] >> (forward ? 0u : 1u)) & 1u) != (forward ? 0u : 1u))
                    throw std::invalid_argument("unsupported anonymous wide edge encoding");
                const auto orientation = static_cast<std::uint8_t>(
                    forward ? (p.orientations[e] & 1u) | (p.orientations[e + 1] & 2u)
                            : (1u - ((p.orientations[e] >> 1u) & 1u)) |
                                  ((1u - (p.orientations[e + 1] & 1u)) << 1u));
                paths.push_back({static_cast<Index>(e), static_cast<Index>(e + 1), original, x, y,
                                 orientation});
                e += 2;
            }
            if (paths.size() != p.node_count - p.source_node_count || e != p.sources.size())
                throw std::invalid_argument("wide source projection coverage");
            return paths;
        }

        template <class Index, class Payload>
        inline std::vector<Index> admit_anonymous_leaves(const Payload &p,
                                                         const std::vector<Path<Index>> &paths,
                                                         std::uint64_t &new_root)
        {
            constexpr auto index_none = std::numeric_limits<Index>::max();
            constexpr auto none = UINT64_MAX;
            std::vector<Index> replacement(p.tree_node_types.size(), index_none);
            std::vector<std::uint8_t> seen(paths.size(), 0u);
            new_root = p.root;
            for (Index n = 0; n < p.tree_node_types.size(); ++n)
            {
                const auto mb = p.node_mapping_offsets[n], me = p.node_mapping_offsets[n + 1];
                std::uint64_t anonymous = none;
                for (auto m = mb; m < me; ++m)
                    if (p.node_mapping[m] >= p.source_node_count)
                    {
                        if (anonymous != none)
                            throw std::invalid_argument(
                                "multiple anonymous vertices in wide skeleton");
                        anonymous = p.node_mapping[m] - p.source_node_count;
                    }
                if (anonymous == none)
                    continue;
                if (p.tree_node_types[n] != 0u || me - mb != 3u ||
                    p.skeleton_offsets[n + 1] - p.skeleton_offsets[n] != 3u || seen.at(anonymous)++)
                    throw std::invalid_argument("anonymous vertex is not a unique wide S3 leaf");
                const auto &path = paths.at(anonymous);
                unsigned real_mask = 0, virtuals = 0;
                std::uint64_t neighbor = none;
                for (auto i = p.skeleton_offsets[n]; i < p.skeleton_offsets[n + 1]; ++i)
                {
                    const auto &edge = p.skeleton_edges[i];
                    if (edge.real_edge == path.first)
                        real_mask |= 1u;
                    else if (edge.real_edge == path.second)
                        real_mask |= 2u;
                    else if (edge.real_edge == none && edge.virtual_id != none)
                    {
                        ++virtuals;
                        neighbor = edge.twin_tree_node;
                        const auto a = p.node_mapping[mb + edge.src],
                                   b = p.node_mapping[mb + edge.dst];
                        if (!((a == path.x && b == path.y) || (a == path.y && b == path.x)))
                            throw std::invalid_argument("anonymous leaf has wrong poles");
                    }
                    else
                        throw std::invalid_argument("anonymous leaf contains foreign real edge");
                }
                if (real_mask != 3u || virtuals != 1u || neighbor >= p.tree_node_types.size() ||
                    p.tree_node_types[neighbor] != 1u || p.skeleton_node_counts[neighbor] != 2u)
                    throw std::invalid_argument("anonymous leaf has no parallel owner");
                replacement[n] = path.original;
                if (n == p.root)
                    new_root = neighbor;
            }
            for (auto value : seen)
                if (value != 1u)
                    throw std::invalid_argument("anonymous leaf omitted");

            return replacement;
        }

        template <class Payload, class Index>
        inline void project_graph(Payload &p, const std::vector<Path<Index>> &paths)
        {
            // Restore original rows in place, because reads are always ahead of writes
            std::size_t read = 0, path_index = 0;
            for (std::size_t original = 0; original < p.source_edge_count; ++original)
            {
                if (path_index < paths.size() && paths[path_index].first == read)
                {
                    const auto path = paths[path_index++];
                    p.sources[original] = path.x;
                    p.targets[original] = path.y;
                    p.orientations[original] = path.orientation;
                    read += 2;
                }
                else
                {
                    p.sources[original] = p.sources[read];
                    p.targets[original] = p.targets[read];
                    p.orientations[original] = p.orientations[read++];
                }
            }
            p.sources.resize(p.source_edge_count);
            p.targets.resize(p.source_edge_count);
            p.orientations.resize(p.source_edge_count);
            p.node_count = p.source_node_count;
        }

        // Index is the integer type of local edge and tree node ids
        template <class Index> inline void project(WideSpqrPayload &p)
        {
            constexpr auto index_none = std::numeric_limits<Index>::max();
            constexpr auto none = UINT64_MAX;
            p.validate();
            if (p.node_count == p.source_node_count)
                return;
            if (p.node_count >= index_none || p.sources.size() >= index_none ||
                p.tree_node_types.size() >= index_none)
                throw std::overflow_error("wide source projection exceeds query adapter domain");
            const auto paths = collect_paths<Index>(p);
            // Two parallel edges alone form a block. Split, they give one S node with 4 edges, not two with 3
            // Restore its two edge P skeleton
            if (p.source_node_count == 2u && p.source_edge_count == 2u && paths.size() == 2u &&
                p.tree_node_types.size() == 1u && p.tree_node_types[0] == 0u &&
                p.node_mapping.size() == 4u && p.skeleton_edges.size() == 4u)
            {
                unsigned coverage = 0;
                for (const auto &edge : p.skeleton_edges)
                {
                    if (edge.real_edge >= 4u || (coverage & (1u << edge.real_edge)))
                        throw std::invalid_argument("invalid two-edge wide cycle coverage");
                    coverage |= 1u << edge.real_edge;
                }
                if (coverage != 15u)
                    throw std::invalid_argument("incomplete two-edge wide cycle");
                p.node_count = 2u;
                p.sources.resize(2);
                p.targets.resize(2);
                p.orientations.resize(2);
                for (std::size_t i = 0; i < 2; ++i)
                {
                    p.sources[i] = paths[i].x;
                    p.targets[i] = paths[i].y;
                    p.orientations[i] = paths[i].orientation;
                }
                p.root = 0u;
                p.tree_node_types = {1u};
                p.tree_node_parents = {none};
                p.tree_child_offsets = {0u, 0u};
                p.tree_children.clear();
                p.skeleton_node_counts = {2u};
                p.skeleton_offsets = {0u, 2u};
                p.node_mapping_offsets = {0u, 2u};
                p.node_mapping = {0u, 1u};
                p.skeleton_edges = {{0u, 1u, 0u, none, none, none}, {0u, 1u, 1u, none, none, none}};
                p.validate();
                return;
            }
            std::uint64_t new_root = p.root;
            const auto replacement = admit_anonymous_leaves<Index>(p, paths, new_root);
            const SubdivisionEdgeRank<Index> real_id(p.sources.size(), paths);

            std::vector<Index> node_id(p.tree_node_types.size(), index_none);
            Index kept = 0;
            for (std::size_t n = 0; n < node_id.size(); ++n)
                if (replacement[n] == index_none)
                    node_id[n] = kept++;
            if (!kept || node_id[new_root] == index_none)
                throw std::invalid_argument("wide projection removed root without owner");
            std::size_t write_node = 0, write_edge = 0, write_mapping = 0, write_child = 0;
            for (std::size_t n = 0; n < node_id.size(); ++n)
            {
                if (node_id[n] == index_none)
                    continue;
                const auto eb = p.skeleton_offsets[n], ee = p.skeleton_offsets[n + 1];
                const auto mb = p.node_mapping_offsets[n], me = p.node_mapping_offsets[n + 1];
                const auto cb = p.tree_child_offsets[n], ce = p.tree_child_offsets[n + 1];
                const auto parent = p.tree_node_parents[n];
                p.tree_node_types[write_node] = p.tree_node_types[n];
                p.skeleton_node_counts[write_node] = p.skeleton_node_counts[n];
                p.tree_node_parents[write_node] =
                    (parent == none || node_id[parent] == index_none) ? none : node_id[parent];
                p.skeleton_offsets[write_node] = write_edge;
                p.node_mapping_offsets[write_node] = write_mapping;
                p.tree_child_offsets[write_node] = write_child;
                for (auto i = mb; i < me; ++i)
                {
                    if (p.node_mapping[i] >= p.source_node_count)
                        throw std::invalid_argument("unprojected anonymous mapping");
                    p.node_mapping[write_mapping++] = p.node_mapping[i];
                }
                for (auto i = cb; i < ce; ++i)
                {
                    const auto child = p.tree_children[i];
                    if (node_id[child] != index_none)
                        p.tree_children[write_child++] = node_id[child];
                }
                for (auto i = eb; i < ee; ++i)
                {
                    auto edge = p.skeleton_edges[i];
                    if (edge.real_edge != none)
                        edge.real_edge = real_id.at(edge.real_edge);
                    else if (edge.virtual_id != none)
                    {
                        if (node_id.at(edge.twin_tree_node) == index_none)
                        {
                            edge.real_edge = replacement[edge.twin_tree_node];
                            edge.virtual_id = edge.twin_tree_node = edge.twin_edge = none;
                        }
                        else
                            edge.twin_tree_node = node_id[edge.twin_tree_node];
                    }
                    p.skeleton_edges[write_edge++] = edge;
                }
                ++write_node;
            }
            p.root = node_id[new_root];
            p.tree_node_types.resize(kept);
            p.tree_node_parents.resize(kept);
            p.skeleton_node_counts.resize(kept);
            p.skeleton_offsets.resize(kept + 1u);
            p.skeleton_offsets.back() = write_edge;
            p.node_mapping_offsets.resize(kept + 1u);
            p.node_mapping_offsets.back() = write_mapping;
            p.tree_child_offsets.resize(kept + 1u);
            p.tree_child_offsets.back() = write_child;
            p.skeleton_edges.resize(write_edge);
            p.node_mapping.resize(write_mapping);
            p.tree_children.resize(write_child);
            project_graph(p, paths);
            p.validate();
        }
    }

    // Changes the caller's tree data in place, so throw it away if this throws
    inline void project_wide_query_to_source(WideSpqrPayload &p)
    {
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
        // Test hook (diagnostic build only) to force the u64 width
        if (std::getenv("BF_DIAGNOSTIC_FORCE_PROJECTION64") != nullptr)
        {
            wide_query_projection_detail::project<std::uint64_t>(p);
            return;
        }
#endif
        if (p.node_count < UINT32_MAX && p.sources.size() < UINT32_MAX &&
            p.tree_node_types.size() < UINT32_MAX)
            wide_query_projection_detail::project<std::uint32_t>(p);
        else
            wide_query_projection_detail::project<std::uint64_t>(p);
    }
}

// Read only access to the graph structure that queries use (nodes, signed edges, blocks, cut nodes).
// The data comes from the index file or from memory.
namespace spqr_partition_index::topology_view
{

    // One entry per edge at a node, a u32 neighbor plus bytes for signs and loop flags
    struct QuerySignedArc
    {
        std::uint32_t neighbor;
        std::uint8_t departure, arrival, flags;
    };

    constexpr std::uint8_t query_signed_arc_code(std::uint8_t departure, std::uint8_t arrival,
                                                 std::uint8_t flags) noexcept
    {
        return static_cast<std::uint8_t>(departure | (arrival << 1u) | (flags << 2u));
    }

    struct QuerySignedArcColumn
    {
        MappedTopologyArcColumn narrow{};
        MappedTopologyEdgeColumn narrow_edges{};
        const std::uint32_t *neighbors = nullptr;
        const std::uint8_t *codes = nullptr;
        std::uint64_t size = 0;

        QuerySignedArc at(std::uint64_t index, std::uint32_t from) const
        {
            if (index >= size)
                throw std::out_of_range("query TOPOLOGY CSR arc index");
            if (!neighbors)
                return narrow_at(index, from);
            const auto code = codes[index];
            return {neighbors[index], static_cast<std::uint8_t>(code & 1u),
                    static_cast<std::uint8_t>((code >> 1u) & 1u),
                    static_cast<std::uint8_t>(code >> 2u)};
        }

      private:
        QuerySignedArc narrow_at(std::uint64_t index, std::uint32_t from) const;
    };

    struct QueryLoopRecord
    {
        std::uint32_t node;
        std::uint8_t orientation;
    };

    // Points into the mapped index, maybe unaligned. The index must stay mapped while this is used
    struct QueryMappedGlobalNodeColumn
    {
        const std::uint8_t *data = nullptr;
        std::uint64_t size = 0;
        std::uint32_t word_bytes = 0;

        bool empty() const noexcept { return size == 0; }
        std::uint64_t at(std::uint64_t index) const
        {
            if (index >= size || !data)
                throw std::out_of_range("query TOPOLOGY mapped global node index");
            if (word_bytes == 4u)
                return word<std::uint32_t>(data + 4u * index);
            if (word_bytes == 8u)
                return word<std::uint64_t>(data + 8u * index);
            throw std::logic_error("query TOPOLOGY mapped global node width");
        }

      private:
        template <class Word> static Word word(const std::uint8_t *bytes) noexcept
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            Word value;
            std::memcpy(&value, bytes, sizeof(value));
            return value;
#else
            Word value = 0;
            for (unsigned i = 0; i < sizeof(value); ++i)
                value |= static_cast<Word>(bytes[i]) << (8u * i);
            return value;
#endif
        }
    };

    struct QueryTopologyData64;

    // Node data column. Built in memory, it has one flag byte per node and one word per cut node.
    // Read from a file, it keeps the file layout
    struct QueryTopologyNodeColumn
    {
        const void *data = nullptr;
        std::uint64_t size = 0;
        MappedColumn<TopologyCutRecord> cuts{};
        const std::uint32_t *cut_metadata = nullptr;
        std::uint32_t default_metadata = 0u;
        bool compact = false;

        bool empty() const noexcept { return size == 0; }
        std::uint32_t flags(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("query TOPOLOGY node index");
            return compact ? static_cast<const std::uint8_t *>(data)[index]
                           : static_cast<const TopologyNodeRecord *>(data)[index].flags;
        }
        TopologyNodeRecord at(std::uint64_t index) const
        {
            const auto node_flags = flags(index);
            if (!compact)
                return static_cast<const TopologyNodeRecord *>(data)[index];
            auto metadata = default_metadata;
            if ((node_flags & node_cut_flag) != 0u && default_metadata != 0u)
            {
                std::uint64_t first = 0u, last = cuts.size;
                while (first < last)
                {
                    const auto middle = first + (last - first) / 2u;
                    if (cuts.data[middle].node < index)
                        first = middle + 1u;
                    else
                        last = middle;
                }
                if (first == cuts.size || cuts.data[first].node != index || !cut_metadata)
                    throw std::runtime_error("query TOPOLOGY cut metadata missing");
                metadata = cut_metadata[first];
            }
            return {node_flags, metadata};
        }
    };

    // Input edges of one large block, read in place from the index. Only large blocks have one,
    // and the mapped index must outlive all workers
    struct QueryBorrowedBlockInput
    {
        std::uint32_t block = UINT32_MAX;
        std::uint64_t begin = 0, end = 0, preceding_borrowed = 0;
        WideSourceGraphColumnView<std::uint64_t> sources, targets;
        WideSourceGraphColumnView<std::uint8_t> orientations;
    };

    struct QueryBlockInputEdges
    {
        struct Row
        {
            TopologyEndpointRecord endpoints;
            std::uint8_t orientation;
        };
        MappedColumn<TopologyEndpointRecord> endpoints{};
        MappedColumn<std::uint8_t> orientations{};
        const QueryBorrowedBlockInput *borrowed = nullptr;
        std::uint64_t size = 0;
        WideDirectQuerySourceRows direct{};

        Row at(std::uint64_t local) const
        {
            if (local >= size)
                throw std::out_of_range("query block input edge");
            if (direct)
            {
                const auto row = direct.at(local);
                return {{row[0], row[1]}, static_cast<std::uint8_t>(row[2])};
            }
            if (!borrowed)
                return {endpoints.at(local), orientations.at(local)};
            const auto row =
                borrowed->sources.joint_row(local, borrowed->targets, borrowed->orientations);
            if (row[0] >= UINT32_MAX || row[1] >= UINT32_MAX)
                throw std::overflow_error("query block endpoint exceeds u32");
            return {{static_cast<std::uint32_t>(row[0]), static_cast<std::uint32_t>(row[1])},
                    static_cast<std::uint8_t>(row[2])};
        }

        TopologyEndpointRecord endpoint_at(std::uint64_t local) const
        {
            if (local >= size)
                throw std::out_of_range("query block input edge");
            if (direct)
            {
                const auto endpoints = direct.endpoints_at(local);
                return {endpoints[0], endpoints[1]};
            }
            if (!borrowed)
                return endpoints.at(local);
            const auto row =
                borrowed->sources.joint_row(local, borrowed->targets, borrowed->orientations);
            if (row[0] >= UINT32_MAX || row[1] >= UINT32_MAX)
                throw std::overflow_error("query block endpoint exceeds u32");
            return {static_cast<std::uint32_t>(row[0]), static_cast<std::uint32_t>(row[1])};
        }
        std::uint8_t orientation_at(std::uint64_t local) const
        {
            if (local >= size)
                throw std::out_of_range("query block input orientation");
            return borrowed ? borrowed->orientations.at(local) : orientations.at(local);
        }
    };

    QueryBlockInputEdges query_block_input_edges(const QueryTopologyData64 &,
                                                 const TopologyBlockRecord &);

    // Slow lookup by global index. Hot code should pick QueryBlockInputEdges once per block instead
    struct QueryInputEndpointColumn
    {
        MappedColumn<TopologyEndpointRecord> owning{};
        const QueryTopologyData64 *owner = nullptr;
        std::uint64_t size = 0;
        TopologyEndpointRecord at(std::uint64_t index) const;
    };
    struct QueryInputOrientationColumn
    {
        MappedColumn<std::uint8_t> owning{};
        const QueryTopologyData64 *owner = nullptr;
        std::uint64_t size = 0;
        std::uint8_t at(std::uint64_t index) const;
    };

    struct QueryExactBlockDegrees
    {
        MappedExactBlockDegrees narrow{};
        const std::uint8_t *packed = nullptr;
        const std::unordered_map<std::uint64_t, std::uint64_t> *overflow = nullptr;
        MappedColumn<std::uint64_t> loop_bits{};
        const std::unordered_map<std::uint64_t, std::int64_t> *loop_adjustments = nullptr;
        std::uint64_t size = 0;

        bool empty() const noexcept { return size == 0; }
        bool has_legacy_loop_degrees() const noexcept { return packed != nullptr; }

        std::array<std::uint64_t, 2> at(std::uint64_t index,
                                        bool legacy_snarl_loop_sign = false) const
        {
            if (index >= size)
                throw std::out_of_range("exact query block degree index");
            if (!packed)
                return narrow.at(index);
            const auto offset = 2u * index;
            auto plus = read(offset);
            auto minus = read(offset + 1u);
            if (legacy_snarl_loop_sign && index / 64u < loop_bits.size &&
                ((loop_bits.data[index / 64u] >> (index % 64u)) & 1u) != 0u)
            {
                const auto delta = loop_adjustments->at(index);
                if (delta >= 0)
                {
                    plus += static_cast<std::uint64_t>(delta);
                    minus -= static_cast<std::uint64_t>(delta);
                }
                else
                {
                    minus += static_cast<std::uint64_t>(-delta);
                    plus -= static_cast<std::uint64_t>(-delta);
                }
            }
            return {plus, minus};
        }

      private:
        std::uint64_t read(std::uint64_t offset) const
        {
            const auto value = packed[offset];
            return value == UINT8_MAX ? overflow->at(offset) : value;
        }
    };

    // In memory metadata only, not a disk header
    struct QueryTopologyLogicalHeader64
    {
        std::uint64_t flags = 0;
        std::uint64_t component_count = 0, node_count = 0, edge_count = 0;
        std::uint64_t block_count = 0, arc_count = 0;
        std::uint64_t cut_count = 0, cut_incidence_count = 0;
        std::uint64_t shard_index = UINT64_MAX;
    };

    // Reads the 64 bit columns directly, with no 32 bit copy
    // The columns must outlive this object and all workers
    class QueryMappedTopologyView64 final
    {
      public:
        static QueryMappedTopologyView64 bind_borrowed(const MappedTopologyView &);
        static QueryMappedTopologyView64 bind_owned_once(const QueryTopologyData64 &,
                                                         const LiveTopologyLogicalBinding &);
        static QueryMappedTopologyView64 bind_owned_once(const QueryTopologyData64 &,
                                                         const LiveTopologyLogicalBinding &,
                                                         const QueryMappedGlobalNodeColumn &);
        bool valid() const noexcept;
        // Copies of a view keep its id. A view built in memory gets a new id
        std::uint64_t binding_id() const noexcept
        {
            if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
                return narrow->binding_id();
            if (const auto *owned = std::get_if<OwnedBinding>(&backing_))
                return owned->binding_id;
            return 0u;
        }
        const ShardCounts &counts() const;
        const QueryTopologyLogicalHeader64 &header() const;
        std::uint64_t global_node(std::uint64_t local_node) const;
        QueryExactBlockDegrees exact_block_degrees() const;
        MappedColumn<TopologyComponentRecord> components() const;
        QueryTopologyNodeColumn nodes() const;
        MappedTopologyCsrOffsetColumn csr_offsets() const;
        MappedColumn<TopologyBlockRecord> blocks() const;
        MappedColumn<std::uint32_t> block_nodes() const;
        MappedColumn<std::uint8_t> block_node_degree_codes() const;
        QueryInputOrientationColumn block_input_orientations() const;
        QueryInputEndpointColumn block_input_endpoints() const;
        QueryBlockInputEdges block_input_edges(const TopologyBlockRecord &) const;
        MappedColumn<TopologyCutRecord> cuts() const;
        MappedColumn<TopologyCutIncidenceRecord> cut_incidences() const;
        QuerySignedArcColumn query_signed_arcs() const;

        template <class Callback> void for_each_loop(Callback callback) const
        {
            if ((header().flags & has_self_loop_incidences_flag) == 0u)
                return;
            if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
            {
                const auto edges = narrow->edges();
                for (std::uint64_t i = 0; i < edges.size; ++i)
                {
                    const auto edge = edges.at(i);
                    if (edge.source == edge.target)
                        callback(edge.source, edge.orientation);
                }
            }
            else
            {
                const auto loops = owned_loops();
                for (std::uint64_t i = 0; i < loops.size; ++i)
                {
                    const auto &loop = loops.at(i);
                    callback(loop.node, loop.orientation);
                }
            }
        }

      private:
        MappedColumn<QueryLoopRecord> owned_loops() const;
        struct OwnedBinding
        {
            const QueryTopologyData64 *data = nullptr;
            LiveTopologyLogicalBinding logical{};
            std::uint64_t binding_id = 0u;
            QueryMappedGlobalNodeColumn mapped_global_nodes{};
        };
        std::variant<std::monostate, MappedTopologyView, OwnedBinding> backing_{};
        ShardCounts counts_{};
        QueryTopologyLogicalHeader64 header_{};
    };
    static_assert(!std::is_base_of_v<MappedTopologyView, QueryMappedTopologyView64>);
    static_assert(!std::is_convertible_v<QueryMappedTopologyView64, MappedTopologyView>);
    static_assert(!std::is_constructible_v<MappedTopologyView, QueryMappedTopologyView64>);

    // Holds the block and cut node data of a big component while a query runs. Never saved.

    // Query only. Node and block ids fit in u32 here, edge ids do not.
    // CSR offsets and column positions are u64. The global CSR stores signs.
    struct QueryTopologyData64
    {
        std::uint64_t shard_index = UINT64_MAX, shard_offset = 0, shard_size = 0, flags = 0;
        std::vector<TopologyComponentRecord> components;
        // Three flag bits per node. Snarl data is stored once per cut, in cut order
        std::vector<std::uint8_t> nodes;
        std::vector<std::uint32_t> cut_node_metadata;
        std::vector<std::uint64_t> csr_offsets;
        std::vector<std::uint32_t> csr_neighbors;
        std::vector<std::uint8_t> csr_signs;
        std::vector<QueryLoopRecord> loops;
        std::vector<TopologyBlockRecord> blocks;
        std::vector<std::uint32_t> block_nodes;
        std::vector<std::uint8_t> block_node_degree_codes;
        // Two counts per block node. UINT8_MAX means look in the overflow map
        std::vector<std::uint8_t> exact_degree_counts;
        std::unordered_map<std::uint64_t, std::uint64_t> exact_degree_overflow;
        std::vector<std::uint64_t> snarl_loop_bits;
        std::unordered_map<std::uint64_t, std::int64_t> snarl_loop_adjustments;
        std::vector<std::uint8_t> block_input_orientations;
        std::vector<TopologyEndpointRecord> block_input_endpoints;
        // Can be shared with the Rust code, and read only once built
        std::shared_ptr<const std::vector<TopologyEndpointRecord>> shared_input_endpoints;
        std::vector<QueryBorrowedBlockInput> borrowed_input_edges;
        const std::vector<TopologyEndpointRecord> &owned_input_endpoints() const noexcept
        {
            return shared_input_endpoints ? *shared_input_endpoints : block_input_endpoints;
        }
        std::uint64_t input_edge_count() const noexcept
        {
            const auto borrowed = borrowed_input_edges.empty()
                                      ? 0u
                                      : borrowed_input_edges.back().preceding_borrowed +
                                            borrowed_input_edges.back().end -
                                            borrowed_input_edges.back().begin;
            return owned_input_endpoints().size() + borrowed;
        }
        std::vector<TopologyCutRecord> cuts;
        std::vector<TopologyCutIncidenceRecord> cut_incidences;
    };

    // Call only after the last snarl or ultrabubble worker has finished and freed its workspace.
    // Frees the CSR and degree arrays. Older views then fail instead of reading freed memory
    struct QueryTraversalRelease
    {
        std::uint64_t csr_bytes = 0, degree_bytes = 0;
    };
    QueryTraversalRelease release_query64_traversal_columns(QueryTopologyData64 &);

    template <class EdgeWord> struct QueryTopologyStorage;
    template <> struct QueryTopologyStorage<std::uint32_t>
    {
        using Data = TopologyViewData;
    };
    template <> struct QueryTopologyStorage<std::uint64_t>
    {
        using Data = QueryTopologyData64;
    };

}

// Holds the SPQR tree edges and skeleton arrays that queries read. Used for queries only.
// Storage for queries only. Never pass it to code that writes an index file
namespace spqr_partition_index::query64
{
    inline constexpr std::uint32_t no_id = UINT32_MAX;
    inline constexpr std::uint64_t no_edge = UINT64_MAX;

    struct SkeletonEdge
    {
        std::uint32_t source = no_id, target = no_id;
        std::uint64_t real_edge = no_edge, virtual_id = no_edge;
        std::uint32_t twin_tree_node = no_id, twin_edge_index = no_id;
    };
    static_assert(sizeof(SkeletonEdge) == 32u, "query-only edge layout");

    // only reordered S cycles need a permutation, and the rest read the stored rows
    struct MappedTreeEdges
    {
        WideSkeletonEdgeView rows;
        wide_query_projection_detail::SubdivisionEdgeRank<std::uint64_t> real_rank;
        std::vector<std::uint32_t> projected_nodes;
        std::vector<std::uint64_t> archived_starts;
        std::vector<std::pair<std::uint32_t, std::uint64_t>> removed_leaves;
        std::vector<std::uint64_t> cycle_starts;
        std::vector<std::uint32_t> cycle_order, cycle_inverse;
        std::vector<bool> cycle_reversed;
    };

    struct Tree
    {
        std::uint32_t block = no_id, root = no_id;
        std::uint64_t input_edge_count = 0, input_node_count = 0;
        bool implicit_sp_csr = false;
        std::vector<std::uint8_t> node_types;
        std::vector<std::uint32_t> node_parents, skeleton_node_counts, children, mappings;
        std::vector<std::uint64_t> child_offsets, skeleton_offsets, mapping_offsets;
        std::vector<SkeletonEdge> skeleton_edges;
        std::optional<MappedTreeEdges> mapped_edges;

        std::uint64_t skeleton_edge_count() const noexcept
        {
            return mapped_edges ? skeleton_offsets.back() : skeleton_edges.size();
        }
        SkeletonEdge edge_at(std::uint32_t node, std::uint64_t local) const;
        std::array<std::uint32_t, 2> endpoints_at(std::uint32_t node, std::uint64_t local) const;
        std::vector<std::uint64_t> skeleton_csr_ranges, skeleton_csr_offsets;
        // local skeleton edge numbers, not flat offsets
        std::vector<std::uint32_t> skeleton_csr_incidences, edge_to_tree_node;
        std::vector<std::uint32_t> traversal_preorder, traversal_postorder;
        // Set once the full DFS check passes. The tree must not change after that
        bool navigation_validated = false;
        std::vector<std::uint32_t> transient_parent_edge, transient_parent_twin_edge;
        std::vector<std::uint64_t> s_membership_offsets;
        std::vector<std::uint32_t> s_membership_nodes;
        // 2 bits per real edge, meaning absent, present, or present with both ends in an S skeleton
        std::vector<std::uint64_t> packed_edge_s;
        static std::uint64_t packed_edge_words(std::uint64_t count) noexcept
        {
            return count / 32u + (count % 32u != 0u);
        }
        bool has_packed_edge_s() const noexcept { return !packed_edge_s.empty(); }
        std::uint64_t packed_edge_state(std::uint64_t edge) const
        {
            return (packed_edge_s.at(edge / 32u) >> (2u * (edge % 32u))) & 3u;
        }
        bool valid_edge_owner_columns() const noexcept
        {
            if (has_packed_edge_s())
                return mapped_edges.has_value() && edge_to_tree_node.empty() &&
                       packed_edge_s.size() == packed_edge_words(input_edge_count);
            return edge_to_tree_node.size() == input_edge_count;
        }
        std::vector<std::uint32_t> microtree_slots, microtree_preorder, microtree_postorder;
        std::vector<std::uint8_t> microtree_roots;
    };

    [[noreturn]] inline void fail(const char *what)
    {
        throw std::invalid_argument(std::string("64-bit query SPQR tree: ") + what);
    }
    inline std::uint64_t add(std::uint64_t a, std::uint64_t b)
    {
        if (a > UINT64_MAX - b)
            throw std::overflow_error("64-bit query SPQR offset addition");
        return a + b;
    }
    inline std::uint64_t twice(std::uint64_t a)
    {
        if (a > UINT64_MAX / 2u)
            throw std::overflow_error("64-bit query SPQR incidence count");
        return 2u * a;
    }
    inline std::uint32_t count32(std::uint64_t v)
    {
        if (v > UINT32_MAX)
            throw std::overflow_error("64-bit query SPQR local count exceeds u32");
        return static_cast<std::uint32_t>(v);
    }
    inline std::uint32_t id32(std::uint64_t v)
    {
        if (v >= UINT32_MAX)
            throw std::overflow_error("64-bit query SPQR local identifier exceeds u32");
        return static_cast<std::uint32_t>(v);
    }
    inline std::uint32_t optional32(std::uint64_t v)
    {
        return v == no_edge ? no_id : id32(v);
    }
    template <class T> inline std::size_t allocation_count(std::uint64_t n, const std::vector<T> &v)
    {
        if (n > std::numeric_limits<std::size_t>::max() || n > v.max_size())
            throw std::length_error("64-bit query SPQR host allocation count");
        return static_cast<std::size_t>(n);
    }
    inline SkeletonEdge normalise(const spqr_view::SpqrSkeletonEdgeRecord &e)
    {
        return {e.source,
                e.target,
                e.real_edge == no_id ? no_edge : std::uint64_t(e.real_edge),
                e.virtual_id == no_id ? no_edge : std::uint64_t(e.virtual_id),
                e.twin_tree_node,
                e.twin_edge_index};
    }
    // a column that can be 32 bit or 64 bit, read without reinterpret_cast
    struct OffsetColumn
    {
        const std::uint32_t *narrow = nullptr;
        const std::uint64_t *wide = nullptr;
        std::uint64_t size = 0;
        std::uint64_t at(std::uint64_t i) const
        {
            if (i >= size || (!narrow && !wide) || (narrow && wide))
                throw std::out_of_range("64-bit query offset column");
            return wide ? wide[i] : narrow[i];
        }
    };
    struct EdgeColumn
    {
        const SkeletonEdge *wide = nullptr;
        spqr_view::IndexedSpqrEdgeColumn narrow{};
        std::uint64_t size = 0;
        SkeletonEdge at(std::uint64_t i) const
        {
            if (i >= size)
                throw std::out_of_range("64-bit query skeleton edge column");
            if (wide)
            {
                if (narrow.data || narrow.packed)
                    fail("mixed skeleton edge backing");
                return wide[i];
            }
            if (size != narrow.size)
                fail("narrow skeleton edge column shape");
            return normalise(narrow.at(i));
        }
    };

    inline SkeletonEdge Tree::edge_at(std::uint32_t node, std::uint64_t local) const
    {
        if (!mapped_edges)
            return skeleton_edges[skeleton_offsets[node] + local];
        const auto &mapped = *mapped_edges;
        const auto permutation = node_types[node] != 0u || mapped.cycle_starts.empty()
                                     ? no_edge
                                     : mapped.cycle_starts[node];
        const auto archived_local =
            permutation == no_edge ? local : mapped.cycle_order[permutation + local];
        const auto begin =
            mapped.archived_starts.empty() ? skeleton_offsets[node] : mapped.archived_starts[node];
        const auto raw = mapped.rows.query_edge(begin + archived_local);
        SkeletonEdge edge{static_cast<std::uint32_t>(raw.src),
                          static_cast<std::uint32_t>(raw.dst),
                          raw.real_edge,
                          raw.virtual_id,
                          static_cast<std::uint32_t>(raw.twin_tree_node),
                          static_cast<std::uint32_t>(raw.twin_edge)};
        if (permutation != no_edge)
        {
            const auto first = static_cast<std::uint32_t>(local);
            const auto second = first + 1 == skeleton_node_counts[node] ? 0 : first + 1;
            const auto reverse = mapped.cycle_reversed[permutation + local];
            edge.source = reverse ? second : first;
            edge.target = reverse ? first : second;
        }
        if (edge.real_edge != no_edge)
        {
            if (!mapped.projected_nodes.empty())
                edge.real_edge = mapped.real_rank.at(edge.real_edge);
        }
        else if (edge.virtual_id != no_edge)
        {
            if (!mapped.projected_nodes.empty())
            {
                const auto original = edge.twin_tree_node;
                edge.twin_tree_node = mapped.projected_nodes[original];
                if (edge.twin_tree_node == no_id)
                {
                    const auto found = std::lower_bound(
                        mapped.removed_leaves.begin(), mapped.removed_leaves.end(), original,
                        [](const auto &leaf, std::uint32_t n) { return leaf.first < n; });
                    if (found == mapped.removed_leaves.end() || found->first != original)
                        fail("missing projected leaf");
                    edge.real_edge = found->second;
                    edge.virtual_id = no_edge;
                    edge.twin_edge_index = no_id;
                    return edge;
                }
            }
            if (node_types[edge.twin_tree_node] == 0u && !mapped.cycle_starts.empty())
            {
                const auto twin_order = mapped.cycle_starts[edge.twin_tree_node];
                if (twin_order != no_edge)
                    edge.twin_edge_index = mapped.cycle_inverse[twin_order + edge.twin_edge_index];
            }
        }
        return edge;
    }

    inline std::array<std::uint32_t, 2> Tree::endpoints_at(std::uint32_t node,
                                                           std::uint64_t local) const
    {
        if (!mapped_edges)
        {
            const auto &edge = skeleton_edges[skeleton_offsets[node] + local];
            return {edge.source, edge.target};
        }
        const auto &mapped = *mapped_edges;
        const auto permutation = node_types[node] != 0u || mapped.cycle_starts.empty()
                                     ? no_edge
                                     : mapped.cycle_starts[node];
        if (permutation != no_edge)
        {
            const auto first = static_cast<std::uint32_t>(local);
            const auto second = first + 1 == skeleton_node_counts[node] ? 0 : first + 1;
            if (mapped.cycle_reversed[permutation + local])
                return {second, first};
            return {first, second};
        }
        const auto begin =
            mapped.archived_starts.empty() ? skeleton_offsets[node] : mapped.archived_starts[node];
        return mapped.rows.query_endpoints(begin + local);
    }

    inline void prefix(const std::vector<std::uint64_t> &p, std::uint64_t payload)
    {
        if (p.empty() || p.front() != 0u || p.back() != payload)
            fail("prefix endpoint");
        for (std::size_t i = 1; i < p.size(); ++i)
            if (p[i - 1] > p[i] || p[i] > payload)
                fail("prefix order");
    }

    // Checks a tree as loaded, before any reordering or navigation setup
    inline void validate_structure(const Tree &d)
    {
        const auto n = d.node_types.size();
        count32(n);
        count32(d.input_node_count);
        if (d.block == no_id || !n || d.root >= n || d.node_parents.size() != n ||
            d.skeleton_node_counts.size() != n || d.child_offsets.size() != n + 1u ||
            d.skeleton_offsets.size() != n + 1u || d.mapping_offsets.size() != n + 1u ||
            !d.valid_edge_owner_columns())
            fail("tree shape");
        prefix(d.child_offsets, d.children.size());
        prefix(d.skeleton_offsets, d.skeleton_edge_count());
        prefix(d.mapping_offsets, d.mappings.size());
        if (d.node_parents[d.root] != no_id)
            fail("root parent");
        for (std::size_t node = 0; node < n; ++node)
        {
            const auto p = d.node_parents[node];
            if (p != no_id && (p >= n || p == node))
                fail("parent range/self-parent");
        }
        for (auto c : d.children)
            if (c >= n)
                fail("child range");
        for (auto o : d.edge_to_tree_node)
            if (o != no_id && o >= n)
                fail("owner range");
        for (std::uint32_t node = 0; node < n; ++node)
        {
            if (d.node_types[node] > 2u)
                fail("node type");
            const auto first = d.skeleton_offsets[node], last = d.skeleton_offsets[node + 1u];
            count32(last - first); // ids [0,count) never include no_id
            const auto vertices = d.skeleton_node_counts[node];
            if (d.mapping_offsets[node + 1u] - d.mapping_offsets[node] != vertices)
                fail("mapping shape");
            for (auto i = d.mapping_offsets[node]; i < d.mapping_offsets[node + 1u]; ++i)
                if (d.mappings[i] >= d.input_node_count)
                    fail("mapping range");
            for (auto i = first; i < last; ++i)
            {
                const auto e = d.edge_at(node, i - d.skeleton_offsets[node]);
                if (e.source >= vertices || e.target >= vertices)
                    fail("skeleton endpoint");
                if (e.real_edge != no_edge)
                {
                    if (e.real_edge >= d.input_edge_count ||
                        (d.has_packed_edge_s() ? d.packed_edge_state(e.real_edge) == 0u
                                               : d.edge_to_tree_node.at(e.real_edge) != node) ||
                        e.virtual_id != no_edge || e.twin_tree_node != no_id ||
                        e.twin_edge_index != no_id)
                        fail("real edge identity/owner");
                    continue;
                }
                if (e.virtual_id == no_edge || e.twin_tree_node >= n || e.twin_edge_index == no_id)
                    fail("virtual identity");
                const auto twin = e.twin_tree_node;
                if (d.node_parents[node] != twin && d.node_parents[twin] != node)
                    fail("virtual tree adjacency");
                const auto begin = d.skeleton_offsets[twin], end = d.skeleton_offsets[twin + 1u];
                if (e.twin_edge_index >= end - begin)
                    fail("virtual local edge range");
                const auto back = d.edge_at(twin, e.twin_edge_index);
                if (back.real_edge != no_edge || back.virtual_id != e.virtual_id ||
                    back.twin_tree_node != node || back.twin_edge_index != id32(i - first))
                    fail("virtual reciprocity");
                // A virtual edge and its twin must join the same two poles (in any order), as input node ids
                const auto a = d.mappings.at(d.mapping_offsets[node] + e.source);
                const auto b = d.mappings.at(d.mapping_offsets[node] + e.target);
                const auto c = d.mappings.at(d.mapping_offsets[twin] + back.source);
                const auto f = d.mappings.at(d.mapping_offsets[twin] + back.target);
                if (!((a == c && b == f) || (a == f && b == c)))
                    fail("virtual poles");
            }
        }
    }

    // put each S cycle in standard order. Start at vertex 0, ties by sorted local edge
    // twin links are updated at once, so later S twins see the new positions
    inline void canonicalise_s_cycles(Tree &d)
    {
        if (d.implicit_sp_csr)
            return;
        std::vector<std::uint32_t> inverse, order, mapping, edge_order;
        std::vector<bool> reversed;
        std::vector<std::array<std::uint32_t, 2>> incidence;
        std::vector<SkeletonEdge> edges;
        for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
        {
            if (d.node_types[node] != 0u)
                continue;
            const auto count = d.skeleton_node_counts[node];
            const auto first = d.skeleton_offsets[node];
            if (count < 2u || d.skeleton_offsets[node + 1u] - first != count)
                fail("S cycle shape");
            inverse.assign(count, no_id);
            incidence.assign(count, {no_id, no_id});
            order.clear();
            mapping.clear();
            edges.clear();
            edge_order.clear();
            reversed.clear();
            for (std::uint32_t e = 0; e < count; ++e)
            {
                const auto endpoints = d.endpoints_at(node, e);
                const auto emit = [&](std::uint32_t v)
                {
                    auto &pair = incidence.at(v);
                    if (pair[0] == no_id)
                        pair[0] = e;
                    else if (pair[1] == no_id)
                        pair[1] = e;
                    else
                        fail("S degree");
                };
                emit(endpoints[0]);
                emit(endpoints[1]);
            }
            std::uint32_t current = 0u, previous = no_id;
            for (std::uint32_t step = 0; step < count; ++step)
            {
                if (current >= count || inverse[current] != no_id)
                    fail("S repeated vertex");
                inverse[current] = step;
                order.push_back(current);
                const auto &pair = incidence.at(current);
                if (pair[1] == no_id)
                    fail("S degree");
                auto e = pair[0];
                if (e == previous)
                    e = pair[1];
                if (e == previous || e >= count)
                    fail("S walk edge");
                const auto endpoints = d.endpoints_at(node, e);
                if (endpoints[0] != current && endpoints[1] != current)
                    fail("S incidence");
                if (d.mapped_edges)
                {
                    edge_order.push_back(e);
                    reversed.push_back(endpoints[0] != current);
                }
                else
                    edges.push_back(d.skeleton_edges[first + e]);
                previous = e;
                current = endpoints[0] == current ? endpoints[1] : endpoints[0];
            }
            if (current != 0u)
                fail("S not closed");
            const auto map_begin = d.mapping_offsets[node];
            for (auto old : order)
                mapping.push_back(d.mappings.at(map_begin + old));
            if (d.mapped_edges)
            {
                bool changed = false;
                for (std::uint32_t step = 0; step < count; ++step)
                    changed |= order[step] != step || edge_order[step] != step;
                if (!changed)
                    continue;
                auto &rows = *d.mapped_edges;
                if (rows.cycle_starts.empty())
                    rows.cycle_starts.assign(d.node_types.size(), no_edge);
                const auto offset = rows.cycle_order.size();
                rows.cycle_starts[node] = offset;
                rows.cycle_order.insert(rows.cycle_order.end(), edge_order.begin(),
                                        edge_order.end());
                rows.cycle_reversed.insert(rows.cycle_reversed.end(), reversed.begin(),
                                           reversed.end());
                rows.cycle_inverse.resize(offset + count);
                for (std::uint32_t local = 0; local < count; ++local)
                    rows.cycle_inverse[offset + edge_order[local]] = local;
                std::copy(mapping.begin(), mapping.end(), d.mappings.begin() + map_begin);
                continue;
            }
            for (auto &e : edges)
            {
                e.source = inverse.at(e.source);
                e.target = inverse.at(e.target);
            }
            std::copy(mapping.begin(), mapping.end(), d.mappings.begin() + map_begin);
            std::copy(edges.begin(), edges.end(), d.skeleton_edges.begin() + first);
            for (std::uint32_t local = 0; local < count; ++local)
            {
                const auto &e = d.skeleton_edges[first + local];
                if (e.real_edge != no_edge)
                    continue;
                auto &back = d.skeleton_edges.at(
                    add(d.skeleton_offsets.at(e.twin_tree_node), e.twin_edge_index));
                if (back.real_edge != no_edge || back.twin_tree_node != node)
                    fail("S reciprocal update");
                back.twin_edge_index = local;
            }
        }
        d.transient_parent_edge.clear();
        d.transient_parent_twin_edge.clear();
    }

    inline void build_r_csr(Tree &d)
    {
        std::uint64_t offsets = 0u, incidences = 0u;
        for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
            if (d.node_types[node] == 2u)
            {
                offsets = add(offsets, std::uint64_t(d.skeleton_node_counts[node]) + 1u);
                incidences = add(incidences,
                                 twice(d.skeleton_offsets[node + 1u] - d.skeleton_offsets[node]));
            }
        d.skeleton_csr_offsets.clear();
        d.skeleton_csr_incidences.clear();
        d.skeleton_csr_ranges.clear();
        d.skeleton_csr_offsets.reserve(allocation_count(offsets, d.skeleton_csr_offsets));
        d.skeleton_csr_incidences.reserve(allocation_count(incidences, d.skeleton_csr_incidences));
        d.skeleton_csr_ranges.reserve(d.node_types.size() + 1u);
        d.skeleton_csr_ranges.push_back(0u);
        std::vector<std::uint64_t> degree, cursor;
        for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
        {
            if (d.node_types[node] == 2u)
            {
                const auto vertices = d.skeleton_node_counts[node];
                const auto first = d.skeleton_offsets[node], last = d.skeleton_offsets[node + 1u];
                degree.assign(vertices, 0u);
                cursor.resize(vertices);
                for (auto i = first; i < last; ++i)
                {
                    const auto e = d.endpoints_at(node, i - first);
                    degree.at(e[0]) = add(degree.at(e[0]), 1u);
                    degree.at(e[1]) = add(degree.at(e[1]), 1u);
                }
                auto position = std::uint64_t(d.skeleton_csr_incidences.size());
                for (std::uint32_t v = 0; v < vertices; ++v)
                {
                    cursor[v] = position;
                    d.skeleton_csr_offsets.push_back(position);
                    position = add(position, degree[v]);
                }
                d.skeleton_csr_offsets.push_back(position);
                d.skeleton_csr_incidences.resize(
                    allocation_count(position, d.skeleton_csr_incidences));
                for (auto i = first; i < last; ++i)
                {
                    const auto e = d.endpoints_at(node, i - first);
                    const auto local = id32(i - first);
                    d.skeleton_csr_incidences.at(cursor[e[0]]++) = local;
                    d.skeleton_csr_incidences.at(cursor[e[1]]++) = local;
                }
            }
            d.skeleton_csr_ranges.push_back(d.skeleton_csr_offsets.size());
        }
        d.implicit_sp_csr = true;
    }

    inline void prepare_s_memberships(Tree &d)
    {
        std::uint64_t offset_count = 1u;
        d.s_membership_nodes.clear();
        for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
            if (d.node_types[node] == 0u)
                for (auto i = d.mapping_offsets[node]; i < d.mapping_offsets[node + 1u]; ++i)
                    offset_count = std::max(offset_count, std::uint64_t(d.mappings.at(i)) + 2u);
        d.s_membership_offsets.assign(allocation_count(offset_count, d.s_membership_offsets), 0u);
        std::vector<std::uint32_t> seen(allocation_count(offset_count - 1u, d.s_membership_nodes),
                                        no_id);
        const auto visit = [&](auto &&emit)
        {
            for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
                if (d.node_types[node] == 0u)
                    for (auto i = d.mapping_offsets[node]; i < d.mapping_offsets[node + 1u]; ++i)
                    {
                        const auto v = d.mappings.at(i);
                        if (seen.at(v) == node)
                            continue;
                        seen[v] = node;
                        emit(v, node);
                    }
        };
        visit(
            [&](std::uint32_t v, std::uint32_t)
            {
                auto &c = d.s_membership_offsets[std::uint64_t(v) + 1u];
                c = add(c, 1u);
            });
        std::uint64_t total = 0u;
        for (std::size_t v = 1; v < d.s_membership_offsets.size(); ++v)
        {
            total = add(total, d.s_membership_offsets[v]);
            d.s_membership_offsets[v] = total;
        }
        d.s_membership_nodes.resize(allocation_count(total, d.s_membership_nodes));
        std::fill(seen.begin(), seen.end(), no_id);
        visit([&](std::uint32_t v, std::uint32_t node)
              { d.s_membership_nodes.at(d.s_membership_offsets[v]++) = node; });
        for (std::size_t v = d.s_membership_offsets.size() - 1u; v; --v)
            d.s_membership_offsets[v] = d.s_membership_offsets[v - 1u];
        d.s_membership_offsets[0] = 0u;
    }

    inline std::vector<bool> owners_sharing_s(const Tree &tree)
    {
        const auto count = tree.node_types.size();
        if (tree.node_parents.size() != count)
            fail("owner S parent column");
        std::vector<bool> shares(count, false);
        // an R with a real edge never shares both poles with a neighbor S,
        // and a P shares its poles with an S only through a neighbor S
        for (std::uint32_t node = 0; node < count; ++node)
        {
            const auto parent = tree.node_parents[node];
            if (parent != no_id && parent >= count)
                fail("owner S parent range");
            const auto type = tree.node_types[node];
            if (type == 0u)
            {
                shares[node] = true;
                if (parent != no_id && tree.node_types[parent] == 1u)
                    shares[parent] = true;
            }
            else if (type == 1u && parent != no_id && tree.node_types[parent] == 0u)
            {
                shares[node] = true;
            }
        }
        return shares;
    }

    inline void prepare_navigation(Tree &d, bool memberships = true, bool microtrees = true)
    {
        d.navigation_validated = false;
        const auto n = d.node_types.size();
        if (!n || d.root >= n || d.node_parents.size() != n || d.child_offsets.size() != n + 1u ||
            d.children.size() + 1u != n || d.node_parents[d.root] != no_id ||
            d.child_offsets.front() != 0u || d.child_offsets.back() != d.children.size())
            fail("navigation tree shape");
        d.traversal_preorder.clear();
        d.traversal_postorder.clear();
        d.traversal_preorder.reserve(n);
        d.traversal_postorder.reserve(n);
        struct Frame
        {
            std::uint32_t node;
            std::uint64_t next;
        };
        std::vector<Frame> stack;
        std::vector<std::uint8_t> seen(n, 0u);
        seen.at(d.root) = 1u;
        d.traversal_preorder.push_back(d.root);
        stack.push_back({d.root, d.child_offsets.at(d.root)});
        while (!stack.empty())
        {
            auto &f = stack.back();
            const auto end = d.child_offsets.at(std::uint64_t(f.node) + 1u);
            if (f.next > end || end > d.children.size())
                fail("navigation child range");
            if (f.next != end)
            {
                const auto c = d.children.at(f.next++);
                if (c >= n || seen[c] || d.node_parents[c] != f.node)
                    fail("navigation cycle/parent");
                seen[c] = 1u;
                d.traversal_preorder.push_back(c);
                stack.push_back({c, d.child_offsets.at(c)});
            }
            else
            {
                d.traversal_postorder.push_back(f.node);
                stack.pop_back();
            }
        }
        if (d.traversal_preorder.size() != n || d.traversal_postorder.size() != n)
            fail("navigation disconnected");
        d.transient_parent_edge.assign(n, no_id);
        d.transient_parent_twin_edge.assign(n, no_id);
        for (std::uint32_t node = 0; node < n; ++node)
        {
            if (node == d.root)
                continue;
            const auto begin = d.skeleton_offsets[node], end = d.skeleton_offsets[node + 1u];
            for (auto i = begin; i < end; ++i)
            {
                const auto e = d.edge_at(node, i - d.skeleton_offsets[node]);
                if (e.real_edge == no_edge && e.twin_tree_node == d.node_parents[node])
                {
                    if (d.transient_parent_edge[node] != no_id)
                        fail("duplicate parent edge");
                    d.transient_parent_edge[node] = id32(i - begin);
                    d.transient_parent_twin_edge[node] = e.twin_edge_index;
                }
            }
            if (d.transient_parent_edge[node] == no_id)
                fail("missing parent edge");
        }
        d.navigation_validated = true;
        if (memberships)
            prepare_s_memberships(d);
        else
        {
            d.s_membership_offsets.clear();
            d.s_membership_nodes.clear();
        }
        d.microtree_slots.clear();
        d.microtree_roots.clear();
        d.microtree_preorder.clear();
        d.microtree_postorder.clear();
        if (!microtrees || std::getenv("BF_DISABLE_SPQR_MICROTREE_INDEX"))
            return;
        const bool force = std::getenv("BF_SPQR_MICROTREE_INDEX") != nullptr;
        if (!force && n < 100000u)
            return;
        d.microtree_slots.assign(n, 0u);
        d.microtree_roots.assign(n, 0u);
        std::uint64_t leaves = 0u;
        for (std::uint32_t node = 0; node < n; ++node)
        {
            if (d.node_types[node] != 1u)
                continue;
            const auto first = d.child_offsets[node], last = d.child_offsets[node + 1u];
            if (first == last || last - first > 4u)
                continue;
            bool eligible = true;
            for (auto i = first; i < last; ++i)
            {
                const auto c = d.children[i];
                if (d.node_types[c] != 0u || d.child_offsets[c] != d.child_offsets[c + 1u] ||
                    d.skeleton_node_counts[c] != 3u ||
                    d.skeleton_offsets[c + 1u] - d.skeleton_offsets[c] != 3u)
                {
                    eligible = false;
                    break;
                }
            }
            if (!eligible)
                continue;
            d.microtree_roots[node] = 1u;
            for (auto i = first; i < last; ++i)
                d.microtree_slots[d.children[i]] = no_id;
            leaves = add(leaves, last - first);
        }
        if (!leaves || (!force && leaves * 4u < n))
        {
            std::vector<std::uint32_t>().swap(d.microtree_slots);
            std::vector<std::uint8_t>().swap(d.microtree_roots);
            return;
        }
        std::uint32_t next = 0u;
        for (auto &slot : d.microtree_slots)
            if (slot != no_id)
                slot = next++;
        d.microtree_preorder.reserve(next);
        d.microtree_postorder.reserve(next);
        for (auto node : d.traversal_preorder)
            if (d.microtree_slots[node] != no_id)
                d.microtree_preorder.push_back(node);
        for (auto node : d.traversal_postorder)
            if (d.microtree_slots[node] != no_id)
                d.microtree_postorder.push_back(node);
    }

    inline void validate_csr(const Tree &d)
    {
        if (!d.implicit_sp_csr || d.skeleton_csr_ranges.size() != d.node_types.size() + 1u)
            fail("CSR ranges");
        prefix(d.skeleton_csr_ranges, d.skeleton_csr_offsets.size());
        if (!d.skeleton_csr_offsets.empty())
            prefix(d.skeleton_csr_offsets, d.skeleton_csr_incidences.size());
        else if (!d.skeleton_csr_incidences.empty())
            fail("CSR incidences without offsets");
        for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
        {
            const auto begin = d.skeleton_offsets[node], end = d.skeleton_offsets[node + 1u];
            const auto b = d.skeleton_csr_ranges[node], e = d.skeleton_csr_ranges[node + 1u];
            const auto vertices = d.skeleton_node_counts[node];
            if (d.node_types[node] <= 1u)
            {
                const bool cycle = d.node_types[node] == 0u;
                if (b != e || (cycle ? vertices < 2u || end - begin != vertices
                                     : vertices != 2u || begin == end))
                    fail("implicit SP shape");
                for (auto i = begin; i < end; ++i)
                {
                    const auto edge = d.endpoints_at(node, i - begin);
                    const auto a = cycle ? i - begin : 0u, bp = cycle ? (a + 1u) % vertices : 1u;
                    if (!((edge[0] == a && edge[1] == bp) || (edge[0] == bp && edge[1] == a)))
                        fail("implicit SP endpoints");
                }
                continue;
            }
            if (e - b != std::uint64_t(vertices) + 1u)
                fail("R CSR offset shape");
            const auto first = d.skeleton_csr_offsets.at(b),
                       last = d.skeleton_csr_offsets.at(e - 1u);
            if (last - first != twice(end - begin))
                fail("R CSR incidence count");
            std::vector<std::uint8_t> seen(
                allocation_count(end - begin, std::vector<std::uint8_t>{}), 0u);
            for (std::uint32_t v = 0; v < vertices; ++v)
            {
                const auto ib = d.skeleton_csr_offsets.at(b + v),
                           ie = d.skeleton_csr_offsets.at(b + std::uint64_t(v) + 1u);
                std::uint32_t previous = 0u;
                bool have = false;
                for (auto i = ib; i < ie; ++i)
                {
                    const auto local = d.skeleton_csr_incidences.at(i);
                    if (local >= end - begin || (have && local < previous))
                        fail("R CSR ordinal/order");
                    previous = local;
                    have = true;
                    const auto edge = d.endpoints_at(node, local);
                    if (edge[0] != v && edge[1] != v)
                        fail("R CSR endpoint");
                    auto &mark = seen.at(local);
                    if (edge[0] == edge[1])
                    {
                        if (++mark > 2u)
                            fail("R CSR loop multiplicity");
                    }
                    else
                    {
                        const std::uint8_t bit = edge[0] == v ? 1u : 2u;
                        if (mark & bit)
                            fail("R CSR repeated endpoint");
                        mark |= bit;
                    }
                }
            }
            for (std::uint64_t local = 0; local < seen.size(); ++local)
            {
                const auto edge = d.endpoints_at(node, local);
                if (seen[local] != (edge[0] == edge[1] ? 2u : 3u))
                    fail("R CSR missing incidence");
            }
        }
    }

    namespace make_tree_detail
    {
        // If the tree data is moved in, each column is freed right after its last use
        template <class Column> inline void release(Column &c, std::true_type)
        {
            Column().swap(c);
        }
        template <class Column> inline void release(Column &, std::false_type) {}
        template <class Column> inline void take(Column &to, Column &from, std::true_type)
        {
            to = std::move(from);
            Column().swap(from);
        }
        template <class Column> inline void take(Column &to, const Column &from, std::false_type)
        {
            to = from;
        }
    }
    inline void finish_tree(Tree &d, bool memberships, bool microtrees, bool packed_edge_s = false)
    {
        if (packed_edge_s && !d.mapped_edges)
            fail("owner S requires a mapped tree");
        // check prefixes before any loop that uses bounds read from the file
        if (d.skeleton_offsets.size() != d.node_types.size() + 1u)
            fail("skeleton prefix shape");
        prefix(d.skeleton_offsets, d.skeleton_edge_count());
        const auto collect_real_owners = [&](auto bind_owner)
        {
            for (std::uint32_t node = 0; node < d.node_types.size(); ++node)
            {
                const auto register_edge = bind_owner(node);
                for (auto i = d.skeleton_offsets[node]; i < d.skeleton_offsets[node + 1u]; ++i)
                {
                    const auto real = d.mapped_edges && d.mapped_edges->projected_nodes.empty()
                                          ? d.mapped_edges->rows.real_edge(i)
                                          : d.edge_at(node, i - d.skeleton_offsets[node]).real_edge;
                    if (real != no_edge)
                        register_edge(real);
                }
            }
        };
        if (packed_edge_s && d.input_edge_count)
        {
            const auto shares = owners_sharing_s(d);
            d.packed_edge_s.assign(
                allocation_count(Tree::packed_edge_words(d.input_edge_count), d.packed_edge_s), 0u);
            collect_real_owners(
                [&](std::uint32_t node)
                {
                    const std::uint64_t state = shares[node] ? 2u : 1u;
                    return [&, state](std::uint64_t real)
                    {
                        if (real >= d.input_edge_count)
                            fail("real edge owner range");
                        auto &word = d.packed_edge_s[real / 32u];
                        const auto shift = 2u * (real % 32u);
                        if ((word >> shift) & 3u)
                            fail("duplicate real owner");
                        word |= state << shift;
                    };
                });
        }
        else
        {
            d.edge_to_tree_node.assign(allocation_count(d.input_edge_count, d.edge_to_tree_node),
                                       no_id);
            collect_real_owners(
                [&](std::uint32_t node)
                {
                    return [&, node](std::uint64_t real)
                    {
                        auto &owner = d.edge_to_tree_node.at(real);
                        if (owner != no_id)
                            fail("duplicate real owner");
                        owner = node;
                    };
                });
        }
        // mapped trees were already checked by validate_payload
        if (!d.mapped_edges)
            validate_structure(d);
        canonicalise_s_cycles(d);
        validate_structure(d);
        build_r_csr(d);
        validate_csr(d);
        prepare_navigation(d, memberships, microtrees);
    }

    template <class Payload> inline Tree take_tree_columns(Payload &payload, std::uint32_t block)
    {
        using consume = std::integral_constant<bool, !std::is_const_v<Payload>>;
        using make_tree_detail::release;
        using make_tree_detail::take;
        // The caller must convert the input edges first. Nothing is rebuilt here
        count32(payload.node_count);
        count32(payload.tree_node_types.size());
        if (block == no_id)
            fail("invalid block");
        Tree d;
        d.block = block;
        d.root = id32(payload.root);
        d.input_edge_count = payload.sources.size();
        d.input_node_count = payload.node_count;
        release(payload.sources, consume{});
        release(payload.targets, consume{});
        release(payload.orientations, consume{});
        take(d.node_types, payload.tree_node_types, consume{});
        const auto copy = [](auto &to, const auto &from, auto convert)
        {
            to.reserve(from.size());
            for (auto v : from)
                to.push_back(convert(v));
        };
        copy(d.node_parents, payload.tree_node_parents, optional32);
        release(payload.tree_node_parents, consume{});
        take(d.child_offsets, payload.tree_child_offsets, consume{});
        copy(d.children, payload.tree_children, id32);
        release(payload.tree_children, consume{});
        take(d.skeleton_offsets, payload.skeleton_offsets, consume{});
        copy(d.skeleton_node_counts, payload.skeleton_node_counts, count32);
        release(payload.skeleton_node_counts, consume{});
        take(d.mapping_offsets, payload.node_mapping_offsets, consume{});
        if constexpr (std::is_same_v<std::remove_cv_t<decltype(payload.node_mapping)>,
                                     decltype(d.mappings)>)
        {
            // The mapped decoder already checked this 32 bit column
            take(d.mappings, payload.node_mapping, consume{});
        }
        else
        {
            copy(d.mappings, payload.node_mapping, id32);
            release(payload.node_mapping, consume{});
        }
        return d;
    }

    template <class Payload>
    inline Tree make_tree_impl(Payload &payload, std::uint32_t block, bool memberships,
                               bool microtrees)
    {
        using consume = std::integral_constant<bool, !std::is_const_v<Payload>>;
        payload.validate();
        auto d = take_tree_columns(payload, block);
        d.skeleton_edges.reserve(payload.skeleton_edges.size());
        for (const auto &e : payload.skeleton_edges)
            d.skeleton_edges.push_back({id32(e.src), id32(e.dst), e.real_edge, e.virtual_id,
                                        optional32(e.twin_tree_node), optional32(e.twin_edge)});
        make_tree_detail::release(payload.skeleton_edges, consume{});
        finish_tree(d, memberships, microtrees);
        return d;
    }
    inline Tree make_tree(const WideSpqrPayload &payload, std::uint32_t block,
                          bool memberships = true, bool microtrees = true)
    {
        return make_tree_impl(payload, block, memberships, microtrees);
    }
    // Moves the data out of payload, which stays valid but empty
    inline Tree make_tree(WideSpqrPayload &&payload, std::uint32_t block, bool memberships = true,
                          bool microtrees = true)
    {
        return make_tree_impl(payload, block, memberships, microtrees);
    }

    // SPQR tree used only by queries. It shares the main tree data
    // and keeps small private buffers for S and P nodes
    class CompactTree
    {
        using Plan = std::shared_ptr<SpCompressLogicalPlan64>;
        struct ReaderDelete
        {
            void operator()(SpCompressLogicalReader64 *p) const
            {
                sp_compress_logical_reader_free_ffi_u64(p);
            }
        };
        struct NativeDelete
        {
            void operator()(SpCompressNativeRigidReader64 *p) const
            {
                sp_compress_native_rigid_reader_free_ffi_u64(p);
            }
        };

      public:
        struct Storage
        {
            Plan plan;
            const std::uint32_t *parents = nullptr;
            std::uint32_t tree_nodes = 0, node = no_id;
            std::uint8_t kind = 255;
            std::unique_ptr<SpCompressLogicalReader64, ReaderDelete> reader;
            std::unique_ptr<SpCompressNativeRigidReader64, NativeDelete> native;
            SpCompressNativeRigidView64 rigid{};
            SpCompressLogicalSkeletonView64 logical{};
            std::array<std::uint32_t, 3> leaf_mapping{};
            std::array<SpCompressLogicalSkeletonEdge64, 3> leaf_edges{};
            mutable std::once_flag csr_once;
            mutable std::vector<std::uint64_t> offsets;
            mutable std::vector<std::uint32_t> incidences_flat;

            std::uint32_t node_count() const
            {
                return native ? rigid.node_count : logical.node_count;
            }
            std::uint32_t edge_count() const
            {
                return native ? rigid.edge_count : logical.edges_len;
            }
            spqr_view::BorrowedSpqrSpan<std::uint32_t> mapping() const
            {
                return native ? spqr_view::BorrowedSpqrSpan<std::uint32_t>{rigid.mapping_ptr,
                                                                           rigid.node_count}
                              : spqr_view::BorrowedSpqrSpan<std::uint32_t>{logical.mapping_ptr,
                                                                           logical.mapping_len};
            }
            SkeletonEdge edge(std::uint32_t index) const
            {
                if (index >= edge_count())
                    fail("compact64 local edge range");
                if (native)
                {
                    SpCompressNativeRigidEdge64 e{};
                    if (!sp_compress_native_rigid_reader_edge_ffi_u64(native.get(), index, &e))
                        fail("compact64 native R recipe");
                    return {e.source,     e.target,         e.real_edge,
                            e.virtual_id, e.twin_tree_node, e.twin_edge_index};
                }
                const auto &e = logical.edges_ptr[index];
                std::uint64_t virtual_id = no_edge;
                if (e.neighbor_tree_node != no_id)
                {
                    if (e.neighbor_tree_node >= tree_nodes || e.neighbor_edge_index == no_id ||
                        e.real_edge != no_edge)
                        fail("compact64 virtual incidence");
                    if (parents[node] == e.neighbor_tree_node)
                        virtual_id = node;
                    else if (parents[e.neighbor_tree_node] == node)
                        virtual_id = e.neighbor_tree_node;
                    else
                        fail("compact64 non-tree incidence");
                }
                else if (e.real_edge == no_edge)
                    fail("compact64 absent edge identity");
                return {e.source,
                        e.target,
                        e.real_edge,
                        virtual_id,
                        e.neighbor_tree_node,
                        e.neighbor_edge_index};
            }
            void fill(std::uint32_t id, std::uint8_t type,
                      const SpCompressLeafRecipe64 *leaf = nullptr)
            {
                if (node != id && logical.edges_len >= 65536u)
                    reader.reset();
                node = id;
                kind = type;
                if (leaf)
                {
                    leaf_mapping = {leaf->pole_a, leaf->middle, leaf->pole_b};
                    leaf_edges = {
                        SpCompressLogicalSkeletonEdge64{0, 1, leaf->first, no_id, no_id},
                        SpCompressLogicalSkeletonEdge64{1, 2, leaf->second, no_id, no_id},
                        SpCompressLogicalSkeletonEdge64{0, 2, no_edge, leaf->neighbor, leaf->twin}};
                    logical = {3, leaf_mapping.data(), 3, leaf_edges.data(), 3, 1};
                    return;
                }
                if (type == 2u)
                {
                    native.reset(sp_compress_native_rigid_reader_create_ffi_u64(plan.get(), node));
                    if (!native)
                        fail("compact64 residual R cannot bind natively");
                    rigid = sp_compress_native_rigid_reader_view_ffi_u64(native.get());
                    if (!rigid.mapping_ptr || !rigid.node_count || !rigid.edge_count)
                        fail("compact64 native R shape");
                    return;
                }
                if (!reader)
                    reader.reset(sp_compress_logical_reader_create_ffi_u64());
                if (!reader)
                    fail("compact64 scratch allocation");
                logical =
                    sp_compress_logical_reader_skeleton_ffi_u64(plan.get(), reader.get(), node);
                if (!logical.mapping_ptr || !logical.edges_ptr || !logical.node_count ||
                    !logical.edges_len || logical.mapping_len != logical.node_count)
                    fail("compact64 logical skeleton shape");
            }
            bool cyclic_order() const { return kind == 0u && logical.cyclic_order != 0; }
            spqr_view::SpqrIncidenceView incidences(std::uint32_t vertex) const
            {
                if (vertex >= node_count())
                    fail("compact64 incidence vertex");
                if (kind == 1u)
                    return spqr_view::SpqrIncidenceView::parallel(edge_count());
                if (cyclic_order())
                {
                    const auto previous = vertex == 0u ? node_count() - 1u : vertex - 1u;
                    return spqr_view::SpqrIncidenceView::cycle(std::min(previous, vertex),
                                                               std::max(previous, vertex));
                }
                std::call_once(
                    csr_once,
                    [this]
                    {
                        offsets.assign(allocation_count(std::uint64_t(node_count()) + 1u, offsets),
                                       0u);
                        for (std::uint64_t i = 0; i < edge_count(); ++i)
                        {
                            const auto e = edge(count32(i));
                            if (e.source >= node_count() || e.target >= node_count())
                                fail("compact64 CSR endpoint");
                            ++offsets[e.source + 1u];
                            ++offsets[e.target + 1u];
                        }
                        for (std::uint64_t i = 1; i < offsets.size(); ++i)
                            offsets[i] = add(offsets[i], offsets[i - 1u]);
                        if (offsets.back() != twice(edge_count()))
                            fail("compact64 CSR incidence total");
                        incidences_flat.resize(allocation_count(offsets.back(), incidences_flat));
                        // Use the prefix sums as write positions, then shift them back
                        // No extra array is needed, and counts above 2^32 work
                        for (std::uint64_t i = 0; i < edge_count(); ++i)
                        {
                            const auto e = edge(count32(i));
                            incidences_flat.at(offsets[e.source]++) = count32(i);
                            incidences_flat.at(offsets[e.target]++) = count32(i);
                        }
                        for (std::uint64_t i = node_count(); i > 0; --i)
                            offsets[i] = offsets[i - 1u];
                        offsets[0] = 0u;
                    });
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{
                    incidences_flat.data() + offsets[vertex],
                    offsets[vertex + 1u] - offsets[vertex]};
            }
        };

      private:
        struct Cache
        {
            std::mutex mutex;
            std::unordered_map<std::uint32_t, std::shared_ptr<Storage>> rigid;
            std::array<std::shared_ptr<Storage>, 2> large_series;
            std::once_flag owner_once;
            std::vector<std::uint32_t> owners;
        };
        Plan plan_;
        std::shared_ptr<Cache> cache_;
        SpCompressLogicalPlanView view_{};
        SpCompressLogicalIndexes64 indexes_{};
        std::uint32_t block_ = no_id;
        std::uint64_t nodes_ = 0, edges_ = 0;
        mutable std::array<std::shared_ptr<Storage>, 2> slots_;
        std::shared_ptr<Storage> fresh() const
        {
            auto s = std::make_shared<Storage>();
            s->plan = plan_;
            s->parents = view_.node_parents_ptr;
            s->tree_nodes = view_.node_count;
            return s;
        }
        std::shared_ptr<Storage> scratch() const
        {
            for (auto &s : slots_)
                if (s && s.use_count() == 1 && s->offsets.empty())
                    return s;
            for (auto &s : slots_)
                if (!s)
                {
                    s = fresh();
                    return s;
                }
            // Views still in use keep their storage, so never overwrite them
            slots_[0] = std::move(slots_[1]);
            slots_[1] = fresh();
            return slots_[1];
        }

      public:
        CompactTree() = default;
        static CompactTree bind_handle(
            std::uint32_t block, std::uint64_t nodes, std::uint64_t edges, SpCompressHandle *handle,
            std::shared_ptr<const topology_view::TopologyEndpointRecord> shared_endpoints = {})
        {
            CompactTree result;
            result.block_ = block;
            result.nodes_ = nodes;
            result.edges_ = edges;
            if (shared_endpoints)
            {
                using Record = topology_view::TopologyEndpointRecord;
                using FfiRecord = SpCompressInputEndpoint64;
                static_assert(std::is_standard_layout_v<Record> &&
                              sizeof(Record) == sizeof(FfiRecord) &&
                              alignof(Record) == alignof(FfiRecord) &&
                              offsetof(Record, source) == offsetof(FfiRecord, source) &&
                              offsetof(Record, target) == offsetof(FfiRecord, target));
                const auto *rows = reinterpret_cast<const FfiRecord *>(shared_endpoints.get());
                auto *plan =
                    sp_compress_handle_into_borrowed_logical_plan_ffi_u64(handle, rows, edges);
                result.plan_ =
                    Plan(plan, [owner = std::move(shared_endpoints)](SpCompressLogicalPlan64 *value)
                         { sp_compress_logical_plan_free_u64(value); });
            }
            else
            {
                result.plan_ = Plan(sp_compress_handle_into_logical_plan_ffi_u64(handle),
                                    sp_compress_logical_plan_free_u64);
            }
            if (!result.plan_ || block == no_id)
                fail("compact64 plan binding");
            std::uint64_t actual_nodes = 0, actual_edges = 0;
            if (!sp_compress_logical_plan_input_counts_ffi_u64(result.plan_.get(), &actual_nodes,
                                                               &actual_edges) ||
                actual_nodes != nodes || actual_edges != edges)
                fail("compact64 source count binding");
            result.view_ = sp_compress_logical_plan_get_view_u64(result.plan_.get());
            const auto &v = result.view_;
            if (!v.node_count || v.node_count == no_id || v.root >= v.node_count ||
                !v.node_types_ptr || !v.node_parents_ptr || !v.child_offsets_ptr ||
                v.node_types_len != v.node_count || v.node_parents_len != v.node_count ||
                v.child_offsets_len != v.node_count + 1u || v.children_len != v.node_count - 1u ||
                v.node_parents_ptr[v.root] != no_id || v.child_offsets_ptr[0] != 0u ||
                v.child_offsets_ptr[v.node_count] != v.children_len)
                fail("compact64 logical scheduling shape");
            if (!sp_compress_logical_plan_prepare_readers_ffi_u64(result.plan_.get()))
                fail("compact64 reciprocal preparation");
            result.indexes_ = sp_compress_logical_plan_indexes_ffi_u64(result.plan_.get());
            if (result.indexes_.parent_len != v.node_count || !result.indexes_.parent_edges_ptr ||
                !result.indexes_.parent_twin_edges_ptr || result.indexes_.edge_in_s_len != edges)
                fail("compact64 prepared indexes");
            result.cache_ = std::make_shared<Cache>();
            return result;
        }
        bool valid() const noexcept { return bool(plan_); }
        std::uint32_t block() const { return block_; }
        std::uint32_t root() const { return view_.root; }
        std::uint32_t tree_node_count() const { return view_.node_count; }
        std::uint64_t input_edge_count() const { return edges_; }
        std::uint64_t input_node_count() const { return nodes_; }
        // Lower bound, because shared control blocks and reader caches are not counted
        std::uint64_t retained_heap_lower_bound() const
        {
            return sizeof(CompactTree) + sizeof(Cache) +
                   sp_compress_logical_plan_heap_bytes_u64(plan_.get());
        }
        std::uint64_t real_incidences() const { return indexes_.real_incidences; }
        std::uint8_t node_type(std::uint32_t n) const
        {
            if (n >= view_.node_count)
                fail("compact64 node type");
            return view_.node_types_ptr[n];
        }
        auto node_types() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint8_t>{view_.node_types_ptr,
                                                             view_.node_types_len};
        }
        auto node_parents() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{view_.node_parents_ptr,
                                                              view_.node_parents_len};
        }
        auto child_offsets() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{view_.child_offsets_ptr,
                                                              view_.child_offsets_len};
        }
        auto children_flat() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{view_.children_ptr,
                                                              view_.children_len};
        }
        auto parent_edges() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{indexes_.parent_edges_ptr,
                                                              indexes_.parent_len};
        }
        auto parent_twin_edges() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint32_t>{indexes_.parent_twin_edges_ptr,
                                                              indexes_.parent_len};
        }
        auto real_edge_s_memberships() const
        {
            return spqr_view::BorrowedSpqrSpan<std::uint8_t>{indexes_.edge_in_s_ptr,
                                                             indexes_.edge_in_s_len};
        }
        CompactTree make_reader() const
        {
            auto r = *this;
            r.slots_ = {};
            return r;
        }
        bool leaf_triangle(std::uint32_t n, std::array<std::uint64_t, 7> &out) const
        {
            SpCompressLeafRecipe64 r{};
            if (!sp_compress_logical_plan_leaf_recipe_ffi_u64(plan_.get(), n, &r))
                return false;
            out = {r.pole_a, r.middle, r.pole_b, r.first, r.second, r.neighbor, r.twin};
            return true;
        }
        bool leaf_recipe(std::uint32_t n, SpCompressLeafRecipe64 &out) const
        {
            return sp_compress_logical_plan_leaf_recipe_ffi_u64(plan_.get(), n, &out);
        }
        std::uint32_t edge_owner(std::uint64_t edge) const
        {
            if (edge >= edges_)
                fail("compact64 owner edge range");
            std::call_once(
                cache_->owner_once,
                [this]
                {
                    cache_->owners.assign(allocation_count(edges_, cache_->owners), no_id);
                    auto reader = make_reader();
                    for (std::uint32_t n = 0; n < tree_node_count(); ++n)
                    {
                        auto s = reader.skeleton(n);
                        for (std::uint64_t i = 0; i < s->edge_count(); ++i)
                        {
                            const auto e = s->edge(count32(i));
                            if (e.real_edge == no_edge)
                                continue;
                            if (e.real_edge >= edges_ || cache_->owners[e.real_edge] != no_id)
                                fail("compact64 real edge ownership");
                            cache_->owners[e.real_edge] = n;
                        }
                    }
                });
            return cache_->owners.at(edge);
        }
        std::array<std::uint32_t, 2> parallel_poles(std::uint32_t n) const
        {
            std::array<std::uint32_t, 2> out{};
            if (!sp_compress_logical_plan_parallel_poles_ffi_u64(plan_.get(), n, out.data()))
                fail("compact64 P poles");
            return out;
        }
        // R skeletons already handed out stay valid until they are destroyed
        void release_cached_rigid(std::uint32_t node) const
        {
            std::lock_guard<std::mutex> lock(cache_->mutex);
            cache_->rigid.erase(node);
        }
        std::shared_ptr<Storage> skeleton(std::uint32_t node) const
        {
            const auto type = node_type(node);
            if (type == 2u)
            {
                std::lock_guard<std::mutex> lock(cache_->mutex);
                auto &item = cache_->rigid[node];
                if (!item)
                {
                    auto complete = fresh();
                    complete->fill(node, type);
                    item = std::move(complete);
                }
                return item;
            }
            SpCompressLeafRecipe64 leaf{};
            if (type == 0u &&
                sp_compress_logical_plan_leaf_recipe_ffi_u64(plan_.get(), node, &leaf))
            {
                auto s = scratch();
                s->fill(node, type, &leaf);
                return s;
            }
            // Lock only for S nodes, so two threads never build the same big S node
            if (type == 0u)
            {
                std::lock_guard<std::mutex> lock(cache_->mutex);
                for (const auto &s : cache_->large_series)
                    if (s && s->node == node)
                        return s;
                auto s = scratch();
                s->fill(node, type);
                if (s->edge_count() >= 65536u)
                {
                    cache_->large_series[0] = std::move(cache_->large_series[1]);
                    cache_->large_series[1] = s;
                }
                return s;
            }
            auto s = scratch();
            s->fill(node, type);
            return s;
        }
    };
    inline std::uint64_t retained_tree_heap_bytes(const Tree &d)
    {
        const auto bytes = [](const auto &v) {
            return std::uint64_t(v.capacity()) *
                   sizeof(typename std::decay_t<decltype(v)>::value_type);
        };
        return sizeof(Tree) + bytes(d.node_types) + bytes(d.node_parents) +
               bytes(d.skeleton_node_counts) + bytes(d.children) + bytes(d.mappings) +
               bytes(d.child_offsets) + bytes(d.skeleton_offsets) + bytes(d.mapping_offsets) +
               bytes(d.skeleton_edges) + bytes(d.skeleton_csr_ranges) +
               bytes(d.skeleton_csr_offsets) + bytes(d.skeleton_csr_incidences) +
               bytes(d.edge_to_tree_node) + bytes(d.traversal_preorder) +
               bytes(d.traversal_postorder) + bytes(d.transient_parent_edge) +
               bytes(d.transient_parent_twin_edge) + bytes(d.s_membership_offsets) +
               bytes(d.s_membership_nodes) + bytes(d.packed_edge_s) + bytes(d.microtree_slots) +
               bytes(d.microtree_preorder) + bytes(d.microtree_postorder) +
               bytes(d.microtree_roots);
    }

    // For small blocks only. Builds a full Tree only if it uses fewer bytes than the compact one
    inline std::optional<Tree> develop_small_if_cheaper(const CompactTree &owner,
                                                        std::uint64_t edge_limit = 256u)
    {
        if (!owner.valid() || owner.input_edge_count() > edge_limit)
            return std::nullopt;
        Tree d;
        d.block = owner.block();
        d.root = owner.root();
        d.input_edge_count = owner.input_edge_count();
        d.input_node_count = owner.input_node_count();
        const auto n = owner.tree_node_count();
        auto reader = owner.make_reader();
        d.node_types.reserve(n);
        d.node_parents.reserve(n);
        d.skeleton_node_counts.reserve(n);
        d.child_offsets.reserve(std::uint64_t(n) + 1u);
        d.children.reserve(n - 1u);
        d.skeleton_offsets.reserve(std::uint64_t(n) + 1u);
        d.mapping_offsets.reserve(std::uint64_t(n) + 1u);
        for (auto v : owner.node_parents())
            d.node_parents.push_back(v);
        for (auto v : owner.child_offsets())
            d.child_offsets.push_back(v);
        for (auto v : owner.children_flat())
            d.children.push_back(v);
        d.skeleton_offsets.push_back(0);
        d.mapping_offsets.push_back(0);
        for (std::uint32_t node = 0; node < n; ++node)
        {
            auto skeleton = reader.skeleton(node);
            d.node_types.push_back(owner.node_type(node));
            d.skeleton_node_counts.push_back(skeleton->node_count());
            d.skeleton_offsets.push_back(add(d.skeleton_offsets.back(), skeleton->edge_count()));
            d.mapping_offsets.push_back(add(d.mapping_offsets.back(), skeleton->node_count()));
        }
        d.skeleton_edges.reserve(allocation_count(d.skeleton_offsets.back(), d.skeleton_edges));
        d.mappings.reserve(allocation_count(d.mapping_offsets.back(), d.mappings));
        d.edge_to_tree_node.assign(allocation_count(d.input_edge_count, d.edge_to_tree_node),
                                   no_id);
        for (std::uint32_t node = 0; node < n; ++node)
        {
            auto skeleton = reader.skeleton(node);
            for (auto vertex : skeleton->mapping())
                d.mappings.push_back(vertex);
            for (std::uint32_t i = 0; i < skeleton->edge_count(); ++i)
            {
                auto e = skeleton->edge(i);
                d.skeleton_edges.push_back(e);
                if (e.real_edge != no_edge)
                {
                    auto &assigned = d.edge_to_tree_node.at(e.real_edge);
                    if (assigned != no_id)
                        fail("small compact64 duplicate real edge");
                    assigned = node;
                }
            }
        }
        validate_structure(d);
        canonicalise_s_cycles(d);
        validate_structure(d);
        build_r_csr(d);
        validate_csr(d);
        prepare_navigation(d);
        if (retained_tree_heap_bytes(d) >= owner.retained_heap_lower_bound())
            return std::nullopt;
        return d;
    }
    static_assert(sizeof(SpCompressLogicalSkeletonEdge64) == 24u, "logical 64-bit-edge ABI");
    static_assert(sizeof(SpCompressNativeRigidEdge64) == sizeof(SkeletonEdge),
                  "native 64-bit-edge ABI");

    // Tree reader used only by queries. A 32 bit tree is widened to 64 bit one value at a time
    template <class T> inline spqr_view::BorrowedSpqrSpan<T> span(const std::vector<T> &v)
    {
        return {v.empty() ? nullptr : v.data(), std::uint64_t(v.size())};
    }
    // offsets are counts, not ids, so UINT32_MAX widens to 4294967295, not no_edge
    class OffsetSpan
    {
      public:
        OffsetSpan() = default;
        explicit OffsetSpan(spqr_view::BorrowedSpqrSpan<std::uint32_t> s) : narrow_(s) {}
        explicit OffsetSpan(spqr_view::BorrowedSpqrSpan<std::uint64_t> s) : wide_(s) {}
        std::uint64_t size() const noexcept { return wide_.data() ? wide_.size() : narrow_.size(); }
        bool empty() const noexcept { return size() == 0u; }
        std::uint64_t at(std::uint64_t i) const
        {
            return wide_.data() ? wide_.at(i) : std::uint64_t(narrow_.at(i));
        }
        OffsetSpan subspan(std::uint64_t first, std::uint64_t last) const
        {
            return wide_.data() ? OffsetSpan(wide_.subspan(first, last))
                                : OffsetSpan(narrow_.subspan(first, last));
        }
        const std::uint32_t *narrow_data() const noexcept { return narrow_.data(); }
        const std::uint64_t *wide_data() const noexcept { return wide_.data(); }
        struct Iterator
        {
            const OffsetSpan *view;
            std::uint64_t index;
            std::uint64_t operator*() const { return view->at(index); }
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
        spqr_view::BorrowedSpqrSpan<std::uint32_t> narrow_{};
        spqr_view::BorrowedSpqrSpan<std::uint64_t> wide_{};
    };
    class EdgeSpan
    {
      public:
        EdgeSpan() = default;
        explicit EdgeSpan(spqr_view::BorrowedSpqrSpan<spqr_view::SpqrSkeletonEdgeRecord> s)
            : narrow_(s)
        {
        }
        explicit EdgeSpan(spqr_view::BorrowedSpqrSpan<SkeletonEdge> s) : wide_(s) {}
        explicit EdgeSpan(std::shared_ptr<const CompactTree::Storage> s)
            : compact_(std::move(s)), slice_size_(compact_->edge_count())
        {
        }
        EdgeSpan(const Tree &tree, std::uint32_t node, std::uint64_t count)
            : mapped_(&tree), mapped_node_(node), slice_size_(count)
        {
        }
        std::uint64_t size() const noexcept
        {
            if (mapped_ || compact_)
                return slice_size_;
            return wide_.data() ? wide_.size() : narrow_.size();
        }
        bool empty() const noexcept { return size() == 0; }
        SkeletonEdge at(std::uint64_t i) const
        {
            if (mapped_ || compact_)
            {
                if (i >= slice_size_)
                    fail("logical edge span range");
                const auto index = slice_offset_ + i;
                if (mapped_)
                    return mapped_->edge_at(mapped_node_, index);
                return compact_->edge(count32(index));
            }
            return wide_.data() ? wide_.at(i) : normalise(narrow_.at(i));
        }
        EdgeSpan subspan(std::uint64_t first, std::uint64_t last) const
        {
            if (mapped_ || compact_)
            {
                if (first > last || last > slice_size_)
                    fail("logical edge subspan range");
                auto result = *this;
                result.slice_offset_ += first;
                result.slice_size_ = last - first;
                return result;
            }
            return wide_.data() ? EdgeSpan(wide_.subspan(first, last))
                                : EdgeSpan(narrow_.subspan(first, last));
        }
        struct Iterator
        {
            const EdgeSpan *view;
            std::uint64_t index;
            SkeletonEdge operator*() const { return view->at(index); }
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
        spqr_view::BorrowedSpqrSpan<spqr_view::SpqrSkeletonEdgeRecord> narrow_{};
        spqr_view::BorrowedSpqrSpan<SkeletonEdge> wide_{};
        std::shared_ptr<const CompactTree::Storage> compact_;
        const Tree *mapped_ = nullptr;
        std::uint32_t mapped_node_ = no_id;
        std::uint64_t slice_offset_ = 0, slice_size_ = 0;
    };
    class SkeletonReader;
    class TreeReader
    {
      public:
        using TreeArc = spqr_view::BorrowedSpqrTree::TreeArc;
        TreeReader() = default;
        // The tree must already be built. Keep it alive and unchanged while this reader uses it
        static TreeReader bind_owned(const Tree &d)
        {
            if (d.block == no_id || d.node_types.empty() || d.root >= d.node_types.size() ||
                d.node_parents.size() != d.node_types.size() ||
                d.skeleton_node_counts.size() != d.node_types.size() ||
                d.child_offsets.size() != d.node_types.size() + 1u ||
                d.skeleton_offsets.size() != d.node_types.size() + 1u ||
                d.mapping_offsets.size() != d.node_types.size() + 1u ||
                d.skeleton_csr_ranges.size() != d.node_types.size() + 1u ||
                !d.valid_edge_owner_columns() || !d.implicit_sp_csr)
                fail("reader binding shape");
            if (d.node_parents[d.root] != no_id || d.child_offsets.front() != 0u ||
                d.child_offsets.back() != d.children.size() || d.skeleton_offsets.front() != 0u ||
                d.skeleton_offsets.back() != d.skeleton_edge_count() ||
                d.mapping_offsets.front() != 0u || d.mapping_offsets.back() != d.mappings.size() ||
                d.skeleton_csr_ranges.front() != 0u ||
                d.skeleton_csr_ranges.back() != d.skeleton_csr_offsets.size())
                fail("reader binding prefixes");
            if ((d.skeleton_csr_offsets.empty() && !d.skeleton_csr_incidences.empty()) ||
                (!d.skeleton_csr_offsets.empty() &&
                 (d.skeleton_csr_offsets.front() != 0u ||
                  d.skeleton_csr_offsets.back() != d.skeleton_csr_incidences.size())))
                fail("reader binding CSR");
            count32(d.node_types.size());
            TreeReader r;
            r.data_ = &d;
            r.block_ = d.block;
            return r;
        }
        static TreeReader bind_owned(Tree &&) = delete;
        static TreeReader bind_owned(const Tree &&) = delete;
        // The tree and its columns must stay alive and unchanged while this reader or a copy is used
        static TreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &d)
        {
            if (!d.valid() || d.compact_backed() || d.block() == no_id || !d.tree_node_count() ||
                d.root() >= d.tree_node_count())
                fail("borrowed reader binding");
            const auto n = std::uint64_t(d.tree_node_count());
            const auto parents = d.node_parents(), offsets = d.child_offsets(),
                       links = d.children_flat();
            if (parents.size() != n || offsets.size() != n + 1u || links.size() != n - 1u ||
                parents.at(d.root()) != no_id || offsets.at(0u) != 0u ||
                std::uint64_t(offsets.at(n)) != links.size())
                fail("borrowed reader tree-link shape");
            TreeReader r;
            r.narrow_ = &d;
            r.block_ = d.block();
            return r;
        }
        static TreeReader bind_borrowed(spqr_view::BorrowedSpqrTree &&) = delete;
        static TreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &&) = delete;
        static TreeReader bind_compact(const CompactTree &d)
        {
            if (!d.valid())
                fail("compact64 reader binding");
            TreeReader r;
            r.compact_ = std::make_shared<CompactTree>(d.make_reader());
            r.block_ = d.block();
            return r;
        }
        bool valid() const noexcept
        {
            return data_ != nullptr || narrow_ != nullptr || compact_ != nullptr;
        }
        bool borrowed_narrow_backed() const noexcept { return narrow_ != nullptr; }
        bool compact_backed() const noexcept { return bool(compact_); }
        bool mapped_wide_backed() const noexcept
        {
            return data_ && data_->mapped_edges.has_value();
        }
        std::uint64_t logical_real_incidences() const
        {
            if (compact_)
                return compact_->real_incidences();
            if (!mapped_wide_backed())
                fail("reader lacks logical incidence count");
            const auto virtuals = twice(tree_node_count() - 1u);
            if (data_->skeleton_edge_count() < virtuals)
                fail("invalid mapped incidence count");
            return data_->skeleton_edge_count() - virtuals;
        }
        TreeReader private_reader() const
        {
            auto r = *this;
            if (compact_)
                r.compact_ = std::make_shared<CompactTree>(compact_->make_reader());
            return r;
        }
        TreeReader shared_sequential_reader() const { return *this; }
        TreeReader with_query_block_id(std::uint32_t block) const
        {
            if (!valid() || block == no_id)
                fail("query block rebind");
            auto r = *this;
            r.block_ = block;
            return r;
        }
        std::uint32_t block() const noexcept { return block_; }
        std::uint32_t root() const
        {
            require();
            return compact_ ? compact_->root() : narrow_ ? narrow_->root() : data_->root;
        }
        std::uint32_t tree_node_count() const
        {
            require();
            return compact_  ? compact_->tree_node_count()
                   : narrow_ ? narrow_->tree_node_count()
                             : count32(data_->node_types.size());
        }
        std::uint64_t input_edge_count() const
        {
            require();
            return compact_  ? compact_->input_edge_count()
                   : narrow_ ? narrow_->input_edge_count()
                             : data_->input_edge_count;
        }
        std::uint8_t node_type(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->node_type(node)
                   : narrow_ ? narrow_->node_type(node)
                             : data_->node_types[node];
        }
        std::uint32_t raw_parent(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->node_parents().at(node)
                   : narrow_ ? narrow_->raw_parent(node)
                             : data_->node_parents[node];
        }
        std::uint32_t dp_parent(std::uint32_t node) const
        {
            const auto p = raw_parent(node);
            if (node == root())
                return node;
            if (p == no_id)
                fail("reader parent");
            return p;
        }
        spqr_view::BorrowedSpqrSpan<std::uint32_t> children(std::uint32_t node) const
        {
            require_node(node);
            if (compact_)
            {
                auto offsets = compact_->child_offsets();
                return compact_->children_flat().subspan(offsets.at(node), offsets.at(node + 1u));
            }
            if (narrow_)
                return narrow_->children(node);
            return span(data_->children)
                .subspan(data_->child_offsets.at(node),
                         data_->child_offsets.at(std::uint64_t(node) + 1u));
        }
        OffsetSpan child_offsets() const
        {
            require();
            return compact_  ? OffsetSpan(compact_->child_offsets())
                   : narrow_ ? OffsetSpan(narrow_->child_offsets())
                             : OffsetSpan(span(data_->child_offsets));
        }
        auto node_parents() const
        {
            require();
            return compact_  ? compact_->node_parents()
                   : narrow_ ? narrow_->node_parents()
                             : span(data_->node_parents);
        }
        auto children_flat() const
        {
            require();
            return compact_  ? compact_->children_flat()
                   : narrow_ ? narrow_->children_flat()
                             : span(data_->children);
        }
        auto traversal_preorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->traversal_preorder() : span(data_->traversal_preorder);
        }
        auto traversal_postorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->traversal_postorder() : span(data_->traversal_postorder);
        }
        auto microtree_slots() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->microtree_slots() : span(data_->microtree_slots);
        }
        auto microtree_roots() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint8_t>{};
            return narrow_ ? narrow_->microtree_roots() : span(data_->microtree_roots);
        }
        auto microtree_preorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->microtree_preorder() : span(data_->microtree_preorder);
        }
        auto microtree_postorder() const
        {
            require();
            if (compact_)
                return spqr_view::BorrowedSpqrSpan<std::uint32_t>{};
            return narrow_ ? narrow_->microtree_postorder() : span(data_->microtree_postorder);
        }
        bool has_transient_parent_edges() const
        {
            require();
            if (compact_)
                return true;
            return narrow_
                       ? narrow_->has_transient_parent_edges()
                       : data_->transient_parent_edge.size() == data_->node_types.size() &&
                             data_->transient_parent_twin_edge.size() == data_->node_types.size();
        }
        struct PreparedParentColumns
        {
            spqr_view::BorrowedSpqrSpan<std::uint32_t> edges{}, twins{};
            spqr_view::BorrowedSpqrSpan<std::uint8_t> types{};
        };
        // Points to the existing columns. Builds and copies nothing
        PreparedParentColumns prepared_parent_columns() const
        {
            require();
            if (compact_)
            {
                const auto n = std::uint64_t(compact_->tree_node_count());
                const auto edges = compact_->parent_edges(), twins = compact_->parent_twin_edges();
                const auto types = compact_->node_types();
                if (edges.size() != n || twins.size() != n || types.size() != n || !edges.data() ||
                    !twins.data() || !types.data())
                    fail("compact64 prepared parent columns");
                return {edges, twins, types};
            }
            if (!data_ || !has_transient_parent_edges())
                return {};
            return {span(data_->transient_parent_edge), span(data_->transient_parent_twin_edge),
                    span(data_->node_types)};
        }
        std::uint32_t transient_parent_edge(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->parent_edges().at(node)
                   : narrow_ ? narrow_->transient_parent_edge(node)
                             : data_->transient_parent_edge.at(node);
        }
        std::uint32_t transient_parent_twin_edge(std::uint32_t node) const
        {
            require_node(node);
            return compact_  ? compact_->parent_twin_edges().at(node)
                   : narrow_ ? narrow_->transient_parent_twin_edge(node)
                             : data_->transient_parent_twin_edge.at(node);
        }
        bool has_s_memberships() const
        {
            require();
            return compact_  ? false
                   : narrow_ ? narrow_->has_s_memberships()
                             : !data_->s_membership_offsets.empty();
        }
        bool has_owner_s_memberships() const
        {
            require();
            return data_ && data_->has_packed_edge_s();
        }
        bool real_edge_shares_s_from_owner(std::uint64_t edge) const
        {
            if (!has_owner_s_memberships() || edge >= data_->input_edge_count)
                fail("reader owner S memberships absent");
            const auto state = data_->packed_edge_state(edge);
            if (state != 1u && state != 2u)
                fail("reader edge owner outside S membership domain");
            return state == 2u;
        }
        spqr_view::BorrowedSpqrSpan<std::uint8_t> real_edge_s_memberships() const
        {
            require();
            return compact_  ? compact_->real_edge_s_memberships()
                   : narrow_ ? narrow_->real_edge_s_memberships()
                             : spqr_view::BorrowedSpqrSpan<std::uint8_t>{};
        }
        spqr_view::BorrowedSpqrSpan<std::uint32_t> s_memberships(std::uint32_t vertex) const
        {
            if (!has_s_memberships())
                fail("reader memberships absent");
            if (narrow_)
                return narrow_->s_memberships(vertex);
            if (std::uint64_t(vertex) + 1u >= data_->s_membership_offsets.size())
                return {};
            return span(data_->s_membership_nodes)
                .subspan(data_->s_membership_offsets.at(vertex),
                         data_->s_membership_offsets.at(std::uint64_t(vertex) + 1u));
        }
        std::uint32_t edge_owner(std::uint64_t edge) const
        {
            require();
            if (edge >= input_edge_count())
                fail("reader input edge");
            return compact_  ? compact_->edge_owner(edge)
                   : narrow_ ? narrow_->edge_owner(edge)
                             : data_->edge_to_tree_node.at(edge);
        }
        TreeArc arc_between(std::uint32_t a, std::uint32_t b) const
        {
            require_node(a);
            require_node(b);
            if (raw_parent(a) == b)
                return {b, a};
            if (raw_parent(b) == a)
                return {a, b};
            return {};
        }
        SkeletonReader skeleton(std::uint32_t node) const;
        void release_cached_rigid(std::uint32_t node) const
        {
            if (compact_)
                compact_->release_cached_rigid(node);
        }
        TreeArc arc_for_virtual(std::uint32_t node, std::uint32_t edge) const;
        std::array<std::uint32_t, 2> parallel_poles(std::uint32_t node) const;
        bool leaf_triangle(std::uint32_t node, std::array<std::uint64_t, 7> &out) const
        {
            require_node(node);
            return compact_ && compact_->leaf_triangle(node, out);
        }
        bool leaf_triangle(std::uint32_t node, SpCompressLeafRecipe64 &out) const
        {
            require_node(node);
            return compact_ && compact_->leaf_recipe(node, out);
        }
        bool leaf_triangle(std::uint32_t node, std::array<std::uint32_t, 7> &out) const
        {
            std::array<std::uint64_t, 7> wide{};
            if (!leaf_triangle(node, wide))
                return false;
            for (std::size_t i = 0; i < wide.size(); ++i)
                if (wide[i] > no_id || ((i == 3u || i == 4u) && wide[i] >= no_id))
                    return false;
            for (std::size_t i = 0; i < wide.size(); ++i)
                out[i] = count32(wide[i]);
            return true;
        }

      private:
        friend class SkeletonReader;
        void require() const
        {
            if (!valid())
                fail("unbound reader");
        }
        void require_node(std::uint32_t node) const
        {
            require();
            if (node >= tree_node_count())
                fail("reader node");
        }
        const Tree *data_ = nullptr;
        const spqr_view::BorrowedSpqrTree *narrow_ = nullptr;
        std::shared_ptr<CompactTree> compact_;
        std::uint32_t block_ = no_id;
    };
    class SkeletonReader
    {
      public:
        using VirtualTwin = spqr_view::BorrowedSpqrSkeleton::VirtualTwin;
        SkeletonReader() = default;
        bool valid() const noexcept
        {
            return data_ != nullptr || narrow_.valid() || compact_ != nullptr;
        }
        std::uint32_t tree_node() const noexcept { return node_; }
        std::uint32_t node_count() const
        {
            require();
            return compact_          ? compact_->node_count()
                   : narrow_.valid() ? narrow_.node_count()
                                     : data_->skeleton_node_counts.at(node_);
        }
        std::uint32_t edge_count() const
        {
            require();
            return compact_ ? compact_->edge_count()
                   : narrow_.valid()
                       ? narrow_.edge_count()
                       : count32(data_->skeleton_offsets.at(std::uint64_t(node_) + 1u) -
                                 data_->skeleton_offsets.at(node_));
        }
        auto mapping() const
        {
            require();
            if (compact_)
                return compact_->mapping();
            if (narrow_.valid())
                return narrow_.mapping();
            return span(data_->mappings)
                .subspan(data_->mapping_offsets.at(node_),
                         data_->mapping_offsets.at(std::uint64_t(node_) + 1u));
        }
        std::uint32_t original(std::uint32_t node) const
        {
            if (node >= node_count())
                fail("reader skeleton vertex");
            return mapping().at(node);
        }
        EdgeSpan edges() const
        {
            require();
            if (compact_)
                return EdgeSpan(compact_);
            if (narrow_.valid())
                return EdgeSpan(narrow_.edges());
            if (data_->mapped_edges)
                return EdgeSpan(*data_, node_, edge_count());
            return EdgeSpan(span(data_->skeleton_edges)
                                .subspan(data_->skeleton_offsets.at(node_),
                                         data_->skeleton_offsets.at(std::uint64_t(node_) + 1u)));
        }
        SkeletonEdge edge(std::uint32_t local) const
        {
            if (local >= edge_count())
                fail("reader local edge");
            if (data_ && data_->mapped_edges)
                return data_->edge_at(node_, local);
            return edges().at(local);
        }
        bool is_virtual(std::uint32_t local) const { return edge(local).real_edge == no_edge; }
        std::uint64_t real_edge(std::uint32_t local) const { return edge(local).real_edge; }
        std::uint64_t virtual_id(std::uint32_t local) const { return edge(local).virtual_id; }
        VirtualTwin twin(std::uint32_t local) const
        {
            require();
            if (compact_)
            {
                const auto e = edge(local);
                if (e.real_edge != no_edge || e.twin_tree_node >= compact_->tree_nodes ||
                    e.twin_edge_index == no_id)
                    fail("compact64 virtual twin");
                return {e.twin_tree_node, e.twin_edge_index};
            }
            if (narrow_.valid())
                return narrow_.twin(local);
            const auto e = edge(local);
            if (e.real_edge != no_edge || e.twin_tree_node >= data_->node_types.size() ||
                e.twin_edge_index == no_id)
                fail("reader virtual twin");
            const auto begin = data_->skeleton_offsets.at(e.twin_tree_node),
                       end = data_->skeleton_offsets.at(std::uint64_t(e.twin_tree_node) + 1u);
            if (e.twin_edge_index >= end - begin)
                fail("reader twin local edge");
            const auto back = data_->edge_at(e.twin_tree_node, e.twin_edge_index);
            if (back.real_edge != no_edge || back.twin_tree_node != node_ ||
                back.twin_edge_index != local || back.virtual_id != e.virtual_id)
                fail("reader twin reciprocity");
            return {e.twin_tree_node, e.twin_edge_index};
        }
        VirtualTwin virtual_twin(std::uint32_t local) const { return twin(local); }
        bool has_cyclic_order() const
        {
            require();
            return compact_          ? compact_->cyclic_order()
                   : narrow_.valid() ? narrow_.has_cyclic_order()
                                     : data_->node_types.at(node_) == 0u;
        }
        // True for a compressed R node whose adjacency list is built on first use, by one thread
        bool lazy_incidence_csr() const
        {
            require();
            return compact_ && compact_->kind == 2u && compact_->offsets.empty();
        }
        const std::uint32_t *leaf_series_recipe() const noexcept { return nullptr; }
        spqr_view::SpqrIncidenceView incidences(std::uint32_t vertex) const
        {
            if (vertex >= node_count())
                fail("reader incidence vertex");
            if (compact_)
                return compact_->incidences(vertex);
            if (narrow_.valid())
                return narrow_.incidences(vertex);
            const auto kind = data_->node_types.at(node_);
            if (kind == 1u)
                return spqr_view::SpqrIncidenceView::parallel(edge_count());
            if (kind == 0u)
            {
                const auto previous = vertex == 0u ? node_count() - 1u : vertex - 1u;
                return spqr_view::SpqrIncidenceView::cycle(std::min(previous, vertex),
                                                           std::max(previous, vertex));
            }
            const auto base = data_->skeleton_csr_ranges.at(node_);
            return span(data_->skeleton_csr_incidences)
                .subspan(data_->skeleton_csr_offsets.at(base + vertex),
                         data_->skeleton_csr_offsets.at(base + std::uint64_t(vertex) + 1u));
        }

      private:
        friend class TreeReader;
        SkeletonReader(const Tree &d, std::uint32_t node) : data_(&d), node_(node) {}
        explicit SkeletonReader(spqr_view::BorrowedSpqrSkeleton narrow)
            : narrow_(narrow), node_(narrow.tree_node())
        {
        }
        explicit SkeletonReader(std::shared_ptr<const CompactTree::Storage> s)
            : compact_(std::move(s)), node_(compact_->node)
        {
        }
        void require() const
        {
            if (!valid())
                fail("unbound skeleton reader");
        }
        const Tree *data_ = nullptr;
        spqr_view::BorrowedSpqrSkeleton narrow_{};
        std::shared_ptr<const CompactTree::Storage> compact_;
        std::uint32_t node_ = no_id;
    };
    inline SkeletonReader TreeReader::skeleton(std::uint32_t node) const
    {
        require_node(node);
        if (compact_)
            return SkeletonReader(compact_->skeleton(node));
        return narrow_ ? SkeletonReader(narrow_->skeleton(node)) : SkeletonReader(*data_, node);
    }
    inline TreeReader::TreeArc TreeReader::arc_for_virtual(std::uint32_t node,
                                                           std::uint32_t edge) const
    {
        const auto t = skeleton(node).twin(edge);
        const auto arc = arc_between(node, t.tree_node);
        if (!arc.valid())
            fail("reader virtual arc");
        return arc;
    }
    inline std::array<std::uint32_t, 2> TreeReader::parallel_poles(std::uint32_t node) const
    {
        if (compact_)
            return compact_->parallel_poles(node);
        if (node_type(node) != 1u)
            fail("reader parallel poles");
        const auto m = skeleton(node).mapping();
        if (m.size() != 2u)
            fail("reader pole mapping");
        return {{m.at(0), m.at(1)}};
    }

    // Lets query code run the shared SPQR tree algorithms on its 64 bit tree

    // Tree node ids fit in 32 bits, but graph edge ids and skeleton offsets may not. Nothing is copied
    // The tree must stay alive and unchanged while readers use it
    class KernelTreeReader : public TreeReader
    {
      public:
        KernelTreeReader() = default;
        static KernelTreeReader bind_owned(const Tree &owner)
        {
            const auto reader = TreeReader::bind_owned(owner);
            const auto n = reader.tree_node_count();
            // SpqrTraversalColumns stores n+1 in u32, so n = UINT32_MAX would wrap. Fail early
            if (n == no_id)
                fail("kernel scheduling prefix length exceeds u32");
            const auto offsets = reader.child_offsets();
            const auto links = reader.children_flat();
            if (offsets.size() != std::uint64_t(n) + 1u || links.size() != std::uint64_t(n) - 1u ||
                offsets.at(0) != 0u || offsets.at(n) != links.size())
                fail("kernel scheduling tree-link certificate");
            std::uint64_t previous = 0u;
            for (std::uint64_t i = 0; i < offsets.size(); ++i)
            {
                const auto value = offsets.at(i);
                if (value < previous || value > links.size())
                    fail("kernel scheduling prefix order/range");
                previous = value;
            }
            return KernelTreeReader(reader, owner.navigation_validated);
        }
        static KernelTreeReader bind_owned(Tree &&) = delete;
        static KernelTreeReader bind_owned(const Tree &&) = delete;

        // No allocation or copies. The tree must stay alive and must not move
        static KernelTreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &owner)
        {
            const auto reader = TreeReader::bind_borrowed(owner);
            if (reader.tree_node_count() == no_id)
                fail("kernel scheduling prefix length exceeds u32");
            return KernelTreeReader(reader, !owner.traversal_preorder().empty() ||
                                                !owner.traversal_postorder().empty());
        }
        static KernelTreeReader bind_borrowed(spqr_view::BorrowedSpqrTree &&) = delete;
        static KernelTreeReader bind_borrowed(const spqr_view::BorrowedSpqrTree &&) = delete;

        static KernelTreeReader bind_compact(const CompactTree &owner)
        {
            return KernelTreeReader(TreeReader::bind_compact(owner));
        }
        KernelTreeReader private_reader() const
        {
            return KernelTreeReader(TreeReader::private_reader(), navigation_validated_);
        }
        KernelTreeReader shared_sequential_reader() const { return *this; }
        KernelTreeReader with_query_block_id(std::uint32_t block) const
        {
            return KernelTreeReader(TreeReader::with_query_block_id(block), navigation_validated_);
        }
        auto scheduling_child_offsets() const
        {
            if (!valid())
                fail("unbound kernel scheduling prefix");
            const auto offsets = child_offsets();
            if (offsets.size() != std::uint64_t(tree_node_count()) + 1u)
                fail("kernel scheduling prefix shape");
            return offsets;
        }
        haplobubble::spqr_topology::SpqrTraversalColumns traversal_columns() const
        {
            const auto parents = node_parents();
            const auto offsets = scheduling_child_offsets();
            const auto links = children_flat();
            return {block(),
                    root(),
                    tree_node_count(),
                    parents.data(),
                    offsets.narrow_data(),
                    count32(offsets.size()),
                    links.data(),
                    count32(links.size()),
                    offsets.wide_data()};
        }
        std::uint64_t scheduling_projection_bytes() const
        {
            (void)scheduling_child_offsets();
            return 0u;
        }
        bool has_validated_navigation() const noexcept { return navigation_validated_; }

      private:
        explicit KernelTreeReader(TreeReader base, bool navigation_validated = false)
            : TreeReader(base), navigation_validated_(navigation_validated)
        {
        }
        bool navigation_validated_ = false;
    };

    inline haplobubble::spqr_topology::SpqrTraversalPlan
    build_kernel_traversal_plan(const KernelTreeReader &tree)
    {
        // prepare_navigation already checked the tree, so reuse its order arrays
        if (tree.has_validated_navigation())
            return haplobubble::spqr_topology::borrow_validated_spqr_traversal_plan(
                tree.traversal_columns(), tree.traversal_preorder(), tree.traversal_postorder());
        // Compact trees are already stored by the Rust code. Borrow their arrays and only build the DFS order
        if (tree.compact_backed() &&
            std::getenv("BF_DISABLE_COMPACT_SPQR_BORROWED_LINKS") == nullptr)
            return haplobubble::spqr_topology::build_borrowed_spqr_traversal_plan(
                tree.traversal_columns());
        return haplobubble::spqr_topology::build_spqr_traversal_plan(tree.traversal_columns());
    }
    inline void
    require_kernel_plan_binding(const KernelTreeReader &tree,
                                const haplobubble::spqr_topology::SpqrTraversalPlan &plan)
    {
        haplobubble::spqr_topology::require_spqr_traversal_plan_binding(tree.traversal_columns(),
                                                                        plan);
    }
    inline haplobubble::spqr_topology::SpqrSubtreeSchedule
    make_kernel_subtree_schedule(const KernelTreeReader &tree,
                                 const haplobubble::spqr_topology::SpqrTraversalPlan &plan,
                                 std::uint32_t workers)
    {
        require_kernel_plan_binding(tree, plan);
        return haplobubble::spqr_topology::SpqrSubtreeSchedule(
            plan, workers, [&tree](std::uint32_t node) -> std::uint64_t
            { return std::uint64_t{1} + tree.skeleton(node).edge_count(); });
    }
    template <class State, class Policy>
    inline haplobubble::spqr_topology::SpqrTopologyCertificate
    run_kernel_reroot(const KernelTreeReader &tree,
                      const haplobubble::spqr_topology::SpqrTraversalPlan &plan,
                      haplobubble::spqr_topology::SpqrRerootWorkspace<State> &workspace,
                      haplobubble::spqr_topology::RawTopologySink &sink, Policy &policy)
    {
        return haplobubble::spqr_topology::run_compact_spqr_reroot(tree, tree.traversal_columns(),
                                                                   plan, workspace, sink, policy);
    }

    // Builds the query tree of a big block straight from the mapped index file, without copying the skeleton edges.

    // Skeleton rows are read in place from the file. Only twins, real edge ids and S cycles need extra setup
    template <class Mapping>
    inline MappedTreeEdges project_mapped_query_tree(MappedWideSpqrPayloadFor<Mapping> &p)
    {
        using namespace wide_query_projection_detail;
        MappedTreeEdges result;
        result.rows = p.skeleton_edges;
        // Check sizes before the fast decoder makes local ids 32 bit
        if (p.tree_node_types.size() >= no_id)
            fail("mapped tree node domain");
        for (std::size_t n = 0; n < p.tree_node_types.size(); ++n)
        {
            count32(p.skeleton_node_counts[n]);
            count32(p.skeleton_offsets[n + 1] - p.skeleton_offsets[n]);
        }
        if (p.source_node_count == p.node_count)
            return result;
        const auto nodes = p.tree_node_types.size();

        const auto paths = collect_paths<std::uint64_t>(p);
        result.real_rank = SubdivisionEdgeRank<std::uint64_t>(p.sources.size(), paths);
        auto root = p.root;
        const auto replacement = admit_anonymous_leaves<std::uint64_t>(p, paths, root);
        auto &ids = result.projected_nodes;
        ids.assign(nodes, no_id);
        result.archived_starts.reserve(nodes - paths.size());
        result.removed_leaves.reserve(paths.size());
        std::uint32_t kept = 0;
        for (std::uint32_t n = 0; n < nodes; ++n)
        {
            if (replacement[n] == no_edge)
                ids[n] = kept++;
            else
                result.removed_leaves.emplace_back(n, replacement[n]);
        }
        if (!kept || ids[root] == no_id)
            fail("mapped projection removed root");

        std::uint64_t edge_count = 0, mapping_count = 0, child_count = 0;
        for (std::uint32_t n = 0; n < nodes; ++n)
        {
            const auto next = ids[n];
            if (next == no_id)
                continue;
            const auto parent = p.tree_node_parents[n];
            const auto edge_begin = p.skeleton_offsets[n], edge_end = p.skeleton_offsets[n + 1];
            const auto map_begin = p.node_mapping_offsets[n],
                       map_end = p.node_mapping_offsets[n + 1];
            const auto child_begin = p.tree_child_offsets[n],
                       child_end = p.tree_child_offsets[n + 1];

            p.tree_node_types[next] = p.tree_node_types[n];
            p.skeleton_node_counts[next] = p.skeleton_node_counts[n];
            p.tree_node_parents[next] =
                parent == no_edge || ids[parent] == no_id ? no_edge : ids[parent];
            p.skeleton_offsets[next] = edge_count;
            p.node_mapping_offsets[next] = mapping_count;
            p.tree_child_offsets[next] = child_count;
            result.archived_starts.push_back(edge_begin);
            edge_count += edge_end - edge_begin;
            for (auto i = map_begin; i < map_end; ++i)
                p.node_mapping[mapping_count++] = p.node_mapping[i];
            for (auto i = child_begin; i < child_end; ++i)
            {
                const auto child = ids[p.tree_children[i]];
                if (child != no_id)
                    p.tree_children[child_count++] = child;
            }
        }
        p.root = ids[root];
        p.tree_node_types.resize(kept);
        p.tree_node_parents.resize(kept);
        p.skeleton_node_counts.resize(kept);
        p.skeleton_offsets.resize(kept + 1);
        p.skeleton_offsets.back() = edge_count;
        p.node_mapping_offsets.resize(kept + 1);
        p.node_mapping_offsets.back() = mapping_count;
        p.tree_child_offsets.resize(kept + 1);
        p.tree_child_offsets.back() = child_count;
        p.node_mapping.resize(mapping_count);
        p.tree_children.resize(child_count);
        p.project_source_graph(paths);
        return result;
    }

    template <class Mapping>
    inline Tree make_mapped_query_tree(MappedWideSpqrPayloadFor<Mapping> &&payload,
                                       MappedTreeEdges &&rows, std::uint32_t block,
                                       bool memberships = true, bool microtrees = true,
                                       bool owner_s_memberships = false)
    {
        auto tree = take_tree_columns(payload, block);
        tree.mapped_edges.emplace(std::move(rows));
        finish_tree(tree, memberships && !owner_s_memberships, microtrees, owner_s_memberships);
        return tree;
    }

    // Copies the SPQR tree built by the Rust code straight into the tree type queries use,
    // freeing the Rust data as it goes.

    // Copy straight from the Rust tree into the 64 bit query tree, skipping a middle copy
    namespace native_tree64_detail
    {
        // Column ids for spqr_result_release_tree_column_u64
        enum : std::uint32_t
        {
            types = 0,
            parents = 1,
            child_offsets = 2,
            children = 3,
            skeleton_offsets = 4,
            skeleton_edges = 5,
            mapping_offsets = 6,
            mapping = 7,
            skeleton_nodes = 8,
            edge_owners = 9,
            min_real = 10,
            self_loops = 11
        };
        // If the caller gives up the Rust data, free each column after its last read,
        // so the Rust data and the copy never both exist in full
        struct Releaser
        {
            SpqrResult64 *owner = nullptr;
            void operator()(std::uint32_t column) const
            {
                if (owner && !spqr_result_release_tree_column_u64(owner, column))
                    fail("native 64-bit-edge column release");
            }
        };
        inline Tree make(const SpqrTree64 *native, std::uint32_t block, std::uint64_t nodes,
                         std::uint64_t edges, Releaser release)
        {
            if (!native || block == no_id)
                fail("native 64-bit-edge tree binding");
            id32(nodes);
            std::uint64_t count = 0, links = 0, incidences = 0, link_count = 0, edge_count = 0,
                          mappings = 0;
            spqr_tree_get_sizes_u64(native, &count, &links, &incidences);
            id32(count);
            if (!count)
                fail("empty native 64-bit-edge tree");
            const auto *types = spqr_tree_node_types_raw_u64(native);
            const auto *parents = spqr_tree_node_parents_raw_u64(native);
            const auto *child_offsets = spqr_tree_children_offsets_raw_u64(native);
            const auto *children = spqr_tree_children_raw_u64(native, &link_count);
            const auto *skeleton_offsets = spqr_tree_skeleton_offsets_raw_u64(native);
            const auto *skeleton = spqr_tree_skeleton_edges_raw_u64(native, &edge_count);
            const std::uint64_t *mapping_offsets = nullptr;
            const std::uint64_t *mapping = nullptr;
            spqr_tree_node_mapping_raw_u64(native, &mapping_offsets, &mapping, &mappings);
            const auto *skeleton_nodes = spqr_tree_skeleton_num_nodes_raw_u64(native);
            if (!types || !parents || !child_offsets || !skeleton_offsets || !mapping_offsets ||
                !skeleton_nodes || links != link_count || incidences != edge_count ||
                (links && !children) || (incidences && !skeleton) || (mappings && !mapping))
                fail("native 64-bit-edge columns");
            Tree d;
            d.block = block;
            d.root = id32(spqr_tree_root_u64(native));
            d.input_node_count = nodes;
            d.input_edge_count = edges;
            // Not used by the conversion (rebuilt from skeletons), so free them now
            release(edge_owners);
            release(min_real);
            release(self_loops);
            const auto copy = [](auto &to, const auto *from, std::uint64_t size, auto convert)
            {
                to.reserve(allocation_count(size, to));
                for (std::uint64_t i = 0; i < size; ++i)
                    to.push_back(convert(from[i]));
            };
            copy(d.node_types, types, count, [](auto v) { return v; });
            release(native_tree64_detail::types);
            copy(d.node_parents, parents, count, optional32);
            release(native_tree64_detail::parents);
            copy(d.child_offsets, child_offsets, count + 1u, [](auto v) { return v; });
            release(native_tree64_detail::child_offsets);
            copy(d.children, children, links, id32);
            release(native_tree64_detail::children);
            copy(d.skeleton_offsets, skeleton_offsets, count + 1u, [](auto v) { return v; });
            release(native_tree64_detail::skeleton_offsets);
            copy(d.skeleton_node_counts, skeleton_nodes, count, count32);
            release(native_tree64_detail::skeleton_nodes);
            copy(d.mapping_offsets, mapping_offsets, count + 1u, [](auto v) { return v; });
            release(native_tree64_detail::mapping_offsets);
            copy(d.mappings, mapping, mappings, id32);
            release(native_tree64_detail::mapping);
            prefix(d.child_offsets, d.children.size());
            prefix(d.skeleton_offsets, incidences);
            prefix(d.mapping_offsets, d.mappings.size());
            d.skeleton_edges.reserve(allocation_count(incidences, d.skeleton_edges));
            d.edge_to_tree_node.assign(allocation_count(edges, d.edge_to_tree_node), no_id);
            for (std::uint32_t node = 0; node < count; ++node)
            {
                const auto begin = d.skeleton_offsets[node], end = d.skeleton_offsets[node + 1u];
                count32(end - begin);
                for (auto i = begin; i < end; ++i)
                {
                    const auto &e = skeleton[i];
                    d.skeleton_edges.push_back({id32(e.src), id32(e.dst), e.real_edge, e.virtual_id,
                                                optional32(e.twin_tree_node),
                                                optional32(e.twin_edge_idx)});
                    if (e.real_edge != no_edge)
                    {
                        auto &owner = d.edge_to_tree_node.at(e.real_edge);
                        if (owner != no_id)
                            fail("duplicate native 64-bit-edge real edge owner");
                        owner = node;
                    }
                }
            }
            release(native_tree64_detail::skeleton_edges);
            validate_structure(d);
            canonicalise_s_cycles(d);
            validate_structure(d);
            build_r_csr(d);
            validate_csr(d);
            prepare_navigation(d, true, true);
            return d;
        }
    }

    inline Tree make_native_tree64(const SpqrTree64 *native, std::uint32_t block,
                                   std::uint64_t nodes, std::uint64_t edges)
    {
        return native_tree64_detail::make(native, block, nodes, edges, {});
    }
    // Same result, but frees the Rust columns as it goes
    inline Tree make_native_tree64(SpqrResult64 *owner, std::uint32_t block, std::uint64_t nodes,
                                   std::uint64_t edges)
    {
        if (!owner)
            fail("native 64-bit-edge owner binding");
        return native_tree64_detail::make(spqr_result_tree_u64(owner), block, nodes, edges,
                                          {owner});
    }
}

// Turns the stored SPQR data of a big block into the tree type queries use. Ids must fit in 32 bits.
namespace spqr_partition_index
{

    // Uses an existing SPQR tree for one query, without building or saving anything.
    // The caller must also pass the graph and block cut data
    namespace wide_query_tree_detail
    {
        // Free each column after its last use, so the file data and the tree are never both fully in memory
        template <class Column> inline void release(Column &column, std::true_type)
        {
            Column().swap(column);
        }
        template <class Column> inline void release(Column &, std::false_type) {}

        template <class Payload>
        inline spqr_view::SpqrTreeBlockData make(Payload &payload, std::uint32_t block)
        {
            using consume = std::integral_constant<bool, !std::is_const_v<Payload>>;
            namespace sv = spqr_view;
            const auto count32 = [](std::uint64_t v)
            {
                if (v > sv::invalid_id)
                    throw std::overflow_error("wide query column exceeds u32");
                return static_cast<std::uint32_t>(v);
            };
            const auto id32 = [](std::uint64_t v)
            {
                if (v >= sv::invalid_id)
                    throw std::overflow_error("wide query identifier exceeds u32");
                return static_cast<std::uint32_t>(v);
            };
            const auto optional32 = [&](std::uint64_t v)
            { return v == UINT64_MAX ? sv::invalid_id : id32(v); };
            id32(payload.node_count);
            id32(payload.tree_node_types.size());
            count32(payload.sources.size());
            count32(payload.skeleton_edges.size());
            count32(payload.node_mapping.size());
            if (block == sv::invalid_id)
                throw std::invalid_argument("invalid wide query block");
            payload.validate();
            sv::SpqrTreeBlockData out;
            out.block = block;
            out.root = id32(payload.root);
            out.input_edge_count = payload.sources.size();
            const auto input_edges = payload.sources.size();
            release(payload.sources, consume{});
            release(payload.targets, consume{});
            release(payload.orientations, consume{});
            out.node_types = payload.tree_node_types;
            release(payload.tree_node_types, consume{});
            const auto copy = [&](auto &to, const auto &from, auto convert)
            {
                to.reserve(from.size());
                for (auto value : from)
                    to.push_back(convert(value));
            };
            copy(out.node_parents, payload.tree_node_parents, optional32);
            release(payload.tree_node_parents, consume{});
            copy(out.child_offsets, payload.tree_child_offsets, count32);
            release(payload.tree_child_offsets, consume{});
            copy(out.children, payload.tree_children, id32);
            release(payload.tree_children, consume{});
            copy(out.skeleton_offsets, payload.skeleton_offsets, count32);
            release(payload.skeleton_offsets, consume{});
            copy(out.skeleton_node_counts, payload.skeleton_node_counts, count32);
            release(payload.skeleton_node_counts, consume{});
            copy(out.mapping_offsets, payload.node_mapping_offsets, count32);
            release(payload.node_mapping_offsets, consume{});
            copy(out.mappings, payload.node_mapping, id32);
            release(payload.node_mapping, consume{});
            out.skeleton_edges.reserve(payload.skeleton_edges.size());
            for (const auto &e : payload.skeleton_edges)
                out.skeleton_edges.push_back(
                    {id32(e.src), id32(e.dst), optional32(e.real_edge), optional32(e.virtual_id),
                     optional32(e.twin_tree_node), optional32(e.twin_edge)});
            release(payload.skeleton_edges, consume{});
            out.edge_to_tree_node.assign(input_edges, sv::invalid_id);
            for (std::uint32_t n = 0; n < out.node_types.size(); ++n)
                for (auto i = out.skeleton_offsets[n]; i < out.skeleton_offsets[n + 1u]; ++i)
                {
                    const auto e = out.skeleton_edges[i].real_edge;
                    if (e == sv::invalid_id)
                        continue;
                    auto &owner = out.edge_to_tree_node.at(e);
                    if (owner != sv::invalid_id)
                        throw std::invalid_argument("wide query duplicate real edge owner");
                    owner = n;
                }
            // Uses scratch for one cycle only, and fixes the twin edge indexes after reordering
            sv::canonicalize_spqr_s_cycles(out);
            std::uint64_t offset_count = 0, incidence_count = 0;
            for (std::uint32_t n = 0; n < out.node_types.size(); ++n)
                if (out.node_types[n] == 2u)
                {
                    offset_count += std::uint64_t(out.skeleton_node_counts[n]) + 1u;
                    incidence_count +=
                        2u * std::uint64_t(out.skeleton_offsets[n + 1u] - out.skeleton_offsets[n]);
                    count32(offset_count);
                    count32(incidence_count);
                }
            out.skeleton_csr_offsets.reserve(offset_count);
            out.skeleton_csr_incidences.reserve(incidence_count);
            out.skeleton_csr_ranges.reserve(out.node_types.size() + 1u);
            out.skeleton_csr_ranges.push_back(0u);
            std::vector<std::uint32_t> degree, cursor;
            for (std::uint32_t n = 0; n < out.node_types.size(); ++n)
            {
                if (out.node_types[n] == 2u)
                {
                    const auto vertices = out.skeleton_node_counts[n],
                               first = out.skeleton_offsets[n], last = out.skeleton_offsets[n + 1u];
                    degree.assign(vertices, 0u);
                    for (auto i = first; i < last; ++i)
                    {
                        const auto &e = out.skeleton_edges[i];
                        for (const auto v : {e.source, e.target})
                        {
                            auto &d = degree.at(v);
                            if (d == UINT32_MAX)
                                throw std::overflow_error("wide query R degree overflow");
                            ++d;
                        }
                    }
                    cursor.resize(vertices);
                    std::uint64_t position = out.skeleton_csr_incidences.size();
                    for (std::uint32_t v = 0; v < vertices; ++v)
                    {
                        cursor[v] = count32(position);
                        out.skeleton_csr_offsets.push_back(cursor[v]);
                        position += degree[v];
                    }
                    out.skeleton_csr_offsets.push_back(count32(position));
                    out.skeleton_csr_incidences.resize(position);
                    for (auto i = first; i < last; ++i)
                    {
                        const auto &e = out.skeleton_edges[i];
                        out.skeleton_csr_incidences.at(cursor[e.source]++) = i - first;
                        out.skeleton_csr_incidences.at(cursor[e.target]++) = i - first;
                    }
                }
                out.skeleton_csr_ranges.push_back(count32(out.skeleton_csr_offsets.size()));
            }
            out.implicit_sp_csr = true;
            out.prefer_wide_static_edges = true;
            sv::prepare_spqr_navigation(out, true, true);
            sv::validate_spqr_tree_block(out, false, 0u);
            return out;
        }
    }

    inline spqr_view::SpqrTreeBlockData make_wide_query_tree(const WideSpqrPayload &payload,
                                                             std::uint32_t block)
    {
        return wide_query_tree_detail::make(payload, block);
    }

    // This overload moves the tree data out. The passed object is left empty but valid
    inline spqr_view::SpqrTreeBlockData make_wide_query_tree(WideSpqrPayload &&payload,
                                                             std::uint32_t block)
    {
        return wide_query_tree_detail::make(payload, block);
    }

    // Builds in memory the graph structure that queries need for one big component, from all its blocks.

    // Graph data for one whole component, built from all its blocks. Never saved
    // One block alone is not enough. Outside degrees need the whole component
    namespace wide_query_detail
    {
        inline std::uint32_t id32(std::uint64_t value)
        {
            if (value >= UINT32_MAX)
                throw std::overflow_error("wide query topology identifier exceeds u32");
            return static_cast<std::uint32_t>(value);
        }
        template <class Word> inline Word edge_id(std::uint64_t value)
        {
            static_assert(std::is_same_v<Word, std::uint32_t> ||
                          std::is_same_v<Word, std::uint64_t>);
            if (value >= std::numeric_limits<Word>::max())
                throw std::overflow_error(
                    "wide query topology edge identifier exceeds selected width");
            return static_cast<Word>(value);
        }
        // Set fields by name, because the two Arc types order them differently
        template <class Arc>
        inline Arc topology_arc(std::uint32_t neighbor, std::uint64_t edge, std::uint8_t flags)
        {
            Arc arc{};
            arc.neighbor = neighbor;
            arc.edge = static_cast<decltype(arc.edge)>(edge);
            arc.flags = flags;
            arc.reserved0 = 0u;
            arc.reserved1 = 0u;
            arc.reserved2 = 0u;
            return arc;
        }
        template <class Word>
        inline void check_edge_append(std::uint64_t existing, std::uint64_t added)
        {
            constexpr auto last = std::numeric_limits<Word>::max() - std::uint64_t{1};
            if (existing > last || added > last - existing)
                throw std::overflow_error("wide query component edge ids exceed selected width");
        }
    }

    template <class EdgeWord> class WideQueryTopologyBuilderT
    {
        using Data = typename topology_view::QueryTopologyStorage<EdgeWord>::Data;
        static constexpr bool wide = std::is_same_v<EdgeWord, std::uint64_t>;
        Data data_;
        std::shared_ptr<std::vector<topology_view::TopologyEndpointRecord>> shared_endpoints_;
        std::vector<std::uint32_t> first_block_;
        std::vector<std::uint8_t> signs_;
        std::vector<std::uint8_t> shared_;
        bool finished_ = false;
        std::uint64_t planned_owned_edges_ = 0u, planned_borrowed_edges_ = 0u;
        auto &owned_endpoints()
        {
            if constexpr (wide)
            {
                if (shared_endpoints_)
                    return *shared_endpoints_;
            }
            return data_.block_input_endpoints;
        }
        std::uint64_t input_edge_count() const noexcept
        {
            if constexpr (wide)
                return data_.input_edge_count();
            else
                return data_.block_input_endpoints.size();
        }
        auto &node_flags(std::uint32_t node)
        {
            if constexpr (wide)
                return data_.nodes.at(node);
            else
                return data_.nodes.at(node).flags;
        }
        std::uint32_t &cut_node_metadata(std::uint32_t node)
        {
            if constexpr (wide)
                return data_.cut_node_metadata[first_block_[node]];
            else
                return data_.nodes[node].reserved;
        }

      public:
        explicit WideQueryTopologyBuilderT(std::uint64_t component_nodes,
                                           bool share_input_endpoints = false)
        {
            if constexpr (wide)
            {
                if (share_input_endpoints)
                {
                    shared_endpoints_ =
                        std::make_shared<std::vector<topology_view::TopologyEndpointRecord>>();
                    data_.shared_input_endpoints = shared_endpoints_;
                }
            }
            wide_query_detail::id32(component_nodes);
            data_.nodes.resize(component_nodes);
            signs_.resize(component_nodes);
            shared_.resize(component_nodes);
            first_block_.assign(component_nodes, UINT32_MAX);
            data_.flags = topology_view::required_header_flags |
                          topology_view::has_snarl_ready_node_metadata_flag |
                          topology_view::has_block_node_degree_codes_flag;
        }

        void reserve_source_population(std::uint64_t memberships, std::uint64_t edges,
                                       std::uint64_t blocks, std::uint64_t owned_edges = UINT64_MAX)
        {
            if (finished_ || !data_.blocks.empty() || !owned_endpoints().empty() ||
                !data_.block_nodes.empty())
                throw std::logic_error("wide source reservation must precede every append");
            wide_query_detail::check_edge_append<EdgeWord>(0u, edges);
            wide_query_detail::id32(blocks);
            const auto reserve = [](auto &column, std::uint64_t count)
            {
                if (count > column.max_size())
                    throw std::overflow_error(
                        "wide source reservation exceeds native vector domain");
                column.reserve(static_cast<std::size_t>(count));
            };
            if constexpr (wide)
            {
                if (memberships > data_.exact_degree_counts.max_size() / 2u)
                    throw std::overflow_error("wide query degree reservation");
                reserve(data_.exact_degree_counts, 2u * memberships);
            }
            else
            {
                reserve(data_.edges, edges);
                reserve(data_.block_input_edge_ids, edges);
            }
            const auto retained_edges = wide && owned_edges != UINT64_MAX ? owned_edges : edges;
            if (retained_edges > edges)
                throw std::invalid_argument("wide source owned edge reservation");
            if (shared_endpoints_ && retained_edges != edges)
                throw std::invalid_argument("shared source endpoints require owned input rows");
            planned_owned_edges_ = retained_edges;
            planned_borrowed_edges_ = edges - retained_edges;
            reserve(data_.block_input_orientations, retained_edges);
            reserve(owned_endpoints(), retained_edges);
            reserve(data_.block_nodes, memberships);
            reserve(data_.block_node_degree_codes, memberships);
            reserve(data_.blocks, blocks);
        }

        // Appends never reallocate the shared buffer, and the pointer keeps it alive
        std::shared_ptr<const topology_view::TopologyEndpointRecord>
        share_block_input_endpoints(std::uint32_t block) const
        {
            if (!shared_endpoints_)
                return {};
            const auto &record = data_.blocks.at(block);
            if (record.input_edge_begin == record.input_edge_end ||
                record.input_edge_end > shared_endpoints_->size())
                throw std::logic_error("shared endpoint range outside topology");
            return {shared_endpoints_, shared_endpoints_->data() + record.input_edge_begin};
        }

        void mark_trash(std::uint32_t component_node)
        {
            if (finished_)
                throw std::logic_error("wide query context already finalized");
            node_flags(component_node) |= topology_view::node_trash_flag;
        }

        // Edges use block local ids, mapped by vertices. Blocks share only cut vertices
        template <class Vertices, class Sources, class Targets, class Orientations>
        std::uint32_t append(const Vertices &vertices, const Sources &sources,
                             const Targets &targets, const Orientations &orientations)
        {
            return append_impl(vertices, sources, targets, orientations, nullptr);
        }

        // Like append(), but frees the vertex column as soon as it is read (less memory)
        // The edge columns must not point into the vertex column
        template <class Sources, class Targets, class Orientations>
        std::uint32_t append_consuming_vertices(std::vector<std::uint32_t> &vertices,
                                                const Sources &sources, const Targets &targets,
                                                const Orientations &orientations)
        {
            const auto *vertex_column = static_cast<const void *>(std::addressof(vertices));
            if (vertex_column == static_cast<const void *>(std::addressof(sources)) ||
                vertex_column == static_cast<const void *>(std::addressof(targets)))
                throw std::invalid_argument("wide query edge column aliases consumed vertices");
            return append_impl(vertices, sources, targets, orientations, nullptr, &vertices);
        }

        // The mapped source must outlive this object and its workers
        template <class Vertices>
        std::uint32_t append_mapped(const Vertices &vertices,
                                    const WideSourceGraphColumnView<std::uint64_t> &sources,
                                    const WideSourceGraphColumnView<std::uint64_t> &targets,
                                    const WideSourceGraphColumnView<std::uint8_t> &orientations)
        {
            static_assert(wide, "mapped source columns require 64-bit query");
            // Borrow the input rows only when the env var is set and the rows are big and can be read directly
            if (std::getenv("BF_QUERY64_BORROW_INPUT_EDGES") == nullptr)
                return append(vertices, sources, targets, orientations);
            const auto direct = sources.direct_query_rows(targets, orientations);
            if (sources.size() < 100000u || !direct)
                return append(vertices, sources, targets, orientations);
            topology_view::QueryBorrowedBlockInput input;
            input.sources = sources;
            input.targets = targets;
            input.orientations = orientations;
            return append_impl(vertices, sources, targets, orientations, &input);
        }

      private:
        template <class Vertices, class Sources, class Targets, class Orientations>
        std::uint32_t append_impl(const Vertices &vertices, const Sources &sources,
                                  const Targets &targets, const Orientations &orientations,
                                  const topology_view::QueryBorrowedBlockInput *borrowed,
                                  std::vector<std::uint32_t> *consumed_vertices = nullptr)
        {
            namespace tv = topology_view;
            using wide_query_detail::id32;
            if (finished_)
                throw std::logic_error("wide query context already finalized");
            if (consumed_vertices && static_cast<const void *>(consumed_vertices) !=
                                         static_cast<const void *>(&vertices))
                throw std::logic_error("wide query context consumes a different vertex column");
            if (sources.size() != targets.size() || sources.size() != orientations.size())
                throw std::invalid_argument("wide query context edge columns differ");
            auto &endpoints = owned_endpoints();
            if (shared_endpoints_ &&
                (borrowed || sources.size() > endpoints.capacity() - endpoints.size()))
                throw std::logic_error("shared input endpoint reservation exhausted");
            if constexpr (wide && std::is_same_v<std::decay_t<decltype(sources[std::size_t{0}])>,
                                                 std::uint64_t>)
            {
                // Reserve the rows a fallback may need once, before adding any edge
                if (sources.size() >= 100000u && sources.size() <= planned_borrowed_edges_)
                {
                    planned_borrowed_edges_ -= sources.size();
                    if (!borrowed)
                    {
                        planned_owned_edges_ += sources.size();
                        if (planned_owned_edges_ > endpoints.max_size() ||
                            planned_owned_edges_ > data_.block_input_orientations.max_size())
                            throw std::overflow_error("wide source fallback edge reservation");
                        endpoints.reserve(static_cast<std::size_t>(planned_owned_edges_));
                        data_.block_input_orientations.reserve(
                            static_cast<std::size_t>(planned_owned_edges_));
                    }
                }
            }
            id32(vertices.size());
            wide_query_detail::check_edge_append<EdgeWord>(input_edge_count(), sources.size());
            const auto block = id32(data_.blocks.size());
            if (block > tv::node_snarl_ready_last_bad_mask)
                throw std::overflow_error("wide query block exceeds snarl metadata domain");
            tv::TopologyBlockRecord record{};
            record.block = block;
            record.component = 0u;
            record.node_begin = data_.block_nodes.size();
            record.input_edge_begin = input_edge_count();
            // A block with only loops does not make its vertex a cut vertex
            bool connecting = false;
            for (std::size_t i = 0; i < sources.size() && !connecting; ++i)
                connecting = sources[i] != targets[i];
            for (std::uint64_t raw : vertices)
            {
                const auto v = id32(raw);
                if (v >= data_.nodes.size())
                    throw std::invalid_argument("wide query block vertex outside component");
                if (first_block_[v] == block)
                    throw std::invalid_argument("wide query block repeats vertex");
                // first_block_ also catches a vertex repeated in this block
                if (first_block_[v] != UINT32_MAX)
                    shared_[v] |= 4u;
                if (connecting)
                    shared_[v] = (shared_[v] & 4u) | std::min<unsigned>(2u, (shared_[v] & 3u) + 1u);
                first_block_[v] = block;
                data_.block_nodes.push_back(v);
                data_.block_node_degree_codes.push_back(0u);
                if constexpr (wide)
                {
                    data_.exact_degree_counts.push_back(0u);
                    data_.exact_degree_counts.push_back(0u);
                }
            }
            record.node_end = data_.block_nodes.size();
            // Only the count is read below, so free the caller's column now
            const auto vertex_count = vertices.size();
            if (consumed_vertices)
                std::vector<std::uint32_t>().swap(*consumed_vertices);
            const auto increment = [&](std::uint32_t local, std::uint8_t sign)
            {
                const auto position = record.node_begin + local;
                if constexpr (wide)
                {
                    const auto index = 2u * position + sign;
                    auto &exact = data_.exact_degree_counts[index];
                    if (exact < UINT8_MAX)
                    {
                        if (++exact == UINT8_MAX)
                            data_.exact_degree_overflow.emplace(index, UINT8_MAX);
                    }
                    else
                    {
                        ++data_.exact_degree_overflow.at(index);
                    }
                }
                else
                {
                    const auto v = data_.block_nodes[position];
                    signs_[v] |= static_cast<std::uint8_t>(1u << sign);
                    auto &code = data_.block_node_degree_codes[position];
                    const auto shift = sign * tv::block_node_degree_minus_shift;
                    const auto degree = (code >> shift) & tv::block_node_degree_plus_mask;
                    if (degree < tv::block_node_degree_saturated_max)
                        code = static_cast<std::uint8_t>(code + (1u << shift));
                }
            };
            for (std::size_t i = 0; i < sources.size(); ++i)
            {
                const auto row =
                    borrowed
                        ? borrowed->sources.joint_row(i, borrowed->targets, borrowed->orientations)
                        : std::array<std::uint64_t, 3>{sources[i], targets[i], orientations[i]};
                const auto x = id32(row[0]), y = id32(row[1]);
                if (x >= vertex_count || y >= vertex_count || row[2] > 3u)
                    throw std::invalid_argument("wide query block edge outside domain");
                const auto orientation = static_cast<std::uint8_t>(row[2]);
                const auto source_sign = static_cast<std::uint8_t>(orientation & 1u);
                const auto target_sign = static_cast<std::uint8_t>(1u - ((orientation >> 1u) & 1u));
                if constexpr (wide)
                {
                    if (x == y)
                    {
                        const auto position = record.node_begin + x;
                        data_.flags |= tv::has_self_loop_incidences_flag;
                        data_.loops.push_back({data_.block_nodes[position], orientation});
                        if (source_sign != target_sign)
                        {
                            const auto word = position / 64u;
                            if (word >= data_.snarl_loop_bits.size())
                                data_.snarl_loop_bits.resize(word + 1u, 0u);
                            data_.snarl_loop_bits[word] |= std::uint64_t{1} << (position % 64u);
                            data_.snarl_loop_adjustments[position] += source_sign == 0u ? 1 : -1;
                        }
                    }
                }
                else
                {
                    const auto edge = wide_query_detail::edge_id<EdgeWord>(data_.edges.size());
                    data_.edges.push_back({data_.block_nodes[record.node_begin + x],
                                           data_.block_nodes[record.node_begin + y], edge,
                                           orientation, 0u, 0u, 0u});
                    data_.block_input_edge_ids.push_back(edge);
                }
                if (!borrowed)
                {
                    data_.block_input_orientations.push_back(orientation);
                    endpoints.push_back({x, y});
                }
                increment(x, source_sign);
                increment(y, target_sign);
            }
            record.input_edge_end = record.input_edge_begin + sources.size();
            if constexpr (wide)
                if (borrowed)
                {
                    auto input = *borrowed;
                    input.block = block;
                    input.begin = record.input_edge_begin;
                    input.end = record.input_edge_end;
                    input.preceding_borrowed = record.input_edge_begin - endpoints.size();
                    data_.borrowed_input_edges.push_back(std::move(input));
                }
            data_.blocks.push_back(record);
            return block;
        }

      public:
        // Stored trees cover only cyclic blocks. Add the bridges from the component section
        template <class EdgeReader>
        void append_missing_bridges(std::uint64_t count, EdgeReader edge_at)
        {
            std::vector<std::pair<std::uint32_t, std::uint32_t>> memberships;
            for (const auto &b : data_.blocks)
                for (auto p = b.node_begin; p < b.node_end; ++p)
                {
                    const auto v = data_.block_nodes[p];
                    if (shared_[v] & 4u)
                        memberships.emplace_back(v, b.block);
                }
            std::sort(memberships.begin(), memberships.end());
            const auto stored_blocks = data_.blocks.size();
            const auto stored_edges = input_edge_count();
            if (stored_edges > count)
                throw std::invalid_argument("wide cyclic edge coverage exceeds complete source");
            const auto bridges = count - stored_edges;
            // Few bridges (at most 1 per 3 nodes), so add them after the scan, reusing the array
            const bool defer = stored_blocks != 0u && bridges <= data_.nodes.size() / 3u;
            std::vector<std::array<std::uint32_t, 3>> pending;
            std::vector<std::uint32_t> cyclic_owners;
            if (defer)
                pending.reserve(bridges);
            else if (stored_blocks != 0u)
                cyclic_owners = first_block_;
            const auto owner = [&](std::uint32_t v)
            {
                if (stored_blocks == 0u)
                    return UINT32_MAX;
                return defer ? first_block_[v] : cyclic_owners[v];
            };
            const auto contains = [&](std::uint32_t v, std::uint32_t b)
            {
                return owner(v) == b || std::binary_search(memberships.begin(), memberships.end(),
                                                           std::make_pair(v, b));
            };
            const auto append_bridge =
                [&](std::uint32_t x, std::uint32_t y, std::uint8_t orientation)
            {
                append(std::array<std::uint32_t, 2>{x, y}, std::array<unsigned, 1>{0u},
                       std::array<unsigned, 1>{1u}, std::array<std::uint8_t, 1>{orientation});
            };
            std::uint64_t covered = 0u;
            for (std::uint64_t e = 0; e < count; ++e)
            {
                const auto edge = edge_at(e);
                const auto x = wide_query_detail::id32(edge[0]),
                           y = wide_query_detail::id32(edge[1]);
                if (x >= data_.nodes.size() || y >= data_.nodes.size() || edge[2] > 3u)
                    throw std::invalid_argument("wide complete source edge outside context");
                const auto bx = owner(x), by = owner(y);
                bool found = bx != UINT32_MAX && bx == by;
                if (!found && bx != UINT32_MAX && by != UINT32_MAX)
                {
                    if (contains(y, bx) || contains(x, by))
                        found = true;
                    else
                    {
                        auto it = std::lower_bound(memberships.begin(), memberships.end(),
                                                   std::make_pair(x, 0u));
                        for (; it != memberships.end() && it->first == x && !found; ++it)
                            found = contains(y, it->second);
                    }
                }
                if (found)
                {
                    ++covered;
                    continue;
                }
                if (x == y)
                    throw std::invalid_argument(
                        "wide complete source loop missing from cyclic blocks");
                if (defer)
                {
                    if (pending.size() >= bridges)
                        throw std::invalid_argument("too many wide bridge rows");
                    pending.push_back({x, y, static_cast<std::uint32_t>(edge[2])});
                }
                else
                    append_bridge(x, y, static_cast<std::uint8_t>(edge[2]));
            }
            for (const auto &edge : pending)
                append_bridge(edge[0], edge[1], static_cast<std::uint8_t>(edge[2]));
            const auto added = data_.blocks.size() - stored_blocks;
            if (covered + added != count || input_edge_count() != count)
                throw std::invalid_argument("wide complete source/block edge coverage mismatch");
        }

        Data finish(std::vector<std::uint32_t> expected_cuts)
        {
            namespace tv = topology_view;
            if (finished_)
                throw std::logic_error("wide query context already finalized");
            finished_ = true;
            std::sort(expected_cuts.begin(), expected_cuts.end());
            if (std::adjacent_find(expected_cuts.begin(), expected_cuts.end()) !=
                expected_cuts.end())
                throw std::invalid_argument("wide query BLOCKCUT repeats articulation");
            std::size_t cut_index = 0u;
            if constexpr (wide)
            {
                if (input_edge_count() > UINT64_MAX / 2u)
                    throw std::overflow_error("wide query incidence count");
                data_.csr_offsets.resize(data_.nodes.size() + 1u, 0u);
                const auto exact = [&](std::uint64_t i)
                {
                    const auto value = data_.exact_degree_counts[i];
                    return value == UINT8_MAX ? data_.exact_degree_overflow.at(i)
                                              : std::uint64_t(value);
                };
                for (std::uint64_t p = 0; p < data_.block_nodes.size(); ++p)
                {
                    const auto plus = exact(2u * p), minus = exact(2u * p + 1u);
                    const auto node = data_.block_nodes[p];
                    data_.csr_offsets[std::uint64_t(node) + 1u] += plus + minus;
                    signs_[node] |= static_cast<std::uint8_t>((plus ? 1u : 0u) | (minus ? 2u : 0u));
                    data_.block_node_degree_codes[p] = static_cast<std::uint8_t>(
                        std::min<std::uint64_t>(plus, tv::block_node_degree_saturated_max) |
                        (std::min<std::uint64_t>(minus, tv::block_node_degree_saturated_max)
                         << tv::block_node_degree_minus_shift));
                }
                for (std::size_t i = 1; i < data_.csr_offsets.size(); ++i)
                    data_.csr_offsets[i] += data_.csr_offsets[i - 1u];
            }
            // All blocks are added, so reuse first_block_ for cut indices
            for (std::uint32_t v = 0; v < data_.nodes.size(); ++v)
            {
                if (first_block_[v] == UINT32_MAX)
                    throw std::invalid_argument("wide query incomplete component vertex coverage");
                const bool expected =
                    cut_index < expected_cuts.size() && expected_cuts[cut_index] == v;
                if (expected != ((shared_[v] & 3u) > 1u))
                    throw std::invalid_argument(
                        "wide query block membership differs from BLOCKCUT: vertex=" +
                        std::to_string(v) + " expected=" + std::to_string(expected) +
                        " shared=" + std::to_string(shared_[v]) +
                        " first_block=" + std::to_string(first_block_[v]));
                const bool trash = (node_flags(v) & tv::node_trash_flag) != 0;
                node_flags(v) |= (!trash && signs_[v] != 3u ? tv::node_tip_flag : 0u) |
                                 (expected ? tv::node_cut_flag : 0u);
                if constexpr (!wide)
                    data_.nodes[v].reserved = tv::node_snarl_ready_valid_mask;
                first_block_[v] = UINT32_MAX;
                if (expected)
                {
                    first_block_[v] = static_cast<std::uint32_t>(cut_index++);
                    data_.cuts.push_back({v, 0u, 0u, 0u});
                    if constexpr (wide)
                        data_.cut_node_metadata.push_back(tv::node_snarl_ready_valid_mask);
                }
            }
            if (cut_index != expected_cuts.size())
                throw std::invalid_argument("wide query BLOCKCUT vertex outside component");
            for (auto v : data_.block_nodes)
                if (first_block_[v] != UINT32_MAX)
                    ++data_.cuts[first_block_[v]].incidence_end;
            std::uint64_t offset = 0;
            for (auto &cut : data_.cuts)
            {
                const auto count = cut.incidence_end;
                cut.incidence_begin = offset;
                offset += count;
                cut.incidence_end = offset;
            }
            data_.cut_incidences.resize(offset);
            std::vector<std::uint64_t> cursor;
            cursor.reserve(data_.cuts.size());
            for (const auto &cut : data_.cuts)
                cursor.push_back(cut.incidence_begin);
            for (const auto &block : data_.blocks)
                for (auto p = block.node_begin; p < block.node_end; ++p)
                {
                    const auto v = data_.block_nodes[p];
                    if (first_block_[v] == UINT32_MAX)
                        continue;
                    data_.cut_incidences[cursor[first_block_[v]]++] = {
                        block.block, static_cast<std::uint32_t>(p - block.node_begin)};
                    const auto code = data_.block_node_degree_codes[p];
                    if (tv::decode_block_node_degree_plus(code) &&
                        tv::decode_block_node_degree_minus(code))
                    {
                        auto &meta = cut_node_metadata(v);
                        const auto count = (meta >> tv::node_snarl_ready_bad_class_shift) & 3u;
                        meta = tv::node_snarl_ready_valid_mask |
                               (std::min(2u, count + 1u) << tv::node_snarl_ready_bad_class_shift) |
                               (count == 0u ? block.block : 0u);
                    }
                }
            std::vector<std::uint32_t>().swap(first_block_);
            std::vector<std::uint8_t>().swap(signs_);
            std::vector<std::uint8_t>().swap(shared_);
            std::vector<std::uint64_t>().swap(cursor);
            // CSR offsets need u64, because 2*edges can pass UINT32_MAX even if each edge id fits
            if constexpr (wide)
            {
                const auto visit_edges = [&](auto &&visit)
                {
                    for (const auto &block : data_.blocks)
                    {
                        const auto input = topology_view::query_block_input_edges(data_, block);
                        for (std::uint64_t i = 0; i < input.size; ++i)
                        {
                            const auto row = input.at(i);
                            const auto edge = row.endpoints;
                            visit(data_.block_nodes[block.node_begin + edge.source],
                                  data_.block_nodes[block.node_begin + edge.target],
                                  row.orientation);
                        }
                    }
                };
                const auto arc_count = data_.csr_offsets.back();
                data_.csr_neighbors.resize(arc_count);
                data_.csr_signs.resize(arc_count);
                const auto append_arc = [&](std::uint32_t from, std::uint32_t to,
                                            std::uint8_t depart, std::uint8_t arrive,
                                            std::uint8_t flags)
                {
                    const auto index = data_.csr_offsets[from]++;
                    data_.csr_neighbors[index] = to;
                    data_.csr_signs[index] = tv::query_signed_arc_code(depart, arrive, flags);
                };
                visit_edges(
                    [&](std::uint32_t x, std::uint32_t y, std::uint8_t orientation)
                    {
                        const auto depart = static_cast<std::uint8_t>(orientation & 1u);
                        const auto arrive =
                            static_cast<std::uint8_t>(1u - ((orientation >> 1u) & 1u));
                        const bool loop = x == y;
                        append_arc(x, y, depart, arrive, loop ? tv::arc_self_loop_first_flag : 0u);
                        append_arc(y, x, arrive, depart, loop ? tv::arc_self_loop_second_flag : 0u);
                    });
                // The offsets now hold the start of the next row,
                // so shift them back in place without a second array
                for (std::size_t v = data_.nodes.size(); v > 0; --v)
                    data_.csr_offsets[v] = data_.csr_offsets[v - 1u];
                data_.csr_offsets[0] = 0u;
            }
            else
            {
                data_.csr_offsets.assign(data_.nodes.size() + 1u, 0u);
                for (const auto &e : data_.edges)
                {
                    ++data_.csr_offsets[e.source + 1u];
                    ++data_.csr_offsets[e.target + 1u];
                }
                for (std::size_t v = 1; v < data_.csr_offsets.size(); ++v)
                    data_.csr_offsets[v] += data_.csr_offsets[v - 1];
                data_.csr_arcs.resize(data_.csr_offsets.back());
                for (EdgeWord e = 0; e < data_.edges.size(); ++e)
                {
                    const auto &edge = data_.edges[e];
                    const bool loop = edge.source == edge.target;
                    if (loop)
                        data_.flags |= tv::has_self_loop_incidences_flag;
                    using Arc = typename decltype(data_.csr_arcs)::value_type;
                    data_.csr_arcs[data_.csr_offsets[edge.source]++] =
                        wide_query_detail::topology_arc<Arc>(
                            edge.target, e,
                            static_cast<std::uint8_t>(loop ? tv::arc_self_loop_first_flag : 0u));
                    data_.csr_arcs[data_.csr_offsets[edge.target]++] =
                        wide_query_detail::topology_arc<Arc>(
                            edge.source, e,
                            static_cast<std::uint8_t>(loop ? tv::arc_self_loop_second_flag : 0u));
                }
                // Restore the row starts after using them as cursors, as in the wide branch.
                for (std::size_t v = data_.nodes.size(); v > 0; --v)
                    data_.csr_offsets[v] = data_.csr_offsets[v - 1u];
                data_.csr_offsets[0] = 0u;
            }
            data_.components.push_back({0u, data_.nodes.size(), 0u, input_edge_count(), 0u,
                                        data_.blocks.size(), 0u, data_.cuts.size()});
            // Not linked to a file yet. bind_owned_once() checks it later against the caller's mapped file
            return std::move(data_);
        }
    };
    using WideQueryTopologyBuilder = WideQueryTopologyBuilderT<std::uint32_t>;
    using WideQueryTopologyBuilder64 = WideQueryTopologyBuilderT<std::uint64_t>;

    // Lets queries read the big components of a split index.
    // Each component graph is built once and the rest is read in place.
    namespace wide_query_detail
    {
        class InputBuffer final : public std::streambuf
        {
            pos_type seekoff(off_type offset, std::ios_base::seekdir dir,
                             std::ios_base::openmode mode) override
            {
                if (!(mode & std::ios_base::in))
                    return pos_type(off_type(-1));
                const auto size = egptr() - eback();
                const auto base = dir == std::ios_base::beg   ? 0
                                  : dir == std::ios_base::cur ? gptr() - eback()
                                  : dir == std::ios_base::end ? size
                                                              : -1;
                if (base < 0 || offset < -base || offset > size - base)
                    return pos_type(off_type(-1));
                setg(eback(), eback() + base + offset, egptr());
                return pos_type(base + offset);
            }
            pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
            {
                return seekoff(off_type(position), std::ios_base::beg, mode);
            }

          public:
            explicit InputBuffer(MappedOuterV4Index::ByteSpan bytes)
            {
                if (bytes.size > std::uint64_t(PTRDIFF_MAX))
                    throw std::overflow_error("wide query input span");
                auto *p = const_cast<char *>(reinterpret_cast<const char *>(bytes.data));
                setg(p, p, p + bytes.size);
            }
        };
        template <class Function> auto read(MappedOuterV4Index::ByteSpan bytes, Function function)
        {
            InputBuffer buffer(bytes);
            std::istream input(&buffer);
            auto value = function(input);
            if (input.peek() != std::char_traits<char>::eof())
                throw std::invalid_argument("wide query section trailing bytes");
            return value;
        }
        inline bool has_complete_components(const MappedOuterV4Index &index)
        {
            for (const auto &section : index.sections())
                if (section.descriptor.type == wide_graph_component_section_type)
                    return true;
            return false;
        }
        struct CompleteComponentView : WideGraphComponentView<MappedOuterV4Index::ByteSpan>
        {
            CompleteComponentView(MappedOuterV4Index::ByteSpan input, std::uint64_t global)
                : WideGraphComponentView<MappedOuterV4Index::ByteSpan>(input, global)
            {
                id32(nodes);
                id32(edges);
            }
        };
    }

    // Experimental. Builds each block cut component once and reads the other index parts in place
    class WidePartitionQuerySource
    {
        const MappedPartitionViews &mapped_;
        std::uint64_t trash_begin_;
        BlockCutManifest manifest_;
        std::vector<wide_query_detail::CompleteComponentView> complete_;
        std::vector<std::size_t> full_for_component_;
        struct Entry
        {
            bool component;
            std::uint64_t ordinal;
            bool tree_only = false;
        };
        std::vector<Entry> entries_;

      public:
        struct Owner
        {
            topology_view::TopologyViewData data;
            std::vector<std::uint64_t> mapping;
            std::vector<std::unique_ptr<spqr_view::SpqrTreeBlockData>> owned_trees;
            std::vector<spqr_view::BorrowedSpqrTree> trees;
        };
        struct Shard
        {
            std::optional<MappedPartitionViews::ShardViews> ordinary;
            std::shared_ptr<Owner> owner;
            topology_view::MappedTopologyView topology;
            ShardDescriptor descriptor;
            std::uint64_t bridge_blocks = 0u;
            std::optional<spqr_view::BorrowedSpqrTree> tree(std::uint32_t block,
                                                            std::uint64_t ordinal) const
            {
                if (owner)
                {
                    const auto &t = owner->trees.at(block);
                    if (t.valid())
                        return t;
                    return std::nullopt;
                }
                const auto records = ordinary->spqr.tree_blocks();
                const auto stored = ordinal < records.size && records.at(ordinal).block == block
                                        ? ordinary->spqr.block(ordinal)
                                        : ordinary->spqr.find_block(block);
                if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                    stored.traversal_preorder().empty())
                    return std::nullopt;
                return spqr_view::BorrowedSpqrTree::bind(stored);
            }
        };

        explicit WidePartitionQuerySource(const MappedPartitionViews &mapped,
                                          std::uint64_t trash_begin)
            : mapped_(mapped), trash_begin_(trash_begin)
        {
            const auto &index = mapped_.index();
            const auto *section = index.find_unique_section(block_cut_section_type);
            if (section)
            {
                const auto bytes = index.section_payload(*section);
                manifest_ =
                    wide_query_detail::read(bytes, [&](std::istream &input)
                                            { return BlockCutManifest::read(input, bytes.size); });
            }
            std::vector<std::uint64_t> counts;
            for (const auto &shard : index.shards())
                counts.push_back(shard.descriptor.counts.nodes);
            manifest_.validate(index.global_counts().nodes, counts);
            for (const auto &section : index.sections())
                if (section.descriptor.type == wide_graph_component_section_type)
                    complete_.emplace_back(index.section_payload(section),
                                           index.global_counts().nodes);
            if (!section && complete_.empty())
                throw std::invalid_argument(
                    "wide query requires BLOCKCUT or complete tree components");
            // Components that are trees (no cycle) have no block cut entry. The others keep their order
            for (std::size_t c = 0; c < complete_.size(); ++c)
                if (complete_[c].edges + 1u != complete_[c].nodes)
                    full_for_component_.push_back(c);
            if (!complete_.empty() && full_for_component_.size() != manifest_.components.size())
                throw std::invalid_argument("wide query component/manifest count mismatch");
            std::vector<std::uint64_t> component_by_shard(counts.size(), UINT64_MAX);
            for (std::size_t c = 0; c < manifest_.components.size(); ++c)
            {
                const auto &component = manifest_.components[c];
                for (auto b = component.first_block;
                     b < component.first_block + component.block_count; ++b)
                {
                    const auto shard = manifest_.blocks.at(b).shard;
                    if (component_by_shard.at(shard) != UINT64_MAX)
                        throw std::invalid_argument("wide query repeated manifest shard");
                    component_by_shard[shard] = c;
                }
            }
            std::vector<std::uint8_t> seen(manifest_.components.size());
            for (std::size_t s = 0; s < counts.size(); ++s)
            {
                const auto c = component_by_shard[s];
                if (c == UINT64_MAX)
                    entries_.push_back({false, s});
                else if (!seen[c])
                {
                    seen[c] = 1u;
                    entries_.push_back({true, c});
                }
            }
            for (std::size_t c = 0; c < complete_.size(); ++c)
                if (complete_[c].edges + 1u == complete_[c].nodes)
                    entries_.push_back({true, c, true});
        }
        std::size_t shard_count() const { return entries_.size(); }

        Shard bind_shard(std::size_t ordinal) const
        {
            const auto &entry = entries_.at(ordinal);
            if (!entry.component)
            {
                auto ordinary = mapped_.bind_shard(entry.ordinal);
                return {ordinary, {}, ordinary.topology, ordinary.shard->descriptor};
            }
            namespace tv = topology_view;
            using wide_query_detail::id32;
            const auto &index = mapped_.index();
            const BlockCutComponent empty_component{};
            const auto &component =
                entry.tree_only ? empty_component : manifest_.components.at(entry.ordinal);
            const auto *full =
                complete_.empty()
                    ? nullptr
                    : &complete_.at(entry.tree_only ? entry.ordinal
                                                    : full_for_component_.at(entry.ordinal));
            id32(index.global_counts().nodes);
            auto owner = std::make_shared<Owner>();
            std::vector<std::uint32_t> inverse(index.global_counts().nodes, UINT32_MAX);
            if (full)
            {
                owner->mapping.reserve(full->nodes);
                for (std::uint64_t v = 0; v < full->nodes; ++v)
                {
                    const auto g = full->global(v);
                    if (inverse[g] != UINT32_MAX)
                        throw std::invalid_argument("wide query complete mapping duplicate");
                    inverse[g] = id32(v);
                    owner->mapping.push_back(g);
                }
                if (inverse[full->root] == UINT32_MAX)
                    throw std::invalid_argument("wide complete component root is not mapped");
            }
            const auto global = [&](std::uint64_t shard, std::uint64_t local)
            {
                const auto &record = index.shard(shard);
                if (local >= record.descriptor.counts.nodes)
                    throw std::out_of_range("wide query shard-local vertex");
                return record.identity_mapping ? local : index.shard_mapping(record).at(local);
            };
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
            {
                const auto shard = manifest_.blocks.at(b).shard;
                for (std::uint64_t local = 0; local < index.shard(shard).descriptor.counts.nodes;
                     ++local)
                {
                    const auto raw = global(shard, local);
                    if (raw >= inverse.size())
                        throw std::out_of_range("wide query global mapping");
                    if (inverse[raw] == UINT32_MAX)
                    {
                        if (full)
                            throw std::invalid_argument(
                                "wide cyclic shard outside complete component");
                        inverse[raw] = id32(owner->mapping.size());
                        owner->mapping.push_back(raw);
                    }
                }
            }
            WideQueryTopologyBuilder context(owner->mapping.size());
            // Components can have billions of edges. Reserve first so growth never doubles memory
            bool component_has_wide_block = false;
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
                component_has_wide_block |=
                    (manifest_.blocks.at(b).flags & block_cut_wide_spqr_flag) != 0u;
            if (component_has_wide_block)
            {
                std::uint64_t memberships = 0, edges = 0, blocks = 0;
                for (auto b = component.first_block;
                     b < component.first_block + component.block_count; ++b)
                {
                    const auto record = manifest_.blocks.at(b);
                    const auto &shard = index.shard(record.shard);
                    if (record.flags & block_cut_wide_spqr_flag)
                    {
                        memberships += shard.descriptor.counts.nodes;
                        edges += shard.descriptor.counts.edges;
                        ++blocks;
                    }
                    else
                    {
                        const auto bound = mapped_.bind_shard(record.shard);
                        for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                        {
                            const auto block = bound.topology.blocks().at(i);
                            memberships += block.node_end - block.node_begin;
                            edges += block.input_edge_end - block.input_edge_begin;
                            ++blocks;
                        }
                    }
                }
                context.reserve_source_population(memberships, edges, blocks);
            }
            for (std::uint32_t v = 0; v < owner->mapping.size(); ++v)
                if (owner->mapping[v] >= trash_begin_)
                    context.mark_trash(v);
            std::vector<std::uint32_t> expected_cuts;
            for (const auto &cut : manifest_.cuts)
            {
                bool belongs = false;
                for (auto i = cut.first_incidence; i < cut.first_incidence + cut.incidence_count;
                     ++i)
                {
                    const auto incidence = manifest_.incidences.at(i);
                    if (incidence.block < component.first_block ||
                        incidence.block >= component.first_block + component.block_count)
                        continue;
                    belongs = true;
                    if (global(manifest_.blocks.at(incidence.block).shard, incidence.local_node) !=
                        cut.global_node)
                        throw std::invalid_argument(
                            "wide query BLOCKCUT endpoint identity mismatch");
                }
                if (belongs)
                    expected_cuts.push_back(inverse.at(cut.global_node));
            }
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
            {
                const auto record = manifest_.blocks.at(b);
                const auto &shard = index.shard(record.shard);
                if (record.flags & block_cut_wide_spqr_flag)
                {
                    auto payload =
                        wide_query_detail::read(index.shard_payload(shard), [](std::istream &input)
                                                { return WideSpqrPayload::read(input); });
                    if (payload.source_node_count != shard.descriptor.counts.nodes ||
                        payload.source_edge_count != shard.descriptor.counts.edges)
                        throw std::invalid_argument("wide query payload/source binding");
                    project_wide_query_to_source(payload);
                    std::vector<std::uint32_t> vertices;
                    vertices.reserve(payload.source_node_count);
                    for (std::uint64_t v = 0; v < payload.source_node_count; ++v)
                        vertices.push_back(inverse.at(global(record.shard, v)));
                    const auto block = context.append_consuming_vertices(
                        vertices, payload.sources, payload.targets, payload.orientations);
                    auto tree = std::make_unique<spqr_view::SpqrTreeBlockData>(
                        make_wide_query_tree(std::move(payload), block));
                    owner->trees.push_back(spqr_view::BorrowedSpqrTree::bind_owned(*tree));
                    owner->owned_trees.push_back(std::move(tree));
                }
                else
                {
                    const auto bound = mapped_.bind_shard(record.shard);
                    for (std::uint64_t i = 0; i < bound.topology.cuts().size; ++i)
                        expected_cuts.push_back(inverse.at(
                            bound.topology.global_node(bound.topology.cuts().at(i).node)));
                    for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                    {
                        const auto block = bound.topology.blocks().at(i);
                        std::vector<std::uint32_t> vertices, sources, targets;
                        std::vector<std::uint8_t> orientations;
                        for (auto v = block.node_begin; v < block.node_end; ++v)
                            vertices.push_back(inverse.at(
                                bound.topology.global_node(bound.topology.block_nodes().at(v))));
                        for (auto e = block.input_edge_begin; e < block.input_edge_end; ++e)
                        {
                            const auto pair = bound.topology.block_input_endpoints().at(e);
                            sources.push_back(pair.source);
                            targets.push_back(pair.target);
                            orientations.push_back(bound.topology.block_input_orientations().at(e));
                        }
                        const auto query_block =
                            context.append(vertices, sources, targets, orientations);
                        const auto stored = bound.spqr.find_block(block.block);
                        if (stored.valid() && !stored.empty())
                            owner->trees.push_back(
                                spqr_view::BorrowedSpqrTree::bind(stored).with_query_block_id(
                                    query_block));
                        else
                            owner->trees.emplace_back();
                    }
                }
            }
            std::sort(expected_cuts.begin(), expected_cuts.end());
            expected_cuts.erase(std::unique(expected_cuts.begin(), expected_cuts.end()),
                                expected_cuts.end());
            const auto cyclic_blocks = owner->trees.size();
            if (full)
            {
                std::vector<std::uint32_t> full_cuts;
                full_cuts.reserve(full->cuts);
                for (std::uint64_t c = 0; c < full->cuts; ++c)
                {
                    const auto v = full->cut(c);
                    if (v >= full->nodes || (!full_cuts.empty() && v <= full_cuts.back()))
                        throw std::invalid_argument("wide complete component cut order");
                    full_cuts.push_back(id32(v));
                }
                if (!std::includes(full_cuts.begin(), full_cuts.end(), expected_cuts.begin(),
                                   expected_cuts.end()))
                    throw std::invalid_argument("wide cyclic cuts outside complete component");
                expected_cuts = std::move(full_cuts);
                context.append_missing_bridges(full->edges,
                                               [&](std::uint64_t e) { return full->edge(e); });
            }
            std::vector<std::uint32_t>().swap(inverse);
            owner->data = context.finish(std::move(expected_cuts));
            owner->trees.resize(owner->data.blocks.size()); // bridges have no SPQR tree
            tv::LiveTopologyLogicalBinding binding;
            binding.shard_index = ordinal;
            binding.global_node_count = index.global_counts().nodes;
            binding.counts = {owner->data.nodes.size(), owner->data.edges.size(), 1u,
                              owner->data.blocks.size()};
            binding.local_to_global = {owner->mapping.data(), owner->mapping.size()};
            const auto topology = tv::MappedTopologyView::bind_owned_once(owner->data, binding);
            return {
                {}, owner, topology, {0u, 0u, binding.counts}, owner->trees.size() - cyclic_blocks};
        }
    };

    // Gives the query code the blocks of a partitioned index, read from a mapped file.
    namespace wide_query64_detail
    {
        using wide_query_detail::id32;
        class InputBuffer final : public std::streambuf
        {
            pos_type seekoff(off_type offset, std::ios_base::seekdir dir,
                             std::ios_base::openmode mode) override
            {
                if (!(mode & std::ios_base::in))
                    return pos_type(off_type(-1));
                const auto size = egptr() - eback();
                const auto base = dir == std::ios_base::beg   ? 0
                                  : dir == std::ios_base::cur ? gptr() - eback()
                                  : dir == std::ios_base::end ? size
                                                              : -1;
                if (base < 0 || offset < -base || offset > size - base)
                    return pos_type(off_type(-1));
                setg(eback(), eback() + base + offset, egptr());
                return pos_type(base + offset);
            }
            pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
            {
                return seekoff(off_type(position), std::ios_base::beg, mode);
            }

          public:
            explicit InputBuffer(MappedOuterV4Index::ByteSpan bytes)
            {
                if (bytes.size > std::uint64_t(PTRDIFF_MAX))
                    throw std::overflow_error("wide query input span");
                auto *p = const_cast<char *>(reinterpret_cast<const char *>(bytes.data));
                setg(p, p, p + bytes.size);
            }
        };
        template <class Function> auto read(MappedOuterV4Index::ByteSpan bytes, Function function)
        {
            InputBuffer buffer(bytes);
            std::istream input(&buffer);
            auto value = function(input);
            if (input.peek() != std::char_traits<char>::eof())
                throw std::invalid_argument("wide query section trailing bytes");
            return value;
        }
        inline bool has_complete_components(const MappedOuterV4Index &index)
        {
            for (const auto &section : index.sections())
                if (section.descriptor.type == wide_graph_component_section_type)
                    return true;
            return false;
        }
        struct CompleteComponentView : WideGraphComponentView<MappedOuterV4Index::ByteSpan>
        {
            CompleteComponentView(MappedOuterV4Index::ByteSpan input, std::uint64_t global)
                : WideGraphComponentView<MappedOuterV4Index::ByteSpan>(input, global)
            {
                id32(nodes);
                wide_query_detail::check_edge_append<std::uint64_t>(0u, edges);
            }
        };
        // Maps global node ids to local ones, with no map, a small hash map, or one big array
        class ComponentInverse
        {
          public:
            static constexpr std::uint32_t missing = UINT32_MAX;
            ComponentInverse(std::uint64_t global_nodes, std::uint64_t component_bound,
                             bool identity_component)
                : global_(global_nodes), identity_nodes_(component_bound)
            {
                if (identity_component)
                {
                    mode_ = Mode::identity;
                    return;
                }
                constexpr std::uint64_t sparse_entry_bytes = 40u, dense_value_bytes = 4u;
                const bool sparse =
                    component_bound <= (std::uint64_t{4} << 30u) / sparse_entry_bytes &&
                    global_nodes <= UINT64_MAX / dense_value_bytes &&
                    component_bound * sparse_entry_bytes < global_nodes * dense_value_bytes;
                if (sparse)
                {
                    mode_ = Mode::sparse;
                    sparse_.reserve(static_cast<std::size_t>(component_bound));
                }
                else
                {
                    mode_ = Mode::dense;
                    dense_.assign(global_nodes, missing);
                }
            }
            bool identity() const noexcept { return mode_ == Mode::identity; }
            std::uint32_t get(std::uint64_t raw) const
            {
                if (raw >= global_)
                    throw std::out_of_range("wide query global mapping");
                if (mode_ == Mode::identity)
                    return raw < identity_nodes_ ? static_cast<std::uint32_t>(raw) : missing;
                if (mode_ == Mode::dense)
                    return dense_[raw];
                const auto found = sparse_.find(raw);
                return found == sparse_.end() ? missing : found->second;
            }
            void set(std::uint64_t raw, std::uint32_t local)
            {
                if (raw >= global_)
                    throw std::out_of_range("wide query global mapping");
                if (mode_ == Mode::identity)
                    throw std::logic_error("identity wide query inverse is implicit");
                if (mode_ == Mode::dense)
                    dense_[raw] = local;
                else
                    sparse_[raw] = local;
            }
            void release() noexcept
            {
                std::vector<std::uint32_t>().swap(dense_);
                std::unordered_map<std::uint64_t, std::uint32_t>().swap(sparse_);
            }

          private:
            enum class Mode
            {
                identity,
                sparse,
                dense
            };
            Mode mode_ = Mode::dense;
            std::uint64_t global_ = 0u, identity_nodes_ = 0u;
            std::vector<std::uint32_t> dense_;
            std::unordered_map<std::uint64_t, std::uint32_t> sparse_;
        };
    }

    // Experimental source for queries with 64 bit edge ids. Builds each block cut component once.
    // Callers must use the 64 bit tree directly. It does not convert to BorrowedSpqrTree
    class WidePartitionQuerySource64
    {
        const MappedPartitionViews &mapped_;
        std::uint64_t trash_begin_;
        bool validate_minimum_before_publication_;
        BlockCutManifest manifest_;
        std::vector<wide_query64_detail::CompleteComponentView> complete_;
        std::vector<std::size_t> full_for_component_;
        struct Entry
        {
            bool component;
            std::uint64_t ordinal;
            bool tree_only = false;
        };
        std::vector<Entry> entries_;

      public:
        using QueryTree = std::variant<spqr_view::BorrowedSpqrTree, query64::TreeReader>;
        struct Owner
        {
            topology_view::QueryTopologyData64 data;
            // Local node numbering. Built here when the file has no component section,
            // otherwise full components reuse the one stored there
            std::vector<std::uint64_t> mapping;
            std::vector<std::unique_ptr<query64::Tree>> owned_trees;
            // One slot per stored cyclic block, and bridges get none, saving ~0.5 KiB each
            std::vector<std::optional<QueryTree>> trees;
            // Indexed by query block. Only set for trees with 64 bit edge ids
            std::vector<const query64::Tree *> owned_tree_by_query_block;
            std::uint64_t query_blocks = 0u;
        };
        struct Shard
        {
            std::optional<MappedPartitionViews::ShardViews> ordinary;
            std::shared_ptr<Owner> owner;
            topology_view::QueryMappedTopologyView64 topology;
            ShardDescriptor descriptor;
            std::uint64_t bridge_blocks = 0u;
            const query64::Tree *owned_tree(std::uint32_t block) const
            {
                if (!owner)
                    return nullptr;
                if (owner->owned_tree_by_query_block.size() != owner->trees.size() ||
                    owner->trees.size() > owner->query_blocks)
                    throw std::logic_error("64-bit query owner/block association shape");
                if (block >= owner->query_blocks)
                    throw std::out_of_range("64-bit query owner block");
                if (block >= owner->trees.size())
                    return nullptr; // bridge, no tree
                const auto *result = owner->owned_tree_by_query_block.at(block);
                const auto &bound = owner->trees.at(block);
                const bool wide = bound && std::holds_alternative<query64::TreeReader>(*bound);
                if (!wide)
                {
                    if (result)
                        throw std::logic_error(
                            "64-bit query owner assigned to narrow/missing tree");
                    return nullptr;
                }
                const auto &reader = std::get<query64::TreeReader>(*bound);
                if (!result || result->block != block || reader.block() != block ||
                    result->input_edge_count != reader.input_edge_count())
                    throw std::logic_error("64-bit query owner/block association binding");
                return result;
            }
            std::optional<QueryTree> tree(std::uint32_t block, std::uint64_t ordinal) const
            {
                if (owner)
                {
                    if (block >= owner->query_blocks)
                        throw std::out_of_range("64-bit query owner block");
                    if (block >= owner->trees.size())
                        return std::nullopt; // bridge has no tree
                    return owner->trees[block];
                }
                const auto records = ordinary->spqr.tree_blocks();
                const auto stored = ordinal < records.size && records.at(ordinal).block == block
                                        ? ordinary->spqr.block(ordinal)
                                        : ordinary->spqr.find_block(block);
                if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                    stored.traversal_preorder().empty())
                    return std::nullopt;
                return QueryTree{spqr_view::BorrowedSpqrTree::bind(stored)};
            }
        };

        explicit WidePartitionQuerySource64(const MappedPartitionViews &mapped,
                                            std::uint64_t trash_begin,
                                            bool validate_minimum_before_publication = false)
            : mapped_(mapped), trash_begin_(trash_begin),
              validate_minimum_before_publication_(validate_minimum_before_publication)
        {
            const auto &index = mapped_.index();
            const auto *section = index.find_unique_section(block_cut_section_type);
            if (section)
            {
                const auto bytes = index.section_payload(*section);
                manifest_ = wide_query64_detail::read(
                    bytes,
                    [&](std::istream &input) { return BlockCutManifest::read(input, bytes.size); });
            }
            std::vector<std::uint64_t> counts;
            for (const auto &shard : index.shards())
                counts.push_back(shard.descriptor.counts.nodes);
            manifest_.validate(index.global_counts().nodes, counts);
            for (const auto &section : index.sections())
                if (section.descriptor.type == wide_graph_component_section_type)
                    complete_.emplace_back(index.section_payload(section),
                                           index.global_counts().nodes);
            if (!section && complete_.empty())
                throw std::invalid_argument(
                    "wide query requires BLOCKCUT or complete tree components");
            // The full component section lists every component with 64 bit ids. The block cut section
            // skips components that are trees (no cycle) but keeps the same order
            for (std::size_t c = 0; c < complete_.size(); ++c)
                if (complete_[c].edges + 1u != complete_[c].nodes)
                    full_for_component_.push_back(c);
            if (!complete_.empty() && full_for_component_.size() != manifest_.components.size())
                throw std::invalid_argument("wide query component/manifest count mismatch");
            std::vector<std::uint64_t> component_by_shard(counts.size(), UINT64_MAX);
            for (std::size_t c = 0; c < manifest_.components.size(); ++c)
            {
                const auto &component = manifest_.components[c];
                for (auto b = component.first_block;
                     b < component.first_block + component.block_count; ++b)
                {
                    const auto shard = manifest_.blocks.at(b).shard;
                    if (component_by_shard.at(shard) != UINT64_MAX)
                        throw std::invalid_argument("wide query repeated manifest shard");
                    component_by_shard[shard] = c;
                }
            }
            std::vector<std::uint8_t> seen(manifest_.components.size());
            for (std::size_t s = 0; s < counts.size(); ++s)
            {
                const auto c = component_by_shard[s];
                if (c == UINT64_MAX)
                    entries_.push_back({false, s});
                else if (!seen[c])
                {
                    seen[c] = 1u;
                    entries_.push_back({true, c});
                }
            }
            for (std::size_t c = 0; c < complete_.size(); ++c)
                if (complete_[c].edges + 1u == complete_[c].nodes)
                    entries_.push_back({true, c, true});
        }
        std::size_t shard_count() const { return entries_.size(); }

        Shard bind_shard(std::size_t ordinal) const
        {
            const auto &entry = entries_.at(ordinal);
            if (!entry.component)
            {
                auto ordinary = mapped_.bind_shard(entry.ordinal);
                return {ordinary,
                        {},
                        topology_view::QueryMappedTopologyView64::bind_borrowed(ordinary.topology),
                        ordinary.shard->descriptor};
            }
            namespace tv = topology_view;
            using wide_query_detail::id32;
            const auto &index = mapped_.index();
            const BlockCutComponent empty_component{};
            const auto &component =
                entry.tree_only ? empty_component : manifest_.components.at(entry.ordinal);
            const auto *full =
                complete_.empty()
                    ? nullptr
                    : &complete_.at(entry.tree_only ? entry.ordinal
                                                    : full_for_component_.at(entry.ordinal));
            id32(index.global_counts().nodes);
            auto owner = std::make_shared<Owner>();
            // Upper bound on component vertices. Exact when the full component is saved,
            // else cut vertices count more than once
            std::uint64_t component_bound = full ? full->nodes : 0u;
            if (!full)
                for (auto b = component.first_block;
                     b < component.first_block + component.block_count; ++b)
                    component_bound +=
                        index.shard(manifest_.blocks.at(b).shard).descriptor.counts.nodes;
            wide_query64_detail::ComponentInverse inverse(index.global_counts().nodes,
                                                          component_bound, full && full->identity);
            // Reuse the local numbering stored in the component section. Only files without it build one below
            tv::QueryMappedGlobalNodeColumn full_mapping;
            if (full && !full->identity)
                full_mapping = {full->bytes.data + wide_component_format::header_bytes, full->nodes,
                                full->mapping_bytes};
            if (full)
            {
                for (std::uint64_t v = 0; v < full->nodes; ++v)
                {
                    const auto g = full->identity ? v : full_mapping.at(v);
                    if (g >= index.global_counts().nodes)
                        throw std::out_of_range("wide component query global vertex");
                    const auto local = id32(v);
                    if (!inverse.identity())
                    {
                        if (inverse.get(g) != UINT32_MAX)
                            throw std::invalid_argument("wide query complete mapping duplicate");
                        inverse.set(g, local);
                    }
                }
                if (inverse.get(full->root) == UINT32_MAX)
                    throw std::invalid_argument("wide complete component root is not mapped");
            }
            const auto global = [&](std::uint64_t shard, std::uint64_t local)
            {
                const auto &record = index.shard(shard);
                if (local >= record.descriptor.counts.nodes)
                    throw std::out_of_range("wide query shard-local vertex");
                return record.identity_mapping ? local : index.shard_mapping(record).at(local);
            };
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
            {
                const auto shard = manifest_.blocks.at(b).shard;
                for (std::uint64_t local = 0; local < index.shard(shard).descriptor.counts.nodes;
                     ++local)
                {
                    const auto raw = global(shard, local);
                    if (inverse.get(raw) == UINT32_MAX)
                    {
                        if (full)
                            throw std::invalid_argument(
                                "wide cyclic shard outside complete component");
                        inverse.set(raw, id32(owner->mapping.size()));
                        owner->mapping.push_back(raw);
                    }
                }
            }
            const auto component_nodes = full ? full->nodes : owner->mapping.size();
            WideQueryTopologyBuilder64 context(component_nodes);
            // Reserve the full size first, so billions of edges are never copied while growing
            bool component_has_wide_block = false;
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
                component_has_wide_block |=
                    (manifest_.blocks.at(b).flags & block_cut_wide_spqr_flag) != 0u;
            if (component_has_wide_block || full)
            {
                std::uint64_t memberships = 0, edges = 0, blocks = 0, borrowable_edges = 0;
                for (auto b = component.first_block;
                     b < component.first_block + component.block_count; ++b)
                {
                    const auto record = manifest_.blocks.at(b);
                    const auto &shard = index.shard(record.shard);
                    if (record.flags & block_cut_wide_spqr_flag)
                    {
                        memberships += shard.descriptor.counts.nodes;
                        edges += shard.descriptor.counts.edges;
                        ++blocks;
                        if (shard.descriptor.counts.edges >= 100000u &&
                            std::getenv("BF_QUERY64_BORROW_INPUT_EDGES") != nullptr)
                            borrowable_edges += shard.descriptor.counts.edges;
                    }
                    else
                    {
                        const auto bound = mapped_.bind_shard(record.shard);
                        for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                        {
                            const auto block = bound.topology.blocks().at(i);
                            memberships += block.node_end - block.node_begin;
                            edges += block.input_edge_end - block.input_edge_begin;
                            ++blocks;
                        }
                    }
                }
                // Counts include bridges. Reserve first so a later bridge can't grow the columns
                const auto cyclic_blocks = blocks;
                if (full)
                {
                    if (edges > full->edges)
                        throw std::invalid_argument(
                            "wide query cyclic edges exceed complete component");
                    const auto bridges = full->edges - edges;
                    if (bridges > (UINT64_MAX - memberships) / 2u || bridges > UINT64_MAX - blocks)
                        throw std::overflow_error("wide query bridge reservation");
                    memberships += 2u * bridges;
                    blocks += bridges;
                    edges = full->edges;
                }
                context.reserve_source_population(memberships, edges, blocks,
                                                  edges - borrowable_edges);
                owner->trees.reserve(static_cast<std::size_t>(cyclic_blocks));
                owner->owned_tree_by_query_block.reserve(static_cast<std::size_t>(cyclic_blocks));
            }
            for (std::uint32_t v = 0; v < component_nodes; ++v)
            {
                const auto raw =
                    full ? (full->identity ? v : full_mapping.at(v)) : owner->mapping[v];
                if (raw >= trash_begin_)
                    context.mark_trash(v);
            }
            std::vector<std::uint32_t> expected_cuts;
            for (const auto &cut : manifest_.cuts)
            {
                bool belongs = false;
                for (auto i = cut.first_incidence; i < cut.first_incidence + cut.incidence_count;
                     ++i)
                {
                    const auto incidence = manifest_.incidences.at(i);
                    if (incidence.block < component.first_block ||
                        incidence.block >= component.first_block + component.block_count)
                        continue;
                    belongs = true;
                    if (global(manifest_.blocks.at(incidence.block).shard, incidence.local_node) !=
                        cut.global_node)
                        throw std::invalid_argument(
                            "wide query BLOCKCUT endpoint identity mismatch");
                }
                if (belongs)
                    expected_cuts.push_back(inverse.get(cut.global_node));
            }
            for (auto b = component.first_block; b < component.first_block + component.block_count;
                 ++b)
            {
                const auto record = manifest_.blocks.at(b);
                const auto &shard = index.shard(record.shard);
                if (record.flags & block_cut_wide_spqr_flag)
                {
                    const auto bytes = index.shard_payload(shard);
                    const auto assemble_tree = [&](auto payload)
                    {
                        if (payload.source_node_count != shard.descriptor.counts.nodes ||
                            payload.source_edge_count != shard.descriptor.counts.edges)
                            throw std::invalid_argument("wide query payload/source binding");
                        const auto append = [&](const auto &graph)
                        {
                            std::vector<std::uint32_t> vertices;
                            vertices.reserve(graph.source_node_count);
                            for (std::uint64_t v = 0; v < graph.source_node_count; ++v)
                                vertices.push_back(inverse.get(global(record.shard, v)));
                            if constexpr (std::is_same_v<std::decay_t<decltype(graph.sources)>,
                                                         WideSourceGraphColumnView<std::uint64_t>>)
                                return context.append_mapped(vertices, graph.sources, graph.targets,
                                                             graph.orientations);
                            else
                                return context.append(vertices, graph.sources, graph.targets,
                                                      graph.orientations);
                        };
                        auto tree = std::make_unique<query64::Tree>();
                        // Handles the two edge cycle. It can also bring a tree back to 32 bit ids after dropping its leaves
                        const bool two_edge_cycle = payload.source_node_count == 2u &&
                                                    payload.source_edge_count == 2u &&
                                                    payload.node_count == 4u;
                        if (two_edge_cycle || payload.tree_node_types.size() >= query64::no_id)
                        {
                            payload = {};
                            auto owned =
                                wide_query64_detail::read(bytes, [](std::istream &input)
                                                          { return WideSpqrPayload::read(input); });
                            project_wide_query_to_source(owned);
                            const auto block = append(owned);
                            *tree = query64::make_tree(std::move(owned), block);
                        }
                        else
                        {
                            auto rows = query64::project_mapped_query_tree(payload);
                            const auto block = append(payload);
                            *tree = query64::make_mapped_query_tree(
                                std::move(payload), std::move(rows), block, true, true,
                                validate_minimum_before_publication_);
                        }
                        return tree;
                    };
                    auto compact_mapping =
                        MappedWideSpqrQueryPayload::read_if_mapping_fits(bytes.data, bytes.size);
                    auto tree =
                        compact_mapping
                            ? assemble_tree(std::move(*compact_mapping))
                            : assemble_tree(MappedWideSpqrPayload::read(bytes.data, bytes.size));
                    const auto block = tree->block;
                    if (block != owner->trees.size())
                        throw std::logic_error("64-bit query wide block ordinal");
                    owner->owned_tree_by_query_block.push_back(tree.get());
                    owner->trees.emplace_back(QueryTree{query64::TreeReader::bind_owned(*tree)});
                    owner->owned_trees.push_back(std::move(tree));
                }
                else
                {
                    const auto bound = mapped_.bind_shard(record.shard);
                    for (std::uint64_t i = 0; i < bound.topology.cuts().size; ++i)
                        expected_cuts.push_back(inverse.get(
                            bound.topology.global_node(bound.topology.cuts().at(i).node)));
                    for (std::uint64_t i = 0; i < bound.topology.blocks().size; ++i)
                    {
                        const auto block = bound.topology.blocks().at(i);
                        std::vector<std::uint32_t> vertices, sources, targets;
                        std::vector<std::uint8_t> orientations;
                        for (auto v = block.node_begin; v < block.node_end; ++v)
                            vertices.push_back(inverse.get(
                                bound.topology.global_node(bound.topology.block_nodes().at(v))));
                        for (auto e = block.input_edge_begin; e < block.input_edge_end; ++e)
                        {
                            const auto pair = bound.topology.block_input_endpoints().at(e);
                            sources.push_back(pair.source);
                            targets.push_back(pair.target);
                            orientations.push_back(bound.topology.block_input_orientations().at(e));
                        }
                        const auto query_block =
                            context.append(vertices, sources, targets, orientations);
                        if (query_block != owner->trees.size())
                            throw std::logic_error("64-bit query narrow block ordinal");
                        owner->owned_tree_by_query_block.push_back(nullptr);
                        const auto stored = bound.spqr.find_block(block.block);
                        if (stored.valid() && !stored.empty())
                            owner->trees.emplace_back(QueryTree{
                                spqr_view::BorrowedSpqrTree::bind(stored).with_query_block_id(
                                    query_block)});
                        else
                            owner->trees.emplace_back();
                    }
                }
            }
            std::sort(expected_cuts.begin(), expected_cuts.end());
            expected_cuts.erase(std::unique(expected_cuts.begin(), expected_cuts.end()),
                                expected_cuts.end());
            const auto cyclic_blocks = owner->trees.size();
            if (full)
            {
                std::vector<std::uint32_t> full_cuts;
                full_cuts.reserve(full->cuts);
                for (std::uint64_t c = 0; c < full->cuts; ++c)
                {
                    const auto v = full->cut(c);
                    if (v >= full->nodes || (!full_cuts.empty() && v <= full_cuts.back()))
                        throw std::invalid_argument("wide complete component cut order");
                    full_cuts.push_back(id32(v));
                }
                if (!std::includes(full_cuts.begin(), full_cuts.end(), expected_cuts.begin(),
                                   expected_cuts.end()))
                    throw std::invalid_argument("wide cyclic cuts outside complete component");
                expected_cuts = std::move(full_cuts);
                context.append_missing_bridges(full->edges,
                                               [&](std::uint64_t e) { return full->edge(e); });
            }
            inverse.release();
            owner->data = context.finish(std::move(expected_cuts));
            // Bridges have no SPQR tree. They are the query blocks after the cyclic ones
            owner->query_blocks = owner->data.blocks.size();
            if (owner->trees.size() != cyclic_blocks || owner->query_blocks < cyclic_blocks)
                throw std::logic_error("64-bit query owner cyclic block population");
            tv::LiveTopologyLogicalBinding binding;
            binding.shard_index = ordinal;
            binding.global_node_count = index.global_counts().nodes;
            binding.counts = {owner->data.nodes.size(), owner->data.input_edge_count(), 1u,
                              owner->data.blocks.size()};
            if (!full)
                binding.local_to_global = {owner->mapping.data(), owner->mapping.size()};
            const auto topology =
                full && !full->identity
                    ? tv::QueryMappedTopologyView64::bind_owned_once(owner->data, binding,
                                                                     full_mapping)
                    : tv::QueryMappedTopologyView64::bind_owned_once(owner->data, binding);
            return {
                {}, owner, topology, {0u, 0u, binding.counts}, owner->query_blocks - cyclic_blocks};
        }
    };
}

// Sorts the edges of a block by their two end nodes (radix sort).
// Edge positions take 4 or 5 bytes to save memory on big blocks.
namespace spqr_index::detail
{

    // edge list positions in 5 bytes (40 bits), whatever the node id width
    struct PackedWideEdgeIndex
    {
        static constexpr std::uint64_t max_value = (std::uint64_t{1} << 40) - 1;
        std::array<std::uint8_t, 5> bytes;

        void set(std::uint64_t value) noexcept
        {
            const auto low = static_cast<std::uint32_t>(value);
            std::memcpy(bytes.data(), &low, sizeof(low));
            bytes[4] = static_cast<std::uint8_t>(value >> 32);
        }

        std::uint64_t get() const noexcept
        {
            std::uint32_t low;
            std::memcpy(&low, bytes.data(), sizeof(low));
            return low | (std::uint64_t{bytes[4]} << 32);
        }
    };

    static_assert(sizeof(PackedWideEdgeIndex) == 5);

    struct CompactEdgeIndex
    {
        std::uint32_t value;

        void set(std::uint64_t index) noexcept { value = static_cast<std::uint32_t>(index); }
        std::uint64_t get() const noexcept { return value; }
    };

    static_assert(sizeof(CompactEdgeIndex) == 4);

    inline bool use_compact_edge_order(std::size_t edges, std::size_t nodes,
                                       std::uint32_t threads) noexcept
    {
        // small blocks keep the usual sort, which needs less scratch
        return threads == 1 && edges >= (std::size_t{1} << 20) &&
               edges - 1 <= PackedWideEdgeIndex::max_value &&
               nodes <= std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1;
    }

    // Needs 32 bit node ids. With one worker, the counts for all four radix digits come from one scan.
    // Each pass keeps equal keys in order
    template <class Index, class PairAt, class Observe>
    std::unique_ptr<Index[]> sort_compact_edge_order(std::size_t count, PairAt pair_at,
                                                     Observe observe)
    {
        constexpr std::size_t radix = std::size_t{1} << 16;
        constexpr std::size_t passes = 4;
        constexpr unsigned digit_bits = 16;
        std::vector<std::array<std::size_t, radix>> positions(passes);
        const auto key_at = [&](std::uint64_t index)
        {
            const auto pair = pair_at(index);
            return (std::uint64_t{pair.first} << 32) | pair.second;
        };
        const auto digit = [](std::uint64_t key, unsigned pass)
        { return static_cast<std::uint16_t>(key >> (pass * digit_bits)); };
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto key = key_at(i);
            for (unsigned pass = 0; pass < passes; ++pass)
                ++positions[pass][digit(key, pass)];
        }
        for (auto &bins : positions)
        {
            std::size_t next = 0;
            for (auto &position : bins)
            {
                const auto size = position;
                position = next;
                next += size;
            }
        }

        std::unique_ptr<Index[]> order(new Index[count]);
        std::unique_ptr<Index[]> scratch(new Index[count]);
        auto &first = positions.front();
        for (std::size_t i = 0; i < count; ++i)
            order[first[digit(key_at(i), 0)]++].set(i);
        for (unsigned pass = 1; pass < passes; ++pass)
        {
            auto &bins = positions[pass];
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto edge = order[i].get();
                scratch[bins[digit(key_at(edge), pass)]++].set(edge);
            }
            order.swap(scratch);
        }
        observe();
        return order;
    }

}
