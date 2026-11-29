// Reads the stored SPQR trees and topology of very big blocks, whose ids do not fit in 32 bits. Some arrays are
// packed into 40 bit values to save memory.

#include <algorithm>
#include <array>
#include <cstddef>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "util/spqr64_index_reader.hpp"
#include "io/partitioned_input.hpp"
#include "spqr_tree.h"

// Reads and checks the stored SPQR data of big blocks, where some arrays are packed into 40 bit values.
namespace spqr_partition_index
{
    namespace
    {

        constexpr std::array<char, 8> magic = {'B', 'F', 'W', 'S', 'P', 'Q', 'R', '\0'};
        constexpr std::uint32_t version = 3;
        constexpr std::uint32_t identity_prefix_projection = 1;
        constexpr std::uint8_t raw_u64 = 0;
        constexpr std::uint8_t packed_u40 = 1;
        constexpr std::uint8_t raw_skeleton = 0;
        constexpr std::uint8_t packed_skeleton = 1;
        constexpr std::uint8_t skeleton_real = 0;
        constexpr std::uint8_t skeleton_pending = 1;
        constexpr std::uint8_t skeleton_first = 2;
        constexpr std::uint8_t skeleton_second = 3;
        constexpr std::uint8_t skeleton_empty = 4;
        constexpr std::uint64_t u40_max = (std::uint64_t(1) << 40) - 1;
        constexpr std::uint32_t packed_chunk_size = 1u << 20;

        void release_payload_column(SpqrPayloadWriter64 *owner, std::uint32_t column)
        {
            if (owner != nullptr && !spqr_payload_writer_release_u64(owner, column))
            {
                throw std::runtime_error("invalid consuming SPQR payload write order");
            }
        }

        template <class T> void write_number(std::ostream &out, T value)
        {
            static_assert(std::is_unsigned_v<T>);
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                out.put(static_cast<char>(value >> shift));
            }
            if (!out)
                throw std::runtime_error("cannot write wide SPQR payload");
        }

        template <class T> T read_number(std::istream &in)
        {
            static_assert(std::is_unsigned_v<T>);
            T value = 0;
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                const int byte = in.get();
                if (byte == std::char_traits<char>::eof())
                    throw std::runtime_error("truncated wide SPQR payload");
                value |= static_cast<T>(static_cast<unsigned char>(byte)) << shift;
            }
            return value;
        }

        void require_bytes(std::istream &in, std::uint64_t count, std::uint64_t width)
        {
            if (width != 0 && count > std::numeric_limits<std::uint64_t>::max() / width)
            {
                throw std::overflow_error("wide SPQR column is too large");
            }
            const std::streampos begin = in.tellg();
            if (begin == std::streampos(-1))
                throw std::runtime_error("cannot size wide SPQR payload");
            in.seekg(0, std::ios::end);
            const std::streampos end = in.tellg();
            in.seekg(begin);
            if (!in || end < begin || static_cast<std::uintmax_t>(end - begin) < count * width)
            {
                throw std::runtime_error("truncated wide SPQR payload");
            }
        }

        template <class T> void write_raw(std::ostream &out, const T *values, std::uint64_t count)
        {
            constexpr std::uint64_t max_chunk =
                static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
            if (count > std::numeric_limits<std::uint64_t>::max() / sizeof(T))
            {
                throw std::overflow_error("wide SPQR column is too large");
            }
            const char *data = reinterpret_cast<const char *>(values);
            std::uint64_t bytes = count * sizeof(T);
            while (bytes != 0)
            {
                const auto chunk = static_cast<std::streamsize>(std::min(bytes, max_chunk));
                out.write(data, chunk);
                if (!out)
                    throw std::runtime_error("cannot write wide SPQR payload");
                data += chunk;
                bytes -= static_cast<std::uint64_t>(chunk);
            }
        }

        template <class T> void read_raw(std::istream &in, T *values, std::uint64_t count)
        {
            constexpr std::uint64_t max_chunk =
                static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max());
            if (count > std::numeric_limits<std::uint64_t>::max() / sizeof(T))
            {
                throw std::overflow_error("wide SPQR column is too large");
            }
            char *data = reinterpret_cast<char *>(values);
            std::uint64_t bytes = count * sizeof(T);
            while (bytes != 0)
            {
                const auto chunk = static_cast<std::streamsize>(std::min(bytes, max_chunk));
                in.read(data, chunk);
                if (!in)
                    throw std::runtime_error("truncated wide SPQR payload");
                data += chunk;
                bytes -= static_cast<std::uint64_t>(chunk);
            }
        }

        template <class T>
        void write_values(std::ostream &out, const T *values, std::uint64_t count)
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            write_raw(out, values, count);
#else
            for (std::uint64_t i = 0; i < count; ++i)
                write_number(out, values[i]);
#endif
        }

        template <class T> void write_vector(std::ostream &out, const std::vector<T> &values)
        {
            write_number(out, static_cast<std::uint64_t>(values.size()));
            write_values(out, values.data(), values.size());
        }

        template <class T>
        void write_column(std::ostream &out, const T *values, std::uint64_t count)
        {
            write_number(out, count);
            write_values(out, values, count);
        }

        std::size_t vector_size(std::istream &in)
        {
            const std::uint64_t size = read_number<std::uint64_t>(in);
            if (size > std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error("wide SPQR column is too large");
            }
            return static_cast<std::size_t>(size);
        }

        template <class T> void read_values(std::istream &in, T *values, std::uint64_t count)
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            read_raw(in, values, count);
#else
            for (std::uint64_t i = 0; i < count; ++i)
                values[i] = read_number<T>(in);
#endif
        }

        template <class T> std::vector<T> read_vector(std::istream &in)
        {
            const std::size_t size = vector_size(in);
            require_bytes(in, size, sizeof(T));
            std::vector<T> values(size);
            read_values(in, values.data(), values.size());
            return values;
        }

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        static_assert(sizeof(WideSkeletonEdge) == 6 * sizeof(std::uint64_t));
        static_assert(sizeof(SkeletonEdge64) == sizeof(WideSkeletonEdge));
        static_assert(offsetof(SkeletonEdge64, src) == offsetof(WideSkeletonEdge, src));
        static_assert(offsetof(SkeletonEdge64, dst) == offsetof(WideSkeletonEdge, dst));
        static_assert(offsetof(SkeletonEdge64, real_edge) == offsetof(WideSkeletonEdge, real_edge));
        static_assert(offsetof(SkeletonEdge64, virtual_id) ==
                      offsetof(WideSkeletonEdge, virtual_id));
        static_assert(offsetof(SkeletonEdge64, twin_tree_node) ==
                      offsetof(WideSkeletonEdge, twin_tree_node));
        static_assert(offsetof(SkeletonEdge64, twin_edge_idx) ==
                      offsetof(WideSkeletonEdge, twin_edge));
#endif

        template <class Edge> std::uint64_t raw_twin_edge(const Edge &edge)
        {
            if constexpr (std::is_same_v<Edge, SkeletonEdge64>)
            {
                return edge.twin_edge_idx;
            }
            else
            {
                return edge.twin_edge;
            }
        }

        template <class Edge>
        void write_raw_edges(std::ostream &out, const Edge *values, std::uint64_t count)
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            write_raw(out, values, count);
#else
            for (std::uint64_t i = 0; i < count; ++i)
            {
                write_number(out, values[i].src);
                write_number(out, values[i].dst);
                write_number(out, values[i].real_edge);
                write_number(out, values[i].virtual_id);
                write_number(out, values[i].twin_tree_node);
                write_number(out, raw_twin_edge(values[i]));
            }
#endif
        }

        void check_bytes(std::uint64_t count, std::uint64_t width)
        {
            if (width != 0 && count > std::numeric_limits<std::uint64_t>::max() / width)
            {
                throw std::overflow_error("wide SPQR column is too large");
            }
        }

        std::uint64_t decode_u40(std::uint32_t low, std::uint8_t high)
        {
            const std::uint64_t value = low | (std::uint64_t(high) << 32);
            return value == u40_max ? std::numeric_limits<std::uint64_t>::max() : value;
        }

        void check_packed_column(const SpqrPackedU40Column64 &column, std::uint64_t count)
        {
            if (column.count != count ||
                (count != 0 && (column.low == nullptr || column.high == nullptr)))
            {
                throw std::runtime_error("invalid packed SPQR column");
            }
        }

        void write_packed_column(std::ostream &out, const SpqrPackedU40Column64 &column,
                                 std::uint64_t count)
        {
            check_packed_column(column, count);
            write_number(out, packed_chunk_size);
            for (std::uint64_t first = 0; first < count; first += packed_chunk_size)
            {
                const std::uint64_t size =
                    std::min<std::uint64_t>(packed_chunk_size, count - first);
                write_values(out, column.low + first, size);
                write_values(out, column.high + first, size);
            }
        }

        void write_split_packed_column(std::ostream &out, const SpqrPackedU40Column64 &source,
                                       const SpqrPackedU40Column64 &target,
                                       std::uint64_t edge_count, bool source_u32 = false,
                                       bool target_u32 = false)
        {
            if (source_u32)
            {
                if (source.count != edge_count || (edge_count && !source.low))
                    throw std::runtime_error("invalid compact SPQR source column");
            }
            else
                check_packed_column(source, edge_count);
            if (target_u32)
            {
                if (target.count != edge_count || (edge_count && !target.low))
                    throw std::runtime_error("invalid compact SPQR target column");
            }
            else
                check_packed_column(target, edge_count);
            if (edge_count > std::numeric_limits<std::uint64_t>::max() / 2)
            {
                throw std::overflow_error("wide SPQR graph is too large");
            }

            const std::uint64_t half_edge_count = edge_count * 2;
            write_number(out, packed_chunk_size);
            std::vector<std::uint32_t> low;
            std::vector<std::uint8_t> high;
            low.resize(std::min<std::uint64_t>(packed_chunk_size, half_edge_count));
            high.resize(low.size());
            for (std::uint64_t first = 0; first < half_edge_count; first += packed_chunk_size)
            {
                const std::uint64_t count =
                    std::min<std::uint64_t>(packed_chunk_size, half_edge_count - first);
                for (std::uint64_t offset = 0; offset < count; ++offset)
                {
                    const std::uint64_t half_edge = first + offset;
                    const auto &column = half_edge & 1 ? source : target;
                    const std::uint64_t edge = half_edge / 2;
                    low[static_cast<std::size_t>(offset)] = column.low[edge];
                    high[static_cast<std::size_t>(offset)] =
                        (half_edge & 1 ? source_u32 : target_u32) ? 0 : column.high[edge];
                }
                write_values(out, low.data(), count);
                write_values(out, high.data(), count);
            }
        }

        void write_split_u32_column(std::ostream &out, const std::uint32_t *source,
                                    const std::uint32_t *target, std::uint64_t edge_count)
        {
            if (edge_count && (!source || !target))
                throw std::runtime_error("invalid compact SPQR source column");
            if (edge_count > UINT64_MAX / 2)
                throw std::overflow_error("wide SPQR graph is too large");
            const auto half_edges = 2 * edge_count;
            write_number(out, packed_chunk_size);
            std::vector<std::uint32_t> low(
                static_cast<std::size_t>(std::min<std::uint64_t>(packed_chunk_size, half_edges)));
            const std::array<std::uint8_t, 65536> zero_high{};
            for (std::uint64_t first = 0; first < half_edges; first += packed_chunk_size)
            {
                const auto count = std::min<std::uint64_t>(packed_chunk_size, half_edges - first);
                for (std::uint64_t local = 0; local < count; ++local)
                {
                    const auto half = first + local;
                    low[static_cast<std::size_t>(local)] = (half & 1 ? source : target)[half / 2];
                }
                write_values(out, low.data(), count);
                for (std::uint64_t written = 0; written < count; written += zero_high.size())
                    write_values(out, zero_high.data(),
                                 std::min<std::uint64_t>(zero_high.size(), count - written));
            }
        }

        template <class Store>
        void read_packed_values(std::istream &in, std::uint64_t count, Store &&store)
        {
            const std::uint32_t chunk_size = read_number<std::uint32_t>(in);
            if (chunk_size == 0)
                throw std::runtime_error("invalid packed SPQR chunk size");
            require_bytes(in, count, 5);
            std::vector<std::uint32_t> low;
            std::vector<std::uint8_t> high;
            const std::size_t capacity =
                static_cast<std::size_t>(std::min<std::uint64_t>(count, chunk_size));
            low.reserve(capacity);
            high.reserve(capacity);
            for (std::uint64_t first = 0; first < count; first += chunk_size)
            {
                const std::uint64_t size = std::min<std::uint64_t>(chunk_size, count - first);
                low.resize(static_cast<std::size_t>(size));
                high.resize(static_cast<std::size_t>(size));
                read_values(in, low.data(), size);
                read_values(in, high.data(), size);
                for (std::size_t i = 0; i < low.size(); ++i)
                {
                    store(first + i, decode_u40(low[i], high[i]));
                }
            }
        }

        struct PackedColumn
        {
            std::vector<std::uint32_t> low;
            std::vector<std::uint8_t> high;

            std::uint64_t value(std::size_t index) const
            {
                return decode_u40(low[index], high[index]);
            }
        };

        PackedColumn read_packed_column(std::istream &in, std::uint64_t count)
        {
            if (count > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error("wide SPQR column is too large");
            }
            const std::uint32_t chunk_size = read_number<std::uint32_t>(in);
            if (chunk_size == 0)
                throw std::runtime_error("invalid packed SPQR chunk size");
            require_bytes(in, count, 5);
            PackedColumn column{std::vector<std::uint32_t>(static_cast<std::size_t>(count)),
                                std::vector<std::uint8_t>(static_cast<std::size_t>(count))};
            for (std::uint64_t first = 0; first < count; first += chunk_size)
            {
                const std::uint64_t size = std::min<std::uint64_t>(chunk_size, count - first);
                read_values(in, column.low.data() + first, size);
                read_values(in, column.high.data() + first, size);
            }
            return column;
        }

        void write_graph(std::ostream &out, const std::vector<std::uint64_t> &sources,
                         const std::vector<std::uint64_t> &targets)
        {
            if (sources.size() != targets.size())
            {
                throw std::invalid_argument("invalid wide SPQR graph");
            }
            write_number(out, static_cast<std::uint64_t>(sources.size()));
            write_number(out, raw_u64);
            write_values(out, sources.data(), sources.size());
            write_values(out, targets.data(), targets.size());
        }

        void write_graph(std::ostream &out, const SpqrGraphFFI64 *graph, std::uint64_t edge_count)
        {
            write_number(out, edge_count);
            SpqrPackedU40Column64 packed{};
            if (edge_count <= std::numeric_limits<std::uint64_t>::max() / 2 &&
                spqr_graph_packed_half_edges_u40(graph, &packed) && packed.count == edge_count * 2)
            {
                write_number(out, packed_u40);
                write_packed_column(out, packed, packed.count);
                return;
            }

            const std::uint32_t *compact_source = nullptr;
            const std::uint32_t *compact_target = nullptr;
            if (spqr_graph_split_edges_u32(graph, &compact_source, &compact_target))
            {
                write_number(out, packed_u40);
                write_split_u32_column(out, compact_source, compact_target, edge_count);
                return;
            }

            SpqrPackedU40Column64 source{};
            SpqrPackedU40Column64 target{};
            if (spqr_graph_split_packed_edges_u40(graph, &source, &target))
            {
                write_number(out, packed_u40);
                write_split_packed_column(out, source, target, edge_count);
                return;
            }

            write_number(out, raw_u64);
            constexpr std::uint64_t chunk_size = 1u << 20;
            std::vector<std::uint64_t> values;
            for (bool copy_source : {true, false})
            {
                for (std::uint64_t first = 0; first < edge_count; first += chunk_size)
                {
                    const std::uint64_t count = std::min(chunk_size, edge_count - first);
                    values.resize(static_cast<std::size_t>(count));
                    const bool copied =
                        copy_source
                            ? spqr_graph_copy_edges_u64(graph, first, values.data(), nullptr, count)
                            : spqr_graph_copy_edges_u64(graph, first, nullptr, values.data(),
                                                        count);
                    if (!copied)
                        throw std::runtime_error("cannot read wide SPQR graph edges");
                    write_values(out, values.data(), count);
                }
            }
        }

        void write_graph(std::ostream &out, const gfa_wide::EdgeColumns &graph,
                         std::uint64_t node_count)
        {
            const auto edge_count = static_cast<std::uint64_t>(graph.source.size());
            write_number(out, edge_count);
            if (!graph.source.uses_u64() && !graph.target.uses_u64() && node_count <= u40_max)
            {
                write_number(out, packed_u40);
                if (graph.source.uses_u32() && graph.target.uses_u32())
                {
                    write_split_u32_column(out, graph.source.u32_data(), graph.target.u32_data(),
                                           edge_count);
                    return;
                }
                write_split_packed_column(
                    out, {graph.source.low_data(), graph.source.high_data(), edge_count},
                    {graph.target.low_data(), graph.target.high_data(), edge_count}, edge_count,
                    graph.source.uses_u32(), graph.target.uses_u32());
                return;
            }
            write_number(out, raw_u64);
            std::vector<std::uint64_t> values;
            for (const auto *column : {&graph.source, &graph.target})
            {
                if (column->uses_u64())
                {
                    write_values(out, column->u64_data(), edge_count);
                    continue;
                }
                // u40_max is a reserved value in the file, so a graph that uses it is stored as plain 64 bit values
                for (std::uint64_t first = 0; first < edge_count; first += packed_chunk_size)
                {
                    const auto count =
                        std::min<std::uint64_t>(packed_chunk_size, edge_count - first);
                    values.resize(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i)
                        values[i] = (*column)[first + i];
                    write_values(out, values.data(), count);
                }
            }
        }

        void read_graph(std::istream &in, std::uint64_t node_count,
                        std::vector<std::uint64_t> &sources, std::vector<std::uint64_t> &targets)
        {
            const std::uint64_t edge_count = read_number<std::uint64_t>(in);
            if (edge_count > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error("wide SPQR graph is too large");
            }
            const std::uint8_t encoding = read_number<std::uint8_t>(in);
            if (encoding == raw_u64)
                require_bytes(in, edge_count, 16);
            else if (encoding == packed_u40 &&
                     edge_count <= std::numeric_limits<std::uint64_t>::max() / 2)
            {
                require_bytes(in, edge_count, 10);
            }
            else
            {
                throw std::runtime_error("unsupported wide SPQR graph encoding");
            }
            sources.resize(static_cast<std::size_t>(edge_count));
            targets.resize(static_cast<std::size_t>(edge_count));
            if (encoding == raw_u64)
            {
                read_values(in, sources.data(), edge_count);
                read_values(in, targets.data(), edge_count);
                return;
            }
            read_packed_values(in, edge_count * 2,
                               [&](std::uint64_t half_edge, std::uint64_t node)
                               {
                                   if (node >= node_count)
                                   {
                                       throw std::runtime_error(
                                           "wide SPQR edge is outside its node table");
                                   }
                                   const std::size_t edge = static_cast<std::size_t>(half_edge / 2);
                                   if ((half_edge & 1) == 0)
                                       targets[edge] = node;
                                   else
                                       sources[edge] = node;
                               });
        }

        template <class Sources, class Targets, class Orientations>
        void validate_graph_projection(std::uint64_t source_node_count,
                                       std::uint64_t source_edge_count, std::uint64_t node_count,
                                       const Sources &sources, const Targets &targets,
                                       const Orientations &orientations)
        {
            if (sources.size() != targets.size() || sources.size() != orientations.size())
            {
                throw std::runtime_error("wide SPQR graph columns have different sizes");
            }
            if (source_node_count > node_count)
            {
                throw std::runtime_error("invalid wide SPQR source node count");
            }
            if (source_edge_count > sources.size())
            {
                throw std::runtime_error("invalid wide SPQR source edge count");
            }
            if (node_count - source_node_count != sources.size() - source_edge_count)
            {
                throw std::runtime_error("invalid wide SPQR source projection");
            }

            const auto check_edge = [&](std::size_t edge)
            {
                if (sources[edge] >= node_count || targets[edge] >= node_count ||
                    orientations[edge] > 3)
                {
                    throw std::runtime_error("wide SPQR edge is outside its node table");
                }
            };
            std::size_t structural_edge = 0;
            std::uint64_t next_anonymous = source_node_count;
            for (std::uint64_t source_edge = 0; source_edge < source_edge_count; ++source_edge)
            {
                if (structural_edge >= sources.size())
                {
                    throw std::runtime_error("invalid wide SPQR source projection");
                }
                check_edge(structural_edge);
                const bool source_anonymous = sources[structural_edge] >= source_node_count;
                const bool target_anonymous = targets[structural_edge] >= source_node_count;
                if (!source_anonymous && !target_anonymous)
                {
                    ++structural_edge;
                    continue;
                }
                if (source_anonymous == target_anonymous || structural_edge + 1 >= sources.size())
                {
                    throw std::runtime_error("invalid wide SPQR source projection");
                }
                const std::uint64_t middle =
                    source_anonymous ? sources[structural_edge] : targets[structural_edge];
                check_edge(structural_edge + 1);
                const bool next_source_anonymous =
                    sources[structural_edge + 1] >= source_node_count;
                const bool next_target_anonymous =
                    targets[structural_edge + 1] >= source_node_count;
                const std::uint64_t next_middle = next_source_anonymous
                                                      ? sources[structural_edge + 1]
                                                      : targets[structural_edge + 1];
                if (next_source_anonymous == next_target_anonymous || middle != next_middle ||
                    middle != next_anonymous)
                {
                    throw std::runtime_error("invalid wide SPQR source projection");
                }
                ++next_anonymous;
                structural_edge += 2;
            }
            if (structural_edge != sources.size() || next_anonymous != node_count)
            {
                throw std::runtime_error("invalid wide SPQR source projection");
            }
        }

        struct WideSpqrPrefix
        {
            std::uint64_t source_node_count = 0;
            std::uint64_t source_edge_count = 0;
            std::uint64_t node_count = 0;
            std::uint64_t root = 0;
            std::vector<std::uint64_t> sources;
            std::vector<std::uint64_t> targets;
            std::vector<std::uint8_t> orientations;
        };

        template <class Prefix> Prefix read_prefix_header(std::istream &in)
        {
            std::array<char, magic.size()> file_magic{};
            in.read(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
            if (!in || file_magic != magic)
            {
                throw std::runtime_error("unsupported wide SPQR payload");
            }
            if (read_number<std::uint32_t>(in) != version)
            {
                throw std::runtime_error("unsupported wide SPQR payload");
            }
            if (read_number<std::uint32_t>(in) != identity_prefix_projection)
            {
                throw std::runtime_error("unsupported wide SPQR payload flags");
            }

            Prefix prefix;
            prefix.source_node_count = read_number<std::uint64_t>(in);
            prefix.source_edge_count = read_number<std::uint64_t>(in);
            prefix.node_count = read_number<std::uint64_t>(in);
            if (prefix.source_node_count > prefix.node_count)
            {
                throw std::runtime_error("invalid wide SPQR source node count");
            }
            prefix.root = read_number<std::uint64_t>(in);
            return prefix;
        }

        WideSpqrPrefix read_prefix(std::istream &in, bool validate_graph)
        {
            auto prefix = read_prefix_header<WideSpqrPrefix>(in);
            read_graph(in, prefix.node_count, prefix.sources, prefix.targets);
            prefix.orientations = read_vector<std::uint8_t>(in);
            if (validate_graph)
            {
                validate_graph_projection(prefix.source_node_count, prefix.source_edge_count,
                                          prefix.node_count, prefix.sources, prefix.targets,
                                          prefix.orientations);
            }
            return prefix;
        }

        void check_offsets(const std::vector<std::uint64_t> &offsets, std::size_t rows,
                           std::size_t values, const char *what)
        {
            if (rows == std::numeric_limits<std::size_t>::max() || offsets.size() != rows + 1 ||
                offsets.front() != 0 || offsets.back() != values ||
                !std::is_sorted(offsets.begin(), offsets.end()))
            {
                throw std::runtime_error(what);
            }
        }

        template <class Edge>
        void write_skeleton_edges(std::ostream &out, const Edge *edges, std::uint64_t count)
        {
            write_number(out, count);
            write_number(out, raw_skeleton);
            write_raw_edges(out, edges, count);
        }

        void write_skeleton_edges(std::ostream &out, const SpqrPackedSkeleton64 &packed,
                                  std::uint64_t count, SpqrPayloadWriter64 *owner = nullptr)
        {
            if (packed.edge_count != count || (count != 0 && packed.edge_words == nullptr))
            {
                throw std::runtime_error("invalid packed SPQR skeleton");
            }
            const std::uint64_t pairs = packed.first_tree.count;
            check_packed_column(packed.first_tree, pairs);
            check_packed_column(packed.first_edge, pairs);
            check_packed_column(packed.second_tree, pairs);
            check_packed_column(packed.second_edge, pairs);
            if (packed.first_virtual > u40_max || pairs > u40_max - packed.first_virtual)
            {
                throw std::overflow_error("packed SPQR virtual edge range is too large");
            }
            check_bytes(count, 16);
            check_bytes(pairs, 20);

            write_number(out, count);
            write_number(out, packed_skeleton);
            write_number(out, packed.first_virtual);
            write_number(out, pairs);
            write_packed_column(out, packed.first_tree, pairs);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_FIRST_TREE);
            write_packed_column(out, packed.first_edge, pairs);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_FIRST_EDGE);
            write_packed_column(out, packed.second_tree, pairs);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_SECOND_TREE);
            write_packed_column(out, packed.second_edge, pairs);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_SECOND_EDGE);
            write_values(out, packed.edge_words, count * 2);
        }

        bool packed_skeleton_fits(const SpqrPackedSkeleton64 &packed)
        {
            return packed.first_virtual <= u40_max &&
                   packed.first_tree.count <= u40_max - packed.first_virtual;
        }

        std::vector<WideSkeletonEdge> read_raw_edges(std::istream &in, std::uint64_t count)
        {
            if (count > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error("wide SPQR skeleton is too large");
            }
            require_bytes(in, count, sizeof(WideSkeletonEdge));
            std::vector<WideSkeletonEdge> edges(static_cast<std::size_t>(count));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            static_assert(sizeof(WideSkeletonEdge) == 6 * sizeof(std::uint64_t));
            read_raw(in, edges.data(), count);
#else
            for (auto &edge : edges)
            {
                edge.src = read_number<std::uint64_t>(in);
                edge.dst = read_number<std::uint64_t>(in);
                edge.real_edge = read_number<std::uint64_t>(in);
                edge.virtual_id = read_number<std::uint64_t>(in);
                edge.twin_tree_node = read_number<std::uint64_t>(in);
                edge.twin_edge = read_number<std::uint64_t>(in);
            }
#endif
            return edges;
        }

        std::vector<WideSkeletonEdge>
        read_skeleton_edges(std::istream &in, const std::vector<std::uint64_t> &offsets,
                            const std::vector<std::uint64_t> &node_counts,
                            std::uint64_t graph_edges)
        {
            const std::uint64_t count = read_number<std::uint64_t>(in);
            const std::uint8_t encoding = read_number<std::uint8_t>(in);
            if (encoding == raw_skeleton)
                return read_raw_edges(in, count);
            if (encoding != packed_skeleton || count > std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error("unsupported wide SPQR skeleton encoding");
            }
            check_offsets(offsets, node_counts.size(), static_cast<std::size_t>(count),
                          "invalid wide SPQR skeleton offsets");

            const std::uint64_t first_virtual = read_number<std::uint64_t>(in);
            const std::uint64_t pair_count = read_number<std::uint64_t>(in);
            if (first_virtual > u40_max || pair_count > u40_max - first_virtual)
            {
                throw std::runtime_error("invalid packed SPQR virtual edge range");
            }
            check_bytes(count, 16);
            check_bytes(pair_count, 20);
            std::array<PackedColumn, 4> pairs{
                read_packed_column(in, pair_count), read_packed_column(in, pair_count),
                read_packed_column(in, pair_count), read_packed_column(in, pair_count)};

            require_bytes(in, count, 16);
            std::vector<WideSkeletonEdge> edges(static_cast<std::size_t>(count));
            constexpr std::uint64_t chunk_size = 1u << 20;
            std::vector<std::uint64_t> words;
            std::size_t tree = 0;
            const std::uint64_t invalid = std::numeric_limits<std::uint64_t>::max();
            for (std::uint64_t first = 0; first < count; first += chunk_size)
            {
                const std::uint64_t size = std::min(chunk_size, count - first);
                words.resize(static_cast<std::size_t>(size * 2));
                read_values(in, words.data(), size * 2);
                for (std::uint64_t i = 0; i < size; ++i)
                {
                    const std::uint64_t flat = first + i;
                    while (tree + 1 < offsets.size() && flat >= offsets[tree + 1])
                        ++tree;
                    if (tree >= node_counts.size())
                    {
                        throw std::runtime_error("invalid packed SPQR skeleton owner");
                    }

                    const std::uint64_t low = words[static_cast<std::size_t>(i * 2)];
                    const std::uint64_t high = words[static_cast<std::size_t>(i * 2 + 1)];
                    const std::uint64_t src_code = low & u40_max;
                    const std::uint64_t dst_code = (low >> 40) | ((high & 0xffff) << 24);
                    const std::uint64_t identity_code = (high >> 16) & u40_max;
                    const std::uint8_t kind = static_cast<std::uint8_t>(high >> 56);
                    if (src_code == u40_max || dst_code == u40_max ||
                        src_code >= node_counts[tree] || dst_code >= node_counts[tree])
                    {
                        throw std::runtime_error("invalid packed SPQR skeleton endpoint");
                    }

                    WideSkeletonEdge edge{src_code, dst_code, invalid, invalid, invalid, invalid};
                    const std::uint64_t identity =
                        identity_code == u40_max ? invalid : identity_code;
                    if (kind == skeleton_real)
                    {
                        if (identity >= graph_edges)
                        {
                            throw std::runtime_error("invalid packed SPQR real edge");
                        }
                        edge.real_edge = identity;
                    }
                    else if (kind == skeleton_first || kind == skeleton_second)
                    {
                        if (identity == invalid || identity < first_virtual ||
                            identity - first_virtual >= pair_count)
                        {
                            throw std::runtime_error("invalid packed SPQR virtual edge");
                        }
                        const std::size_t pair = static_cast<std::size_t>(identity - first_virtual);
                        const std::size_t twin_column = kind == skeleton_first ? 2 : 0;
                        const std::uint64_t twin_tree = pairs[twin_column].value(pair);
                        const std::uint64_t twin_edge = pairs[twin_column + 1].value(pair);
                        if (twin_tree >= node_counts.size() ||
                            twin_edge >= offsets[twin_tree + 1] - offsets[twin_tree])
                        {
                            throw std::runtime_error("invalid packed SPQR twin edge");
                        }
                        edge.virtual_id = identity;
                        edge.twin_tree_node = twin_tree;
                        edge.twin_edge = twin_edge;
                    }
                    else if (kind != skeleton_empty || identity != invalid)
                    {
                        throw std::runtime_error(kind == skeleton_pending
                                                     ? "unfinished packed SPQR skeleton"
                                                     : "invalid packed SPQR skeleton state");
                    }
                    edges[static_cast<std::size_t>(flat)] = edge;
                }
            }
            return edges;
        }

        void write_mapping(std::ostream &out, const std::vector<std::uint64_t> &mapping)
        {
            write_number(out, static_cast<std::uint64_t>(mapping.size()));
            write_number(out, raw_u64);
            write_values(out, mapping.data(), mapping.size());
        }

        template <class Mapping> std::vector<Mapping> read_mapping(std::istream &in)
        {
            const std::uint64_t count = read_number<std::uint64_t>(in);
            if (count > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error("wide SPQR node mapping is too large");
            }
            const std::uint8_t encoding = read_number<std::uint8_t>(in);
            if (encoding == raw_u64)
                require_bytes(in, count, 8);
            else if (encoding == packed_u40)
                require_bytes(in, count, 5);
            else
                throw std::runtime_error("unsupported wide SPQR mapping encoding");
            std::vector<Mapping> mapping(static_cast<std::size_t>(count));
            if constexpr (std::is_same_v<Mapping, std::uint64_t>)
            {
                if (encoding == raw_u64)
                {
                    read_values(in, mapping.data(), count);
                }
                else
                {
                    read_packed_values(in, count, [&](std::uint64_t index, std::uint64_t node)
                                       { mapping[static_cast<std::size_t>(index)] = node; });
                }
            }
            else
            {
                static_assert(std::is_same_v<Mapping, std::uint32_t>);
                // 64 bit values that do not fit become UINT32_MAX, so the checker rejects them as usual
                if (encoding == raw_u64)
                {
                    std::array<std::uint64_t, 8192> scratch;
                    for (std::uint64_t first = 0; first < count; first += scratch.size())
                    {
                        const auto size = std::min<std::uint64_t>(scratch.size(), count - first);
                        read_values(in, scratch.data(), size);
                        for (std::uint64_t i = 0; i < size; ++i)
                        {
                            mapping[static_cast<std::size_t>(first + i)] =
                                static_cast<std::uint32_t>(
                                    std::min<std::uint64_t>(scratch[i], UINT32_MAX));
                        }
                    }
                }
                else
                {
                    const auto chunk = read_number<std::uint32_t>(in);
                    if (!chunk)
                        throw std::runtime_error("invalid packed SPQR chunk size");
                    require_bytes(in, count, 5);
                    std::array<std::uint8_t, 65536> high;
                    for (std::uint64_t first = 0; first < count; first += chunk)
                    {
                        const auto size = std::min<std::uint64_t>(chunk, count - first);
                        read_values(in, mapping.data() + first, size);
                        for (std::uint64_t offset = 0; offset < size; offset += high.size())
                        {
                            const auto length = std::min<std::uint64_t>(high.size(), size - offset);
                            read_values(in, high.data(), length);
                            if (std::any_of(high.begin(), high.begin() + length,
                                            [](std::uint8_t value) { return value != 0; }))
                            {
                                for (std::uint64_t i = 0; i < length; ++i)
                                    if (high[i])
                                        mapping[static_cast<std::size_t>(first + offset + i)] =
                                            UINT32_MAX;
                            }
                        }
                    }
                }
            }
            return mapping;
        }

        template <class Sources, class Targets, class MappingAt, class EdgeAt>
        void validate_tree_columns(const SpqrPayloadTreeColumns64 &columns,
                                   std::uint64_t node_count, const Sources &sources,
                                   const Targets &targets, MappingAt &&mapping_at, EdgeAt &&edge_at)
        {
            constexpr std::uint64_t invalid = std::numeric_limits<std::uint64_t>::max();
            if (columns.tree_nodes == 0 ||
                columns.tree_nodes >= std::numeric_limits<std::size_t>::max() ||
                columns.root >= columns.tree_nodes || !columns.node_types ||
                !columns.node_parents || !columns.children_offsets || !columns.skeleton_offsets ||
                !columns.node_mapping_offsets || !columns.skeleton_num_nodes ||
                (columns.children != 0 && !columns.child_nodes))
            {
                throw std::runtime_error("invalid wide SPQR tree columns");
            }
            const std::size_t tree_nodes = static_cast<std::size_t>(columns.tree_nodes);
            const auto offsets_valid =
                [&](const std::uint64_t *offsets, std::uint64_t values, const char *message)
            {
                if (offsets[0] != 0 || offsets[tree_nodes] != values ||
                    !std::is_sorted(offsets, offsets + tree_nodes + 1))
                {
                    throw std::runtime_error(message);
                }
            };
            offsets_valid(columns.children_offsets, columns.children,
                          "invalid wide SPQR child offsets");
            offsets_valid(columns.skeleton_offsets, columns.skeleton_edges,
                          "invalid wide SPQR skeleton offsets");
            offsets_valid(columns.node_mapping_offsets, columns.node_mapping,
                          "invalid wide SPQR node mapping offsets");
            // one bit per tree node, to spot repeated children
            std::vector<std::uint64_t> seen(tree_nodes / 64 + (tree_nodes % 64 != 0), 0);
            const auto was_seen = [&](std::uint64_t node)
            { return (seen[static_cast<std::size_t>(node / 64)] >> (node % 64)) & 1u; };
            const auto mark_seen = [&](std::uint64_t node)
            { seen[static_cast<std::size_t>(node / 64)] |= std::uint64_t(1) << (node % 64); };
            mark_seen(columns.root);
            for (std::size_t parent = 0; parent < tree_nodes; ++parent)
            {
                if (columns.node_types[parent] > SPQR_NODE_TYPE_R)
                {
                    throw std::runtime_error("invalid wide SPQR node type");
                }
                const std::uint64_t stored_parent = columns.node_parents[parent];
                if ((parent == columns.root && stored_parent != invalid) ||
                    (parent != columns.root &&
                     (stored_parent >= tree_nodes || stored_parent == parent)))
                {
                    throw std::runtime_error("invalid wide SPQR parent");
                }
                if (columns.node_mapping_offsets[parent + 1] -
                        columns.node_mapping_offsets[parent] !=
                    columns.skeleton_num_nodes[parent])
                {
                    throw std::runtime_error("invalid wide SPQR node mapping size");
                }
                for (std::uint64_t i = columns.children_offsets[parent];
                     i < columns.children_offsets[parent + 1]; ++i)
                {
                    const std::uint64_t child = columns.child_nodes[static_cast<std::size_t>(i)];
                    if (child >= tree_nodes || columns.node_parents[child] != parent ||
                        was_seen(child))
                    {
                        throw std::runtime_error("invalid wide SPQR child");
                    }
                    mark_seen(child);
                }
            }
            for (std::size_t node = 0; node < tree_nodes; ++node)
            {
                if (!was_seen(node))
                    throw std::runtime_error("disconnected wide SPQR tree");
            }

            for (std::uint64_t i = 0; i < columns.node_mapping; ++i)
            {
                if (mapping_at(i) >= node_count)
                    throw std::runtime_error("invalid wide SPQR node mapping");
            }
            for (std::size_t tree = 0; tree < tree_nodes; ++tree)
            {
                const std::uint64_t skeleton_nodes = columns.skeleton_num_nodes[tree];
                const std::uint64_t mapping_begin = columns.node_mapping_offsets[tree];
                for (std::uint64_t i = columns.skeleton_offsets[tree];
                     i < columns.skeleton_offsets[tree + 1]; ++i)
                {
                    const auto edge = edge_at(i);
                    if (edge.src >= skeleton_nodes || edge.dst >= skeleton_nodes)
                    {
                        throw std::runtime_error("invalid wide SPQR skeleton endpoint");
                    }

                    const bool real = edge.real_edge != invalid;
                    const bool virtual_edge = edge.virtual_id != invalid;
                    if (real)
                    {
                        if (edge.real_edge >= sources.size() || virtual_edge ||
                            edge.twin_tree_node != invalid || edge.twin_edge != invalid)
                        {
                            throw std::runtime_error("invalid wide SPQR real edge");
                        }
                        const std::uint64_t src = mapping_at(mapping_begin + edge.src);
                        const std::uint64_t dst = mapping_at(mapping_begin + edge.dst);
                        if (!((src == sources[edge.real_edge] && dst == targets[edge.real_edge]) ||
                              (src == targets[edge.real_edge] && dst == sources[edge.real_edge])))
                        {
                            throw std::runtime_error("wide SPQR real edge has wrong endpoints");
                        }
                        continue;
                    }
                    if (!virtual_edge)
                    {
                        if (edge.twin_tree_node != invalid || edge.twin_edge != invalid)
                        {
                            throw std::runtime_error("invalid empty wide SPQR edge");
                        }
                        continue;
                    }
                    if (edge.twin_tree_node >= tree_nodes ||
                        edge.twin_edge >= columns.skeleton_offsets[edge.twin_tree_node + 1] -
                                              columns.skeleton_offsets[edge.twin_tree_node])
                    {
                        throw std::runtime_error("invalid wide SPQR twin edge");
                    }
                    const std::size_t twin_index = static_cast<std::size_t>(
                        columns.skeleton_offsets[edge.twin_tree_node] + edge.twin_edge);
                    const auto twin = edge_at(twin_index);
                    if (twin.real_edge != invalid || twin.virtual_id != edge.virtual_id ||
                        twin.twin_tree_node != tree ||
                        twin.twin_edge != i - columns.skeleton_offsets[tree])
                    {
                        throw std::runtime_error("wide SPQR twin edge is not reciprocal");
                    }
                    if (columns.node_parents[tree] != edge.twin_tree_node &&
                        columns.node_parents[edge.twin_tree_node] != tree)
                    {
                        throw std::runtime_error("wide SPQR twin does not follow the tree");
                    }
                    if (twin.src >= columns.skeleton_num_nodes[edge.twin_tree_node] ||
                        twin.dst >= columns.skeleton_num_nodes[edge.twin_tree_node])
                    {
                        throw std::runtime_error("invalid wide SPQR skeleton endpoint");
                    }
                    const std::uint64_t twin_mapping =
                        columns.node_mapping_offsets[edge.twin_tree_node];
                    const std::uint64_t src = mapping_at(mapping_begin + edge.src);
                    const std::uint64_t dst = mapping_at(mapping_begin + edge.dst);
                    const std::uint64_t twin_src = mapping_at(twin_mapping + twin.src);
                    const std::uint64_t twin_dst = mapping_at(twin_mapping + twin.dst);
                    if (!((src == twin_src && dst == twin_dst) ||
                          (src == twin_dst && dst == twin_src)))
                    {
                        throw std::runtime_error("wide SPQR twin edge has different poles");
                    }
                }
            }
        }

        // Reads the tree arrays from the Rust storage without copying. Each access uses constant memory
        class PayloadTreeColumns
        {
          public:
            SpqrPayloadTreeColumns64 columns{};

            explicit PayloadTreeColumns(const SpqrPayloadTree64 *tree)
            {
                if (!spqr_payload_tree_columns_u64(tree, &columns))
                    throw std::runtime_error("wide SPQR payload columns are incomplete");
                plain_edges_ = spqr_payload_tree_skeleton_edges_u64(tree);
                packed_edges_ = spqr_payload_tree_packed_skeleton_u64(tree, &packed_);
                if (packed_edges_)
                {
                    if (packed_.edge_count != columns.skeleton_edges ||
                        (columns.skeleton_edges != 0 && !packed_.edge_words) ||
                        !packed_skeleton_fits(packed_))
                        throw std::runtime_error("invalid packed SPQR skeleton");
                    const auto pairs = packed_.first_tree.count;
                    check_bytes(columns.skeleton_edges, 16);
                    check_bytes(pairs, 20);
                    check_packed_column(packed_.first_tree, pairs);
                    check_packed_column(packed_.first_edge, pairs);
                    check_packed_column(packed_.second_tree, pairs);
                    check_packed_column(packed_.second_edge, pairs);
                }
                else if (columns.skeleton_edges != 0 && !plain_edges_)
                {
                    throw std::runtime_error("wide SPQR skeleton columns are incomplete");
                }
                packed_mapping_ = spqr_payload_tree_node_mapping_u40(tree, &mapping_);
                if (packed_mapping_)
                    check_packed_column(mapping_, columns.node_mapping);
                else if (columns.node_mapping != 0 && !columns.node_mapping_values)
                    throw std::runtime_error("wide SPQR node mapping columns are incomplete");
            }

            std::uint64_t mapping(std::uint64_t index) const
            {
                return packed_mapping_ ? value(mapping_, index)
                                       : columns.node_mapping_values[index];
            }

            WideSkeletonEdge edge(std::uint64_t index) const
            {
                if (!packed_edges_)
                {
                    const auto &edge = plain_edges_[index];
                    return {edge.src,
                            edge.dst,
                            edge.real_edge,
                            edge.virtual_id,
                            edge.twin_tree_node,
                            edge.twin_edge_idx};
                }
                const auto low = packed_.edge_words[index * 2];
                const auto high = packed_.edge_words[index * 2 + 1];
                constexpr auto invalid = std::numeric_limits<std::uint64_t>::max();
                const auto src = low & u40_max;
                const auto dst = (low >> 40) | ((high & 0xffff) << 24);
                const auto identity = decode_u40(static_cast<std::uint32_t>(high >> 16),
                                                 static_cast<std::uint8_t>(high >> 48));
                const auto kind = static_cast<std::uint8_t>(high >> 56);
                WideSkeletonEdge edge{src == u40_max ? invalid : src,
                                      dst == u40_max ? invalid : dst,
                                      invalid,
                                      invalid,
                                      invalid,
                                      invalid};
                if (kind == skeleton_real)
                {
                    if (identity == invalid)
                        throw std::runtime_error("invalid packed SPQR real edge");
                    edge.real_edge = identity;
                }
                else if (kind == skeleton_first || kind == skeleton_second)
                {
                    if (identity < packed_.first_virtual || identity == invalid ||
                        identity - packed_.first_virtual >= packed_.first_tree.count)
                        throw std::runtime_error("invalid packed SPQR virtual edge");
                    const auto pair = identity - packed_.first_virtual;
                    edge.virtual_id = identity;
                    edge.twin_tree_node = value(
                        kind == skeleton_first ? packed_.second_tree : packed_.first_tree, pair);
                    edge.twin_edge = value(
                        kind == skeleton_first ? packed_.second_edge : packed_.first_edge, pair);
                }
                else if (kind != skeleton_empty || identity != invalid)
                {
                    throw std::runtime_error("invalid packed SPQR skeleton state");
                }
                return edge;
            }

          private:
            static std::uint64_t value(const SpqrPackedU40Column64 &column, std::uint64_t index)
            {
                return decode_u40(column.low[index], column.high[index]);
            }
            const SkeletonEdge64 *plain_edges_ = nullptr;
            SpqrPackedSkeleton64 packed_{};
            SpqrPackedU40Column64 mapping_{};
            bool packed_edges_ = false;
            bool packed_mapping_ = false;
        };

    }

    void validate_wide_spqr_payload_tree(const SpqrPayloadTree64 *tree,
                                         std::uint64_t source_node_count,
                                         std::uint64_t source_edge_count, std::uint64_t node_count,
                                         const gfa_wide::EdgeColumns &graph)
    {
        validate_graph_projection(source_node_count, source_edge_count, node_count, graph.source,
                                  graph.target, graph.orientation);
        const PayloadTreeColumns view(tree);
        validate_tree_columns(
            view.columns, node_count, graph.source, graph.target, [&](std::uint64_t i)
            { return view.mapping(i); }, [&](std::uint64_t i) { return view.edge(i); });
    }

    template <class Payload, class Edges>
    static void validate_payload(const Payload &data, const Edges &skeleton_edges)
    {
        validate_graph_projection(data.source_node_count, data.source_edge_count, data.node_count,
                                  data.sources, data.targets, data.orientations);
        const auto tree_nodes = data.tree_node_types.size();
        if (data.tree_node_parents.size() != tree_nodes ||
            data.skeleton_node_counts.size() != tree_nodes)
            throw std::runtime_error("invalid wide SPQR tree columns");
        check_offsets(data.tree_child_offsets, tree_nodes, data.tree_children.size(),
                      "invalid wide SPQR child offsets");
        check_offsets(data.skeleton_offsets, tree_nodes, skeleton_edges.size(),
                      "invalid wide SPQR skeleton offsets");
        check_offsets(data.node_mapping_offsets, tree_nodes, data.node_mapping.size(),
                      "invalid wide SPQR node mapping offsets");
        // mapping values come through the accessor below, even when already in u32
        const SpqrPayloadTreeColumns64 columns{
            data.root,
            static_cast<std::uint64_t>(tree_nodes),
            static_cast<std::uint64_t>(data.tree_children.size()),
            static_cast<std::uint64_t>(skeleton_edges.size()),
            static_cast<std::uint64_t>(data.node_mapping.size()),
            data.tree_node_types.data(),
            data.tree_node_parents.data(),
            data.tree_child_offsets.data(),
            data.tree_children.data(),
            data.skeleton_offsets.data(),
            data.node_mapping_offsets.data(),
            nullptr,
            data.skeleton_node_counts.data()};
        validate_tree_columns(
            columns, data.node_count, data.sources, data.targets,
            [&](std::uint64_t i) { return data.node_mapping[static_cast<std::size_t>(i)]; },
            [&](std::uint64_t i) { return skeleton_edges[static_cast<std::size_t>(i)]; });
    }

    void WideSpqrPayload::validate() const
    {
        validate_payload(*this, skeleton_edges);
    }

    void WideSpqrPayload::write(std::ostream &out) const
    {
        validate();
        out.write(magic.data(), magic.size());
        write_number(out, version);
        write_number(out, identity_prefix_projection);
        write_number(out, source_node_count);
        write_number(out, source_edge_count);
        write_number(out, node_count);
        write_number(out, root);
        write_graph(out, sources, targets);
        write_vector(out, orientations);
        write_vector(out, tree_node_types);
        write_vector(out, tree_node_parents);
        write_vector(out, tree_child_offsets);
        write_vector(out, tree_children);
        write_vector(out, skeleton_offsets);
        write_vector(out, skeleton_node_counts);
        write_skeleton_edges(out, skeleton_edges.data(), skeleton_edges.size());
        write_vector(out, node_mapping_offsets);
        write_mapping(out, node_mapping);
    }

    template <class Payload, class ReadEdges>
    static Payload read_payload_tree(std::istream &in, Payload payload, ReadEdges read_edges)
    {
        payload.tree_node_types = read_vector<std::uint8_t>(in);
        payload.tree_node_parents = read_vector<std::uint64_t>(in);
        payload.tree_child_offsets = read_vector<std::uint64_t>(in);
        payload.tree_children = read_vector<std::uint64_t>(in);
        payload.skeleton_offsets = read_vector<std::uint64_t>(in);
        payload.skeleton_node_counts = read_vector<std::uint64_t>(in);
        payload.skeleton_edges = read_edges(in, payload);
        payload.node_mapping_offsets = read_vector<std::uint64_t>(in);
        using Mapping = typename decltype(payload.node_mapping)::value_type;
        payload.node_mapping = read_mapping<Mapping>(in);
        validate_payload(payload, payload.skeleton_edges);
        return payload;
    }

    WideSpqrPayload WideSpqrPayload::read(std::istream &in)
    {
        auto prefix = read_prefix(in, false);
        WideSpqrPayload payload;
        payload.source_node_count = prefix.source_node_count;
        payload.source_edge_count = prefix.source_edge_count;
        payload.node_count = prefix.node_count;
        payload.root = prefix.root;
        payload.sources = std::move(prefix.sources);
        payload.targets = std::move(prefix.targets);
        payload.orientations = std::move(prefix.orientations);
        return read_payload_tree(in, std::move(payload),
                                 [](auto &source, const auto &columns)
                                 {
                                     return read_skeleton_edges(source, columns.skeleton_offsets,
                                                                columns.skeleton_node_counts,
                                                                columns.sources.size());
                                 });
    }

    namespace
    {

        class WidePayloadMemoryBuffer final : public std::streambuf
        {
          public:
            WidePayloadMemoryBuffer(const std::uint8_t *bytes, std::uint64_t size)
            {
                if (!bytes || size > PTRDIFF_MAX)
                    throw std::invalid_argument("invalid wide SPQR shard span");
                auto *first = const_cast<char *>(reinterpret_cast<const char *>(bytes));
                setg(first, first, first + size);
            }

          private:
            pos_type seekoff(off_type offset, std::ios::seekdir dir,
                             std::ios::openmode mode) override
            {
                if (!(mode & std::ios::in))
                    return pos_type(-1);
                const auto size = egptr() - eback();
                const auto base = dir == std::ios::beg   ? 0
                                  : dir == std::ios::cur ? gptr() - eback()
                                  : dir == std::ios::end ? size
                                                         : -1;
                if (base < 0 || offset < -base || offset > size - base)
                    return pos_type(-1);
                setg(eback(), eback() + base + offset, egptr());
                return pos_type(base + offset);
            }
            pos_type seekpos(pos_type pos, std::ios::openmode mode) override
            {
                return seekoff(off_type(pos), std::ios::beg, mode);
            }
        };

        const std::uint8_t *take_mapped_bytes(std::istream &input, const std::uint8_t *bytes,
                                              std::uint64_t count, std::uint64_t width)
        {
            require_bytes(input, count, width);
            const auto position = input.tellg();
            input.seekg(static_cast<std::streamoff>(count * width), std::ios::cur);
            if (!input)
                throw std::runtime_error("truncated mapped wide SPQR payload");
            return bytes + static_cast<std::streamoff>(position);
        }

    }

    WideSkeletonEdgeView WideSkeletonEdgeView::read(std::istream &input, const std::uint8_t *bytes)
    {
        WideSkeletonEdgeView result;
        result.size_ = read_number<std::uint64_t>(input);
        const auto encoding = read_number<std::uint8_t>(input);
        if (encoding == raw_skeleton)
        {
            result.rows_ = take_mapped_bytes(input, bytes, result.size_, 48);
            return result;
        }
        if (encoding != packed_skeleton)
            throw std::runtime_error("unsupported wide SPQR skeleton encoding");

        result.packed_ = true;
        result.first_virtual_ = read_number<std::uint64_t>(input);
        result.pair_count_ = read_number<std::uint64_t>(input);
        if (result.first_virtual_ > u40_max || result.pair_count_ > u40_max - result.first_virtual_)
            throw std::runtime_error("invalid packed SPQR virtual edge range");
        for (auto &column : result.pairs_)
        {
            column.chunk = read_number<std::uint32_t>(input);
            if (column.chunk == 0)
                throw std::runtime_error("invalid packed SPQR chunk size");
            column.bytes = take_mapped_bytes(input, bytes, result.pair_count_, 5);
        }
        result.rows_ = take_mapped_bytes(input, bytes, result.size_, 16);
        return result;
    }

    template <class Mapping>
    MappedWideSpqrPayloadFor<Mapping>
    MappedWideSpqrPayloadFor<Mapping>::read(const std::uint8_t *bytes, std::uint64_t size)
    {
        WidePayloadMemoryBuffer buffer(bytes, size);
        std::istream input(&buffer);
        auto prefix = read_prefix_header<MappedWideSpqrPayloadFor>(input);
        if (prefix.node_count > std::numeric_limits<Mapping>::max())
            throw std::overflow_error("wide SPQR query mapping domain exceeds u32");
        return read_body(input, bytes, std::move(prefix));
    }

    template <class Mapping>
    std::optional<MappedWideSpqrPayloadFor<Mapping>>
    MappedWideSpqrPayloadFor<Mapping>::read_if_mapping_fits(const std::uint8_t *bytes,
                                                            std::uint64_t size)
    {
        WidePayloadMemoryBuffer buffer(bytes, size);
        std::istream input(&buffer);
        auto prefix = read_prefix_header<MappedWideSpqrPayloadFor>(input);
        if (prefix.node_count > std::numeric_limits<Mapping>::max())
            return std::nullopt;
        return read_body(input, bytes, std::move(prefix));
    }

    template <class Mapping>
    MappedWideSpqrPayloadFor<Mapping>
    MappedWideSpqrPayloadFor<Mapping>::read_body(std::istream &input, const std::uint8_t *bytes,
                                                 MappedWideSpqrPayloadFor prefix)
    {
        const auto edges = read_number<std::uint64_t>(input);
        if (edges > std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("wide SPQR graph is too large");
        prefix.sources.size_ = prefix.targets.size_ = edges;
        prefix.sources.source_ = true;
        const auto encoding = read_number<std::uint8_t>(input);
        if (encoding == raw_u64)
        {
            prefix.sources.rows_ = take_mapped_bytes(input, bytes, edges, 8);
            prefix.targets.rows_ = take_mapped_bytes(input, bytes, edges, 8);
        }
        else if (encoding == packed_u40 && edges <= UINT64_MAX / 2)
        {
            const auto chunk = read_number<std::uint32_t>(input);
            if (!chunk)
                throw std::runtime_error("invalid packed SPQR chunk size");
            prefix.sources.chunk_ = prefix.targets.chunk_ = chunk;
            prefix.sources.half_edges_ = prefix.targets.half_edges_ = 2 * edges;
            prefix.sources.rows_ = prefix.targets.rows_ =
                take_mapped_bytes(input, bytes, edges, 10);
        }
        else
            throw std::runtime_error("unsupported wide SPQR graph encoding");
        prefix.orientations.size_ = read_number<std::uint64_t>(input);
        prefix.orientations.rows_ = take_mapped_bytes(input, bytes, prefix.orientations.size_, 1);
        auto result = read_payload_tree(input, std::move(prefix), [&](auto &source, const auto &)
                                        { return WideSkeletonEdgeView::read(source, bytes); });
        if (input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("wide SPQR payload trailing bytes");
        return result;
    }

    template struct MappedWideSpqrPayloadFor<std::uint64_t>;
    template struct MappedWideSpqrPayloadFor<std::uint32_t>;

    bool is_wide_spqr_payload(std::istream &in)
    {
        const std::streampos position = in.tellg();
        if (position == std::streampos(-1))
            return false;

        std::array<char, magic.size()> file_magic{};
        in.read(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
        const bool matches = in && file_magic == magic;
        in.clear();
        in.seekg(position);
        return in && matches;
    }

    WideSpqrGraph read_wide_spqr_graph(std::istream &in)
    {
        WideSpqrPrefix prefix = read_prefix(in, true);
        WideSpqrGraph graph;
        graph.source_node_count = prefix.source_node_count;
        graph.source_edge_count = prefix.source_edge_count;
        graph.node_count = prefix.node_count;
        graph.sources = std::move(prefix.sources);
        graph.targets = std::move(prefix.targets);
        graph.orientations = std::move(prefix.orientations);
        return graph;
    }

    WideSpqrPayload make_wide_spqr_payload(const SpqrTree64 *tree, std::uint64_t node_count,
                                           std::vector<std::uint64_t> sources,
                                           std::vector<std::uint64_t> targets,
                                           std::vector<std::uint8_t> orientations)
    {
        if (tree == nullptr)
            throw std::invalid_argument("null wide SPQR tree");

        std::uint64_t tree_nodes = 0;
        std::uint64_t children = 0;
        std::uint64_t skeleton_edges = 0;
        spqr_tree_get_sizes_u64(tree, &tree_nodes, &children, &skeleton_edges);
        if (tree_nodes > std::numeric_limits<std::size_t>::max() ||
            tree_nodes == std::numeric_limits<std::size_t>::max() ||
            children > std::numeric_limits<std::size_t>::max() ||
            skeleton_edges > std::numeric_limits<std::size_t>::max())
        {
            throw std::overflow_error("wide SPQR tree exceeds addressable memory");
        }

        WideSpqrPayload payload;
        payload.source_node_count = node_count;
        payload.source_edge_count = sources.size();
        payload.node_count = node_count;
        payload.root = spqr_tree_root_u64(tree);
        payload.sources = std::move(sources);
        payload.targets = std::move(targets);
        payload.orientations = std::move(orientations);
        const std::uint64_t *raw_parents = spqr_tree_node_parents_raw_u64(tree);
        const std::uint64_t *raw_children_offsets = spqr_tree_children_offsets_raw_u64(tree);
        std::uint64_t raw_children_size = 0;
        const std::uint64_t *raw_children = spqr_tree_children_raw_u64(tree, &raw_children_size);
        const std::uint64_t *raw_skeleton_offsets = spqr_tree_skeleton_offsets_raw_u64(tree);
        std::uint64_t raw_edge_size = 0;
        const SkeletonEdge64 *raw_skeleton_edges =
            spqr_tree_skeleton_edges_raw_u64(tree, &raw_edge_size);
        const std::uint64_t *raw_mapping_offsets = nullptr;
        const std::uint64_t *raw_mapping = nullptr;
        std::uint64_t raw_mapping_size = 0;
        spqr_tree_node_mapping_raw_u64(tree, &raw_mapping_offsets, &raw_mapping, &raw_mapping_size);
        const std::uint64_t *raw_skeleton_nodes = spqr_tree_skeleton_num_nodes_raw_u64(tree);
        const std::uint8_t *raw_types = spqr_tree_node_types_raw_u64(tree);
        if (raw_children_size != children || raw_edge_size != skeleton_edges ||
            (tree_nodes != 0 &&
             (!raw_types || !raw_parents || !raw_children_offsets || !raw_skeleton_offsets ||
              !raw_mapping_offsets || !raw_skeleton_nodes)) ||
            (children != 0 && !raw_children) || (skeleton_edges != 0 && !raw_skeleton_edges) ||
            (raw_mapping_size != 0 && !raw_mapping))
        {
            throw std::runtime_error("wide SPQR raw columns are incomplete");
        }

        payload.tree_node_types.assign(raw_types, raw_types + tree_nodes);
        payload.tree_node_parents.assign(raw_parents, raw_parents + tree_nodes);
        payload.tree_child_offsets.assign(raw_children_offsets,
                                          raw_children_offsets + tree_nodes + 1);
        if (children != 0)
        {
            payload.tree_children.assign(raw_children, raw_children + children);
        }
        payload.skeleton_offsets.assign(raw_skeleton_offsets,
                                        raw_skeleton_offsets + tree_nodes + 1);
        payload.skeleton_edges.reserve(skeleton_edges);
        for (std::uint64_t i = 0; i < skeleton_edges; ++i)
        {
            const auto &edge = raw_skeleton_edges[i];
            payload.skeleton_edges.push_back({edge.src, edge.dst, edge.real_edge, edge.virtual_id,
                                              edge.twin_tree_node, edge.twin_edge_idx});
        }
        payload.node_mapping_offsets.assign(raw_mapping_offsets,
                                            raw_mapping_offsets + tree_nodes + 1);
        if (raw_mapping_size != 0)
        {
            payload.node_mapping.assign(raw_mapping, raw_mapping + raw_mapping_size);
        }
        payload.skeleton_node_counts.assign(raw_skeleton_nodes, raw_skeleton_nodes + tree_nodes);
        payload.validate();
        return payload;
    }

    WideSpqrPayload make_wide_spqr_payload_from_payload_tree(const SpqrPayloadTree64 *tree,
                                                             std::uint64_t source_node_count,
                                                             std::uint64_t source_edge_count,
                                                             std::uint64_t node_count,
                                                             std::vector<std::uint64_t> sources,
                                                             std::vector<std::uint64_t> targets,
                                                             std::vector<std::uint8_t> orientations)
    {
        if (tree == nullptr || source_node_count > node_count ||
            source_edge_count > sources.size() || sources.size() != targets.size() ||
            sources.size() != orientations.size())
        {
            throw std::invalid_argument("invalid wide SPQR payload");
        }

        SpqrPayloadTreeColumns64 columns{};
        if (!spqr_payload_tree_columns_u64(tree, &columns) ||
            columns.tree_nodes == std::numeric_limits<std::uint64_t>::max() ||
            columns.tree_nodes > std::numeric_limits<std::size_t>::max() ||
            columns.children > std::numeric_limits<std::size_t>::max() ||
            columns.skeleton_edges > std::numeric_limits<std::size_t>::max() ||
            columns.node_mapping > std::numeric_limits<std::size_t>::max() ||
            (columns.tree_nodes != 0 &&
             (!columns.node_types || !columns.node_parents || !columns.children_offsets ||
              !columns.skeleton_offsets || !columns.node_mapping_offsets ||
              !columns.skeleton_num_nodes)))
        {
            throw std::runtime_error("wide SPQR payload columns are incomplete");
        }

        WideSpqrPayload payload;
        payload.source_node_count = source_node_count;
        payload.source_edge_count = source_edge_count;
        payload.node_count = node_count;
        payload.root = columns.root;
        payload.sources = std::move(sources);
        payload.targets = std::move(targets);
        payload.orientations = std::move(orientations);
        if (columns.tree_nodes != 0)
        {
            payload.tree_node_types.assign(columns.node_types,
                                           columns.node_types + columns.tree_nodes);
            payload.tree_node_parents.assign(columns.node_parents,
                                             columns.node_parents + columns.tree_nodes);
            payload.tree_child_offsets.assign(columns.children_offsets,
                                              columns.children_offsets + columns.tree_nodes + 1);
            payload.skeleton_offsets.assign(columns.skeleton_offsets,
                                            columns.skeleton_offsets + columns.tree_nodes + 1);
            payload.skeleton_node_counts.assign(columns.skeleton_num_nodes,
                                                columns.skeleton_num_nodes + columns.tree_nodes);
            payload.node_mapping_offsets.assign(columns.node_mapping_offsets,
                                                columns.node_mapping_offsets + columns.tree_nodes +
                                                    1);
        }
        if (columns.children != 0)
        {
            payload.tree_children.assign(columns.child_nodes,
                                         columns.child_nodes + columns.children);
        }
        payload.skeleton_edges.resize(static_cast<std::size_t>(columns.skeleton_edges));
        constexpr std::uint64_t chunk_size = 1u << 20;
        for (std::uint64_t first = 0; first < columns.skeleton_edges; first += chunk_size)
        {
            const std::uint64_t count = std::min(chunk_size, columns.skeleton_edges - first);
            if (!spqr_payload_tree_copy_skeleton_edges_u64(
                    tree, first,
                    reinterpret_cast<SkeletonEdge64 *>(payload.skeleton_edges.data() +
                                                       static_cast<std::size_t>(first)),
                    count))
            {
                throw std::runtime_error("cannot read wide SPQR skeleton edges");
            }
        }
        payload.node_mapping.resize(static_cast<std::size_t>(columns.node_mapping));
        for (std::uint64_t first = 0; first < columns.node_mapping; first += chunk_size)
        {
            const std::uint64_t count = std::min(chunk_size, columns.node_mapping - first);
            if (!spqr_payload_tree_copy_node_mapping_u64(
                    tree, first, payload.node_mapping.data() + static_cast<std::size_t>(first),
                    count))
            {
                throw std::runtime_error("cannot read wide SPQR node mapping");
            }
        }
        payload.validate();
        return payload;
    }

    template <class EdgeWriter>
    void write_wide_spqr_payload_impl(std::ostream &out, const SpqrTree64 *tree,
                                      std::uint64_t source_node_count,
                                      std::uint64_t source_edge_count, std::uint64_t node_count,
                                      std::uint64_t edge_count,
                                      const std::vector<std::uint8_t> &orientations,
                                      EdgeWriter &&write_edges)
    {
        if (tree == nullptr || source_node_count > node_count || source_edge_count > edge_count ||
            edge_count != orientations.size())
        {
            throw std::invalid_argument("invalid wide SPQR payload");
        }

        std::uint64_t tree_nodes = 0;
        std::uint64_t children = 0;
        std::uint64_t skeleton_edge_count = 0;
        spqr_tree_get_sizes_u64(tree, &tree_nodes, &children, &skeleton_edge_count);
        if (tree_nodes == std::numeric_limits<std::uint64_t>::max())
        {
            throw std::overflow_error("wide SPQR tree has too many nodes");
        }
        std::uint64_t raw_children_size = 0;
        std::uint64_t raw_edge_size = 0;
        std::uint64_t mapping_size = 0;
        const auto *types = spqr_tree_node_types_raw_u64(tree);
        const auto *parents = spqr_tree_node_parents_raw_u64(tree);
        const auto *child_offsets = spqr_tree_children_offsets_raw_u64(tree);
        const auto *child_nodes = spqr_tree_children_raw_u64(tree, &raw_children_size);
        const auto *skeleton_offsets = spqr_tree_skeleton_offsets_raw_u64(tree);
        const auto *skeleton_edges = spqr_tree_skeleton_edges_raw_u64(tree, &raw_edge_size);
        const std::uint64_t *mapping_offsets = nullptr;
        const std::uint64_t *mapping = nullptr;
        spqr_tree_node_mapping_raw_u64(tree, &mapping_offsets, &mapping, &mapping_size);
        const auto *skeleton_nodes = spqr_tree_skeleton_num_nodes_raw_u64(tree);
        if (raw_children_size != children || raw_edge_size != skeleton_edge_count ||
            (tree_nodes != 0 && (!types || !parents || !child_offsets || !skeleton_offsets ||
                                 !mapping_offsets || !skeleton_nodes)) ||
            (children != 0 && !child_nodes) || (skeleton_edge_count != 0 && !skeleton_edges) ||
            (mapping_size != 0 && !mapping))
        {
            throw std::runtime_error("wide SPQR raw columns are incomplete");
        }

        out.write(magic.data(), magic.size());
        write_number(out, version);
        write_number(out, identity_prefix_projection);
        write_number(out, source_node_count);
        write_number(out, source_edge_count);
        write_number(out, node_count);
        write_number(out, spqr_tree_root_u64(tree));
        write_edges(out, edge_count);
        write_vector(out, orientations);
        write_column(out, types, tree_nodes);
        write_column(out, parents, tree_nodes);
        write_column(out, child_offsets, tree_nodes + 1);
        write_column(out, child_nodes, children);
        write_column(out, skeleton_offsets, tree_nodes + 1);
        write_column(out, skeleton_nodes, tree_nodes);
        write_skeleton_edges(out, skeleton_edges, skeleton_edge_count);
        write_column(out, mapping_offsets, tree_nodes + 1);
        write_number(out, mapping_size);
        write_number(out, raw_u64);
        write_values(out, mapping, mapping_size);
    }

    void write_wide_spqr_payload(std::ostream &out, const SpqrTree64 *tree,
                                 std::uint64_t node_count,
                                 const std::vector<std::uint64_t> &sources,
                                 const std::vector<std::uint64_t> &targets,
                                 const std::vector<std::uint8_t> &orientations)
    {
        if (sources.size() != targets.size())
        {
            throw std::invalid_argument("invalid wide SPQR payload");
        }
        write_wide_spqr_payload_impl(
            out, tree, node_count, sources.size(), node_count, sources.size(), orientations,
            [&](std::ostream &payload, std::uint64_t) { write_graph(payload, sources, targets); });
    }

    std::streampos write_wide_spqr_payload_prefix_from_graph(
        std::ostream &out, const SpqrGraphFFI64 *graph, std::uint64_t source_node_count,
        std::uint64_t source_edge_count, std::uint64_t node_count,
        const std::vector<std::uint8_t> &orientations)
    {
        if (graph == nullptr || source_node_count > node_count)
        {
            throw std::invalid_argument("invalid wide SPQR payload");
        }
        const std::uint64_t edge_count = spqr_graph_num_edges_u64(graph);
        if (source_edge_count > edge_count || edge_count != orientations.size())
        {
            throw std::invalid_argument("invalid wide SPQR payload");
        }

        out.write(magic.data(), magic.size());
        write_number(out, version);
        write_number(out, identity_prefix_projection);
        write_number(out, source_node_count);
        write_number(out, source_edge_count);
        write_number(out, node_count);
        const std::streampos root_position = out.tellp();
        if (root_position == std::streampos(-1))
        {
            throw std::runtime_error("cannot write wide SPQR payload");
        }
        write_number<std::uint64_t>(out, 0);
        write_graph(out, graph, edge_count);
        write_vector(out, orientations);
        return root_position;
    }

    namespace
    {
        void write_payload_tree_columns(std::ostream &out, const SpqrPayloadTree64 *tree,
                                        const SpqrPayloadTreeColumns64 &columns,
                                        const SpqrPayloadWriterView64 *owned_view = nullptr,
                                        SpqrPayloadWriter64 *owner = nullptr)
        {
            write_column(out, columns.node_types, columns.tree_nodes);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_TYPES);
            write_column(out, columns.node_parents, columns.tree_nodes);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_PARENTS);
            write_column(out, columns.children_offsets, columns.tree_nodes + 1);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_CHILD_OFFSETS);
            write_column(out, columns.child_nodes, columns.children);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_CHILDREN);
            write_column(out, columns.skeleton_offsets, columns.tree_nodes + 1);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_SKELETON_OFFSETS);
            write_column(out, columns.skeleton_num_nodes, columns.tree_nodes);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_SKELETON_NODES);

            SpqrPackedSkeleton64 packed_edges{};
            const SkeletonEdge64 *plain_edges = owned_view != nullptr
                                                    ? owned_view->plain_skeleton
                                                    : spqr_payload_tree_skeleton_edges_u64(tree);
            const bool has_packed =
                owned_view != nullptr
                    ? (packed_edges = owned_view->packed_skeleton, (owned_view->flags & 1u) != 0u)
                    : spqr_payload_tree_packed_skeleton_u64(tree, &packed_edges);
            const bool direct_packed = has_packed && packed_skeleton_fits(packed_edges);
            if (direct_packed)
            {
                write_skeleton_edges(out, packed_edges, columns.skeleton_edges, owner);
            }
            else
            {
                if (plain_edges != nullptr)
                {
                    write_skeleton_edges(out, plain_edges, columns.skeleton_edges);
                }
                else
                {
                    write_number(out, columns.skeleton_edges);
                    write_number(out, raw_skeleton);
                    constexpr std::uint64_t chunk_size = 1u << 20;
                    std::vector<SkeletonEdge64> edges;
                    for (std::uint64_t first = 0; first < columns.skeleton_edges;
                         first += chunk_size)
                    {
                        const std::uint64_t count =
                            std::min(chunk_size, columns.skeleton_edges - first);
                        edges.resize(static_cast<std::size_t>(count));
                        const bool copied = owner != nullptr
                                                ? spqr_payload_writer_copy_skeleton_edges_u64(
                                                      owner, first, edges.data(), count)
                                                : spqr_payload_tree_copy_skeleton_edges_u64(
                                                      tree, first, edges.data(), count);
                        if (!copied)
                        {
                            throw std::runtime_error("cannot read compact SPQR skeleton edges");
                        }
                        write_raw_edges(out, edges.data(), count);
                    }
                }
            }
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_SKELETON_EDGES);
            if (!direct_packed)
            {
                // The fallback that unpacks the tree still needs the twin columns while decoding
                for (std::uint32_t column = SPQR_PAYLOAD_WRITE_FIRST_TREE;
                     column <= SPQR_PAYLOAD_WRITE_SECOND_EDGE; ++column)
                {
                    release_payload_column(owner, column);
                }
            }

            write_column(out, columns.node_mapping_offsets, columns.tree_nodes + 1);
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_MAPPING_OFFSETS);
            write_number(out, columns.node_mapping);
            SpqrPackedU40Column64 packed_mapping{};
            const bool has_packed_mapping =
                owned_view != nullptr
                    ? (packed_mapping = owned_view->packed_mapping, (owned_view->flags & 2u) != 0u)
                    : spqr_payload_tree_node_mapping_u40(tree, &packed_mapping);
            if (has_packed_mapping)
            {
                write_number(out, packed_u40);
                write_packed_column(out, packed_mapping, columns.node_mapping);
            }
            else
            {
                write_number(out, raw_u64);
                if (columns.node_mapping_values != nullptr)
                {
                    write_values(out, columns.node_mapping_values, columns.node_mapping);
                }
                else
                {
                    constexpr std::uint64_t chunk_size = 1u << 20;
                    std::vector<std::uint64_t> mapping;
                    for (std::uint64_t first = 0; first < columns.node_mapping; first += chunk_size)
                    {
                        const std::uint64_t count =
                            std::min(chunk_size, columns.node_mapping - first);
                        mapping.resize(static_cast<std::size_t>(count));
                        const bool copied = owner != nullptr
                                                ? spqr_payload_writer_copy_node_mapping_u64(
                                                      owner, first, mapping.data(), count)
                                                : spqr_payload_tree_copy_node_mapping_u64(
                                                      tree, first, mapping.data(), count);
                        if (!copied)
                        {
                            throw std::runtime_error("cannot read compact SPQR node mapping");
                        }
                        write_values(out, mapping.data(), count);
                    }
                }
            }
            release_payload_column(owner, SPQR_PAYLOAD_WRITE_MAPPING);
        }

        void finish_payload_prefix(std::ostream &out, const SpqrPayloadTreeColumns64 &columns,
                                   std::streampos root_position)
        {
            if (columns.tree_nodes == std::numeric_limits<std::uint64_t>::max())
            {
                throw std::overflow_error("wide SPQR payload has too many tree nodes");
            }
            if ((columns.tree_nodes != 0 &&
                 (!columns.node_types || !columns.node_parents || !columns.children_offsets ||
                  !columns.skeleton_offsets || !columns.node_mapping_offsets ||
                  !columns.skeleton_num_nodes)) ||
                (columns.children != 0 && !columns.child_nodes))
            {
                throw std::runtime_error("wide SPQR payload columns are incomplete");
            }

            const std::streampos end = out.tellp();
            if (end == std::streampos(-1))
            {
                throw std::runtime_error("cannot write wide SPQR payload");
            }
            out.seekp(root_position);
            if (!out)
                throw std::runtime_error("cannot write wide SPQR payload");
            write_number(out, columns.root);
            out.seekp(end);
            if (!out)
                throw std::runtime_error("cannot write wide SPQR payload");
        }
    }

    void finish_wide_spqr_payload_from_graph(std::ostream &out, const SpqrPayloadTree64 *tree,
                                             std::streampos root_position)
    {
        if (tree == nullptr)
            throw std::invalid_argument("invalid wide SPQR payload");
        SpqrPayloadTreeColumns64 columns{};
        if (!spqr_payload_tree_columns_u64(tree, &columns))
        {
            throw std::runtime_error("wide SPQR payload columns are incomplete");
        }
        finish_payload_prefix(out, columns, root_position);
        write_payload_tree_columns(out, tree, columns);
    }

    void finish_wide_spqr_payload_from_graph_consuming(std::ostream &out,
                                                       SpqrPayloadResult64 *result,
                                                       std::streampos root_position)
    {
        const std::unique_ptr<SpqrPayloadWriter64, decltype(&spqr_payload_writer_free_u64)> owner{
            spqr_payload_result_into_writer_u64(result), spqr_payload_writer_free_u64};
        if (!owner)
            throw std::invalid_argument("invalid wide SPQR payload");
        SpqrPayloadWriterView64 view{};
        if (!spqr_payload_writer_view_u64(owner.get(), &view))
        {
            throw std::runtime_error("wide SPQR payload columns are incomplete");
        }
        finish_payload_prefix(out, view.columns, root_position);
        write_payload_tree_columns(out, nullptr, view.columns, &view, owner.get());
    }

    void write_validated_wide_spqr_payload_tree(std::ostream &out, const SpqrPayloadTree64 *tree,
                                                std::uint64_t source_node_count,
                                                std::uint64_t source_edge_count,
                                                std::uint64_t node_count,
                                                const gfa_wide::EdgeColumns &graph)
    {
        SpqrPayloadTreeColumns64 columns{};
        if (!spqr_payload_tree_columns_u64(tree, &columns) || columns.tree_nodes == 0 ||
            columns.tree_nodes == std::numeric_limits<std::uint64_t>::max() ||
            columns.root >= columns.tree_nodes || source_node_count > node_count ||
            source_edge_count > graph.source.size() || graph.source.size() != graph.target.size() ||
            graph.source.size() != graph.orientation.size())
        {
            throw std::invalid_argument("invalid retained wide SPQR payload");
        }
        out.write(magic.data(), magic.size());
        write_number(out, version);
        write_number(out, identity_prefix_projection);
        write_number(out, source_node_count);
        write_number(out, source_edge_count);
        write_number(out, node_count);
        write_number(out, columns.root);
        write_graph(out, graph, node_count);
        write_vector(out, graph.orientation);
        write_payload_tree_columns(out, tree, columns);
    }

}

// Checks the graph structure data that queries read, and frees the traversal arrays once they are not needed.
namespace spqr_partition_index::topology_view
{
    namespace
    {
        [[noreturn]] void fail(std::string_view what)
        {
            throw std::runtime_error(std::string("invalid TOPOLOGY section: ") + std::string(what));
        }
        bool is_little_endian() noexcept
        {
            const std::uint16_t one = 1;
            return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
        }
        std::uint64_t count(std::size_t value, std::string_view what)
        {
            if (value > static_cast<std::size_t>(UINT64_MAX))
                fail(what);
            return static_cast<std::uint64_t>(value);
        }
        std::uint64_t multiply(std::uint64_t a, std::uint64_t b, std::string_view what)
        {
            if (a && b > UINT64_MAX / a)
                fail(what);
            return a * b;
        }
        void validate_range(std::uint64_t begin, std::uint64_t end, std::uint64_t size,
                            std::string_view what)
        {
            if (begin > end || end > size)
                fail(what);
        }
        struct InputLocation
        {
            const QueryBorrowedBlockInput *borrowed = nullptr;
            std::uint64_t owned_index = 0u;
        };
        InputLocation input_location(const QueryTopologyData64 &data, std::uint64_t index)
        {
            auto next = std::upper_bound(
                data.borrowed_input_edges.begin(), data.borrowed_input_edges.end(), index,
                [](std::uint64_t value, const QueryBorrowedBlockInput &block)
                { return value < block.begin; });
            if (next == data.borrowed_input_edges.begin())
                return {nullptr, index};
            const auto &previous = *--next;
            if (index < previous.end)
                return {&previous, 0u};
            return {nullptr, index - previous.preceding_borrowed - (previous.end - previous.begin)};
        }
        // A mismatch here means the traversal columns were already freed
        void require_traversal_csr(const QueryTopologyData64 &data,
                                   const QueryTopologyLogicalHeader64 &header)
        {
            if (data.csr_offsets.size() != header.node_count + 1u ||
                data.csr_neighbors.size() != header.arc_count ||
                data.csr_signs.size() != header.arc_count)
                fail("64-bit query traversal CSR was released after the last kernel");
        }
        void require_degree_columns(const QueryTopologyData64 &data,
                                    const QueryTopologyLogicalHeader64 &header)
        {
            if (((header.flags & has_block_node_degree_codes_flag) != 0u &&
                 data.block_node_degree_codes.size() != data.block_nodes.size()) ||
                (!data.exact_degree_counts.empty() &&
                 data.exact_degree_counts.size() != 2u * data.block_nodes.size()))
                fail("64-bit query block degree columns were released after the last kernel");
        }
        void validate_topology_view_structure(const QueryTopologyData64 &data)
        {
            if (!is_little_endian())
            {
                throw std::runtime_error("TOPOLOGY requires a little-endian host");
            }
            if ((data.flags & ~known_header_flags) != 0)
                fail("header flags");

            const std::uint64_t component_count = count(data.components.size(), "component count");
            const std::uint64_t node_count = count(data.nodes.size(), "node count");
            const std::uint64_t edge_count = data.input_edge_count();
            const std::uint64_t arc_count = count(data.csr_neighbors.size(), "arc count");
            const std::uint64_t block_count = count(data.blocks.size(), "block count");
            const std::uint64_t block_nodes = count(data.block_nodes.size(), "block nodes");
            const std::uint64_t cuts = count(data.cuts.size(), "cuts");
            const std::uint64_t cut_incidences =
                count(data.cut_incidences.size(), "cut incidences");

            if (node_count >= invalid_id || block_count >= invalid_id ||
                component_count >= invalid_id || data.shard_index != UINT64_MAX ||
                data.shard_offset != 0u || data.shard_size != 0u)
            {
                fail("64-bit query identifier/storage domain");
            }

            if (data.csr_offsets.size() != data.nodes.size() + 1u || data.csr_offsets.empty() ||
                data.csr_offsets.front() != 0 || data.csr_offsets.back() != arc_count ||
                data.csr_signs.size() != arc_count ||
                arc_count != multiply(edge_count, 2, "CSR arc count"))
            {
                fail("CSR columns");
            }
            const auto &endpoints = data.owned_input_endpoints();
            if (data.block_input_orientations.size() != endpoints.size())
                fail("block input columns");
            std::uint64_t borrowed_count = 0u, previous_end = 0u;
            std::uint32_t previous_block = 0u;
            bool first_borrowed = true;
            for (const auto &input : data.borrowed_input_edges)
            {
                if (input.block >= data.blocks.size() ||
                    (!first_borrowed && input.block <= previous_block) ||
                    input.begin < previous_end || input.begin >= input.end ||
                    input.preceding_borrowed != borrowed_count ||
                    input.sources.size() != input.end - input.begin ||
                    input.targets.size() != input.sources.size() ||
                    input.orientations.size() != input.sources.size() ||
                    !input.sources.jointly_readable(input.targets, input.orientations))
                    fail("borrowed input catalogue");
                const auto &block = data.blocks[input.block];
                if (block.input_edge_begin != input.begin || block.input_edge_end != input.end)
                    fail("borrowed input block binding");
                if (input.end - input.begin > UINT64_MAX - borrowed_count)
                    fail("borrowed input count overflow");
                borrowed_count += input.end - input.begin;
                previous_end = input.end;
                previous_block = input.block;
                first_borrowed = false;
            }
            if (borrowed_count > UINT64_MAX - endpoints.size() ||
                endpoints.size() + borrowed_count != edge_count)
                fail("borrowed input count");
            if (!data.exact_degree_counts.empty() &&
                data.exact_degree_counts.size() != multiply(block_nodes, 2, "exact degrees"))
                fail("exact degree columns");
            for (const auto &item : data.exact_degree_overflow)
            {
                if (item.first >= data.exact_degree_counts.size() ||
                    data.exact_degree_counts[item.first] != UINT8_MAX || item.second < UINT8_MAX ||
                    item.second > arc_count)
                    fail("exact degree overflow entry");
            }
            if (data.snarl_loop_bits.size() > block_nodes / 64u + (block_nodes % 64u != 0u) ||
                (!data.snarl_loop_adjustments.empty() && data.exact_degree_counts.empty()))
                fail("legacy loop degree shape");
            const auto read_degree = [&](std::uint64_t index)
            {
                const auto value = data.exact_degree_counts[index];
                return value == UINT8_MAX ? data.exact_degree_overflow.at(index)
                                          : std::uint64_t(value);
            };
            for (const auto &item : data.snarl_loop_adjustments)
            {
                const auto local = item.first;
                const auto delta = item.second;
                if (local >= block_nodes || local / 64u >= data.snarl_loop_bits.size() ||
                    ((data.snarl_loop_bits[local / 64u] >> (local % 64u)) & 1u) == 0u ||
                    delta == std::numeric_limits<std::int64_t>::min())
                    fail("legacy loop degree entry");
                const auto plus = read_degree(2u * local), minus = read_degree(2u * local + 1u);
                if (delta >= 0)
                {
                    const auto amount = static_cast<std::uint64_t>(delta);
                    if (minus < amount || plus > UINT64_MAX - amount)
                        fail("legacy loop degree adjustment");
                }
                else
                {
                    const auto amount = static_cast<std::uint64_t>(-delta);
                    if (plus < amount || minus > UINT64_MAX - amount)
                        fail("legacy loop degree adjustment");
                }
            }
            if (bool(data.flags & has_self_loop_incidences_flag) != !data.loops.empty())
                fail("loop catalogue flag");
            const bool has_block_node_degrees =
                (data.flags & has_block_node_degree_codes_flag) != 0;
            if (has_block_node_degrees)
            {
                if (data.block_node_degree_codes.size() != data.block_nodes.size())
                {
                    fail("block node degree column");
                }
            }
            else if (!data.block_node_degree_codes.empty())
            {
                fail("unexpected block node degree column");
            }

            const bool has_snarl_ready_metadata =
                (data.flags & has_snarl_ready_node_metadata_flag) != 0;
            std::uint64_t flagged_cuts = 0u;
            for (const auto flags : data.nodes)
            {
                if ((flags & ~allowed_node_flags) != 0)
                    fail("node flags");
                flagged_cuts += (flags & node_cut_flag) != 0u;
            }
            if (flagged_cuts != cuts ||
                data.cut_node_metadata.size() != (has_snarl_ready_metadata ? cuts : 0u))
                fail("cut node metadata column");
            for (const auto metadata : data.cut_node_metadata)
            {
                if (has_snarl_ready_metadata)
                {
                    if ((metadata & node_snarl_ready_valid_mask) == 0)
                    {
                        fail("snarl-ready node metadata missing");
                    }
                    const std::uint32_t bad_class = (metadata & node_snarl_ready_bad_class_mask) >>
                                                    node_snarl_ready_bad_class_shift;
                    if (bad_class > 2u)
                        fail("snarl-ready node bad class");
                }
                else if (metadata != 0)
                {
                    fail("reserved node metadata");
                }
            }
            for (std::uint64_t from = 0; from < node_count; ++from)
            {
                const auto first = data.csr_offsets[from], last = data.csr_offsets[from + 1u];
                validate_range(first, last, arc_count, "CSR offsets");
                for (auto i = first; i < last; ++i)
                {
                    const auto neighbor = data.csr_neighbors[i];
                    const auto flags = data.csr_signs[i] >> 2u;
                    const bool loop =
                        flags == arc_self_loop_first_flag || flags == arc_self_loop_second_flag;
                    if (neighbor >= node_count || (neighbor == from ? !loop : flags != 0u))
                        fail("signed CSR incidence");
                }
            }
            for (const TopologyComponentRecord &component : data.components)
            {
                validate_range(component.node_begin, component.node_end, node_count,
                               "component nodes");
                validate_range(component.edge_begin, component.edge_end, edge_count,
                               "component edges");
                validate_range(component.block_begin, component.block_end, block_count,
                               "component blocks");
                validate_range(component.cut_begin, component.cut_end, cuts, "component cuts");
            }
            std::size_t loop_index = 0;
            std::uint64_t next_edge = 0;
            for (std::size_t i = 0; i < data.blocks.size(); ++i)
            {
                const TopologyBlockRecord &block = data.blocks[i];
                if (block.block != i || block.component >= component_count)
                    fail("block identity");
                validate_range(block.node_begin, block.node_end, block_nodes, "block nodes");
                const std::uint64_t local_nodes = block.node_end - block.node_begin;
                validate_range(block.input_edge_begin, block.input_edge_end, edge_count,
                               "block input edges");
                if (block.input_edge_begin != next_edge)
                    fail("block input edge order");
                next_edge = block.input_edge_end;
                for (std::uint64_t j = block.node_begin; j != block.node_end; ++j)
                {
                    if (data.block_nodes[static_cast<std::size_t>(j)] >= node_count)
                    {
                        fail("block node");
                    }
                }
                const auto input = query_block_input_edges(data, block);
                for (std::uint64_t j = 0; j != input.size; ++j)
                {
                    const auto row = input.at(j);
                    const auto endpoint = row.endpoints;
                    if (endpoint.source >= local_nodes || endpoint.target >= local_nodes)
                    {
                        fail("block input endpoints");
                    }
                    const auto orientation = row.orientation;
                    if (orientation > 3u)
                        fail("64-bit query input orientation");
                    if (endpoint.source == endpoint.target)
                    {
                        if (loop_index >= data.loops.size())
                            fail("missing loop record");
                        const auto &loop = data.loops[loop_index++];
                        if (loop.node != data.block_nodes[block.node_begin + endpoint.source] ||
                            loop.orientation != orientation)
                            fail("loop catalogue order");
                    }
                }
                if (has_block_node_degrees)
                {
                    for (std::uint64_t j = block.node_begin; j != block.node_end; ++j)
                    {
                        const std::uint8_t code =
                            data.block_node_degree_codes[static_cast<std::size_t>(j)];
                        if ((code & static_cast<std::uint8_t>(~0x0fu)) != 0u)
                        {
                            fail("block node degree code");
                        }
                    }
                }
            }
            if (next_edge != edge_count || loop_index != data.loops.size())
                fail("incomplete input edge or loop catalogue");
            std::uint32_t previous_cut = 0u;
            bool first_cut = true;
            for (const TopologyCutRecord &cut : data.cuts)
            {
                if (cut.node >= node_count || cut.component >= component_count)
                    fail("cut identity");
                if ((!first_cut && cut.node <= previous_cut) ||
                    (data.nodes[cut.node] & node_cut_flag) == 0u)
                    fail("cut node order or flags");
                previous_cut = cut.node;
                first_cut = false;
                validate_range(cut.incidence_begin, cut.incidence_end, cut_incidences,
                               "cut incidences");
            }
            for (const TopologyCutIncidenceRecord &incidence : data.cut_incidences)
            {
                if (incidence.block >= block_count)
                    fail("cut incidence block");
                const TopologyBlockRecord &block =
                    data.blocks[static_cast<std::size_t>(incidence.block)];
                const std::uint64_t local_nodes = block.node_end - block.node_begin;
                if (incidence.block_local >= local_nodes)
                    fail("cut incidence local node");
            }
        }

    }

    QueryMappedTopologyView64
    QueryMappedTopologyView64::bind_borrowed(const MappedTopologyView &physical)
    {
        if (!physical.valid() || !physical.physical_binding())
            fail("64-bit query borrowed owner must be physical");
        QueryMappedTopologyView64 view;
        view.backing_ = physical;
        view.counts_ = physical.counts();
        const auto &h = physical.header();
        view.header_ = {h.flags,      h.component_count,     h.node_count,
                        h.edge_count, h.block_count,         h.arc_count,
                        h.cut_count,  h.cut_incidence_count, h.shard_index};
        return view;
    }

    QueryMappedTopologyView64
    QueryMappedTopologyView64::bind_owned_once(const QueryTopologyData64 &data,
                                               const LiveTopologyLogicalBinding &binding)
    {
        return bind_owned_once(data, binding, {});
    }

    QueryMappedTopologyView64 QueryMappedTopologyView64::bind_owned_once(
        const QueryTopologyData64 &data, const LiveTopologyLogicalBinding &binding,
        const QueryMappedGlobalNodeColumn &mapped_global_nodes)
    {
        validate_topology_view_structure(data);
        if (binding.shard_index == UINT64_MAX ||
            data.components.size() != binding.counts.components ||
            data.nodes.size() != binding.counts.nodes ||
            data.input_edge_count() != binding.counts.edges ||
            data.blocks.size() != binding.counts.blocks)
            fail("owned logical binding");
        const auto mapping = binding.local_to_global;
        if ((mapping.size && (mapping.size != data.nodes.size() || !mapping.data)) ||
            (!mapping.size && mapping.data))
            fail("owned mapping binding");
        const bool mapped =
            mapped_global_nodes.data || mapped_global_nodes.size || mapped_global_nodes.word_bytes;
        if (mapped)
        {
            if (!mapping.empty() || !mapped_global_nodes.data ||
                mapped_global_nodes.size != data.nodes.size() ||
                (mapped_global_nodes.word_bytes != 4u && mapped_global_nodes.word_bytes != 8u))
                fail("owned mapping binding");
            for (std::uint64_t i = 0; i != mapped_global_nodes.size; ++i)
                if (mapped_global_nodes.at(i) >= binding.global_node_count)
                    fail("owned mapping range");
            detail::MappingUniquenessWorkspace seen;
            seen.reset(mapped_global_nodes.size, binding.global_node_count);
            for (std::uint64_t i = 0; i != mapped_global_nodes.size; ++i)
                if (!seen.insert(mapped_global_nodes.at(i)))
                    fail("owned mapping duplicate");
        }
        else if (mapping.empty())
        {
            if (binding.global_node_begin > binding.global_node_count ||
                data.nodes.size() > binding.global_node_count - binding.global_node_begin)
                fail("owned contiguous mapping range");
        }
        else
        {
            for (std::uint64_t i = 0; i != mapping.size; ++i)
                if (mapping.data[static_cast<std::size_t>(i)] >= binding.global_node_count)
                    fail("owned mapping range");
            detail::require_injective_mapping(mapping.data, mapping.size,
                                              "invalid TOPOLOGY section: owned mapping duplicate",
                                              binding.global_node_count);
        }
        QueryMappedTopologyView64 view;
        view.backing_ =
            OwnedBinding{&data, binding, binding_detail::next_id(), mapped_global_nodes};
        view.counts_ = binding.counts;
        view.header_ = {required_header_flags | data.flags,
                        data.components.size(),
                        data.nodes.size(),
                        data.input_edge_count(),
                        data.blocks.size(),
                        data.csr_neighbors.size(),
                        data.cuts.size(),
                        data.cut_incidences.size(),
                        binding.shard_index};
        return view;
    }
    bool QueryMappedTopologyView64::valid() const noexcept
    {
        return !std::holds_alternative<std::monostate>(backing_);
    }
    const ShardCounts &QueryMappedTopologyView64::counts() const
    {
        if (!valid())
            fail("64-bit query owner is not bound");
        return counts_;
    }
    const QueryTopologyLogicalHeader64 &QueryMappedTopologyView64::header() const
    {
        if (!valid())
            fail("64-bit query owner is not bound");
        return header_;
    }
    std::uint64_t QueryMappedTopologyView64::global_node(std::uint64_t local) const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
            return narrow->global_node(local);
        if (!valid() || local >= header_.node_count)
            fail("64-bit query mapping index");
        const auto &owned = std::get<OwnedBinding>(backing_);
        if (!owned.mapped_global_nodes.empty())
            return owned.mapped_global_nodes.at(local);
        const auto &b = owned.logical;
        return b.local_to_global.empty() ? b.global_node_begin + local
                                         : b.local_to_global.at(local);
    }
    QueryExactBlockDegrees QueryMappedTopologyView64::exact_block_degrees() const
    {
        QueryExactBlockDegrees result;
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
        {
            result.narrow = narrow->exact_block_degrees();
            result.size = result.narrow.size;
            return result;
        }
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        require_degree_columns(data, header_);
        if (!data.exact_degree_counts.empty())
        {
            result.packed = data.exact_degree_counts.data();
            result.size = data.exact_degree_counts.size() / 2u;
            result.overflow = &data.exact_degree_overflow;
            result.loop_bits = {data.snarl_loop_bits.data(), data.snarl_loop_bits.size()};
            result.loop_adjustments = &data.snarl_loop_adjustments;
        }
        return result;
    }
    QueryTopologyNodeColumn QueryMappedTopologyView64::nodes() const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
        {
            const auto column = narrow->nodes();
            return {column.data, column.size};
        }
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        return {data.nodes.data(),
                data.nodes.size(),
                {data.cuts.data(), data.cuts.size()},
                data.cut_node_metadata.data(),
                (data.flags & has_snarl_ready_node_metadata_flag) != 0u
                    ? node_snarl_ready_valid_mask
                    : 0u,
                true};
    }

#define QUERY64_COLUMN(method, type, field)                                                        \
    MappedColumn<type> QueryMappedTopologyView64::method() const                                   \
    {                                                                                              \
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))                       \
            return narrow->method();                                                               \
        if (!valid())                                                                              \
            fail("64-bit query owner is not bound");                                               \
        const auto &v = std::get<OwnedBinding>(backing_).data->field;                              \
        return {v.empty() ? nullptr : v.data(), static_cast<std::uint64_t>(v.size())};             \
    }
    QUERY64_COLUMN(components, TopologyComponentRecord, components)
    QUERY64_COLUMN(blocks, TopologyBlockRecord, blocks)
    QUERY64_COLUMN(block_nodes, std::uint32_t, block_nodes)
    QUERY64_COLUMN(cuts, TopologyCutRecord, cuts)
    QUERY64_COLUMN(cut_incidences, TopologyCutIncidenceRecord, cut_incidences)
#undef QUERY64_COLUMN
    MappedColumn<std::uint8_t> QueryMappedTopologyView64::block_node_degree_codes() const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
            return narrow->block_node_degree_codes();
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        require_degree_columns(data, header_);
        const auto &v = data.block_node_degree_codes;
        return {v.empty() ? nullptr : v.data(), static_cast<std::uint64_t>(v.size())};
    }
    QueryBlockInputEdges query_block_input_edges(const QueryTopologyData64 &data,
                                                 const TopologyBlockRecord &block)
    {
        validate_range(block.input_edge_begin, block.input_edge_end, data.input_edge_count(),
                       "query block input range");
        const auto length = block.input_edge_end - block.input_edge_begin;
        if (!length)
            return {};
        const auto location = input_location(data, block.input_edge_begin);
        if (location.borrowed)
        {
            const auto &input = *location.borrowed;
            if (input.block != block.block || input.begin != block.input_edge_begin ||
                input.end != block.input_edge_end)
                fail("query borrowed input block range");
            return {{}, {}, &input, length};
        }
        const auto offset = location.owned_index;
        const auto next = std::lower_bound(
            data.borrowed_input_edges.begin(), data.borrowed_input_edges.end(),
            block.input_edge_begin, [](const QueryBorrowedBlockInput &input, std::uint64_t value)
            { return input.begin < value; });
        if (next != data.borrowed_input_edges.end() && next->begin < block.input_edge_end)
            fail("query owned input overlaps borrowed block");
        const auto &endpoints = data.owned_input_endpoints();
        if (offset > endpoints.size() || length > endpoints.size() - offset ||
            data.block_input_orientations.size() != endpoints.size())
            fail("query owned input range");
        return {{length ? endpoints.data() + offset : nullptr, length},
                {length ? data.block_input_orientations.data() + offset : nullptr, length},
                nullptr,
                length};
    }
    TopologyEndpointRecord QueryInputEndpointColumn::at(std::uint64_t index) const
    {
        if (index >= size)
            throw std::out_of_range("query input endpoint index");
        if (!owner)
            return owning.at(index);
        const auto location = input_location(*owner, index);
        if (!location.borrowed)
            return owning.at(location.owned_index);
        const auto &input = *location.borrowed;
        return QueryBlockInputEdges{{}, {}, &input, input.end - input.begin}.endpoint_at(
            index - input.begin);
    }
    std::uint8_t QueryInputOrientationColumn::at(std::uint64_t index) const
    {
        if (index >= size)
            throw std::out_of_range("query input orientation index");
        if (!owner)
            return owning.at(index);
        const auto location = input_location(*owner, index);
        return location.borrowed
                   ? location.borrowed->orientations.at(index - location.borrowed->begin)
                   : owning.at(location.owned_index);
    }
    QueryInputEndpointColumn QueryMappedTopologyView64::block_input_endpoints() const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
        {
            const auto input = narrow->block_input_endpoints();
            return {input, nullptr, input.size};
        }
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        const auto &endpoints = data.owned_input_endpoints();
        return {{endpoints.data(), endpoints.size()}, &data, data.input_edge_count()};
    }
    QueryInputOrientationColumn QueryMappedTopologyView64::block_input_orientations() const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
        {
            const auto input = narrow->block_input_orientations();
            return {input, nullptr, input.size};
        }
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        return {{data.block_input_orientations.data(), data.block_input_orientations.size()},
                &data,
                data.input_edge_count()};
    }
    QueryBlockInputEdges
    QueryMappedTopologyView64::block_input_edges(const TopologyBlockRecord &block) const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
        {
            const auto endpoints = narrow->block_input_endpoints();
            const auto orientations = narrow->block_input_orientations();
            validate_range(block.input_edge_begin, block.input_edge_end, endpoints.size,
                           "borrowed query block input range");
            validate_range(block.input_edge_begin, block.input_edge_end, orientations.size,
                           "borrowed query orientation range");
            const auto length = block.input_edge_end - block.input_edge_begin;
            return {{length ? endpoints.data + block.input_edge_begin : nullptr, length},
                    {length ? orientations.data + block.input_edge_begin : nullptr, length},
                    nullptr,
                    length};
        }
        if (!valid())
            fail("64-bit query owner is not bound");
        auto input = query_block_input_edges(*std::get<OwnedBinding>(backing_).data, block);
        if (input.borrowed)
            input.direct = input.borrowed->sources.direct_query_rows(input.borrowed->targets,
                                                                     input.borrowed->orientations);
        return input;
    }
    MappedTopologyCsrOffsetColumn QueryMappedTopologyView64::csr_offsets() const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
            return narrow->csr_offsets();
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        require_traversal_csr(data, header_);
        const auto &v = data.csr_offsets;
        return {v.empty() ? nullptr : v.data(), nullptr, static_cast<std::uint64_t>(v.size())};
    }
    QuerySignedArcColumn QueryMappedTopologyView64::query_signed_arcs() const
    {
        if (const auto *narrow = std::get_if<MappedTopologyView>(&backing_))
        {
            const auto arcs = narrow->csr_arcs();
            return {arcs, narrow->edges(), nullptr, nullptr, arcs.size};
        }
        if (!valid())
            fail("64-bit query owner is not bound");
        const auto &data = *std::get<OwnedBinding>(backing_).data;
        require_traversal_csr(data, header_);
        return {
            {}, {}, data.csr_neighbors.data(), data.csr_signs.data(), data.csr_neighbors.size()};
    }

    MappedColumn<QueryLoopRecord> QueryMappedTopologyView64::owned_loops() const
    {
        if (!valid() || !std::holds_alternative<OwnedBinding>(backing_))
            fail("64-bit query owned loop catalogue");
        const auto &loops = std::get<OwnedBinding>(backing_).data->loops;
        return {loops.data(), loops.size()};
    }

    QueryTraversalRelease release_query64_traversal_columns(QueryTopologyData64 &data)
    {
        const auto bytes = [](const auto &v)
        {
            return static_cast<std::uint64_t>(v.capacity()) *
                   sizeof(typename std::decay_t<decltype(v)>::value_type);
        };
        // Node based maps use one pointer per bucket plus one node per entry
        const auto map_bytes = [](const auto &m)
        {
            return static_cast<std::uint64_t>(m.bucket_count()) * sizeof(void *) +
                   static_cast<std::uint64_t>(m.size()) *
                       (sizeof(typename std::decay_t<decltype(m)>::value_type) + sizeof(void *));
        };
        QueryTraversalRelease result;
        result.csr_bytes =
            bytes(data.csr_offsets) + bytes(data.csr_neighbors) + bytes(data.csr_signs);
        result.degree_bytes = bytes(data.exact_degree_counts) +
                              bytes(data.block_node_degree_codes) + bytes(data.snarl_loop_bits) +
                              map_bytes(data.exact_degree_overflow) +
                              map_bytes(data.snarl_loop_adjustments);
        std::vector<std::uint64_t>().swap(data.csr_offsets);
        std::vector<std::uint32_t>().swap(data.csr_neighbors);
        std::vector<std::uint8_t>().swap(data.csr_signs);
        std::vector<std::uint8_t>().swap(data.exact_degree_counts);
        std::unordered_map<std::uint64_t, std::uint64_t>().swap(data.exact_degree_overflow);
        std::vector<std::uint64_t>().swap(data.snarl_loop_bits);
        std::unordered_map<std::uint64_t, std::int64_t>().swap(data.snarl_loop_adjustments);
        std::vector<std::uint8_t>().swap(data.block_node_degree_codes);
        return result;
    }

    QuerySignedArc QuerySignedArcColumn::narrow_at(std::uint64_t index, std::uint32_t from) const
    {
        const auto arc = narrow.at(index);
        const auto edge = narrow_edges.at(arc.edge);
        if (edge.orientation > 3u)
            fail("borrowed CSR edge orientation");
        const auto source = static_cast<std::uint8_t>(edge.orientation & 1u);
        const auto target = static_cast<std::uint8_t>(1u - ((edge.orientation >> 1u) & 1u));
        if (edge.source == edge.target)
        {
            if (edge.source != from || arc.neighbor != from)
                fail("borrowed CSR loop endpoint");
            if (arc.flags == arc_self_loop_first_flag)
                return {arc.neighbor, source, target, arc.flags};
            if (arc.flags == arc_self_loop_second_flag)
                return {arc.neighbor, target, source, arc.flags};
        }
        else if (arc.flags == 0u)
        {
            if (edge.source == from && edge.target == arc.neighbor)
                return {arc.neighbor, source, target, 0u};
            if (edge.target == from && edge.source == arc.neighbor)
                return {arc.neighbor, target, source, 0u};
        }
        fail("borrowed CSR incidence");
    }

}
