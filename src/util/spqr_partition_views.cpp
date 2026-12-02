// Reads the parts of a .spqri file in place with mmap, without copying them into memory.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

#include "util/spqr_partition_views.hpp"
#include "util/safe_files.hpp"
#include "util/query_memory_profile.hpp"

// Writes and reads the block and cut node data of one part of the index, packing
// the arrays to save space.
namespace spqr_partition_index::topology_view
{
    namespace binding_detail
    {

        std::uint64_t next_id()
        {
            static std::atomic<std::uint64_t> next{1u};
            auto value = next.load(std::memory_order_relaxed);
            for (;;)
            {
                // Never wrap around. A reused id could match a view that no longer exists
                if (value == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error("TOPOLOGY binding identity exhausted");
                }
                if (next.compare_exchange_weak(value, value + 1u, std::memory_order_relaxed,
                                               std::memory_order_relaxed))
                {
                    return value;
                }
            }
        }

    }
    namespace
    {

        constexpr std::uint64_t kAlignment = 8;
        constexpr std::size_t kIoChunk = 1u << 20;

        bool is_little_endian() noexcept
        {
            const std::uint16_t one = 1;
            return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
        }

        [[noreturn]] void fail(std::string_view message)
        {
            throw std::runtime_error(std::string("invalid TOPOLOGY section: ") +
                                     std::string(message));
        }

        std::uint64_t add(std::uint64_t left, std::uint64_t right, std::string_view what)
        {
            if (left > std::numeric_limits<std::uint64_t>::max() - right)
                fail(what);
            return left + right;
        }

        std::uint64_t multiply(std::uint64_t left, std::uint64_t right, std::string_view what)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail(what);
            }
            return left * right;
        }

        std::uint64_t count(std::size_t value, std::string_view what)
        {
            if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()))
            {
                fail(what);
            }
            return static_cast<std::uint64_t>(value);
        }

        std::size_t native_size(std::uint64_t value, std::string_view what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail(what);
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t align(std::uint64_t value, std::string_view what)
        {
            const std::uint64_t remainder = value % kAlignment;
            return remainder == 0 ? value : add(value, kAlignment - remainder, what);
        }

        std::size_t array_index(TopologyViewArray array)
        {
            const std::size_t index = static_cast<std::size_t>(array);
            if (index >= topology_view_array_count)
                fail("array index");
            return index;
        }

        struct PackedTopologyEdgeRecordV3
        {
            std::uint32_t source = invalid_id;
            std::uint32_t target = invalid_id;
            std::uint32_t edge_and_orientation = invalid_id;
        };

        struct PackedTopologyArcRecordV3
        {
            std::uint32_t neighbor = invalid_id;
            std::uint32_t edge_and_flags = invalid_id;
        };

        static_assert(sizeof(PackedTopologyEdgeRecordV3) == 12);
        static_assert(sizeof(PackedTopologyArcRecordV3) == 8);

        constexpr std::uint32_t packed_id_bits = 30u;
        constexpr std::uint32_t packed_id_limit = std::uint32_t{1} << packed_id_bits;
        constexpr std::uint32_t packed_id_mask = packed_id_limit - 1u;

        std::uint64_t element_size(TopologyViewArray array, std::uint32_t physical_version)
        {
            switch (array)
            {
            case TopologyViewArray::components:
                return sizeof(TopologyComponentRecord);
            case TopologyViewArray::node_records:
                return sizeof(TopologyNodeRecord);
            case TopologyViewArray::edge_records:
                return physical_version == format_version_v3 ? sizeof(PackedTopologyEdgeRecordV3)
                                                             : sizeof(TopologyEdgeRecord);
            case TopologyViewArray::csr_offsets:
                return physical_version == format_version_v3 ? sizeof(std::uint32_t)
                                                             : sizeof(std::uint64_t);
            case TopologyViewArray::csr_arcs:
                return physical_version == format_version_v3 ? sizeof(PackedTopologyArcRecordV3)
                                                             : sizeof(TopologyArcRecord);
            case TopologyViewArray::blocks:
                return sizeof(TopologyBlockRecord);
            case TopologyViewArray::block_nodes:
                return sizeof(std::uint32_t);
            case TopologyViewArray::block_node_degree_codes:
                return sizeof(std::uint8_t);
            case TopologyViewArray::block_input_edge_ids:
                return sizeof(std::uint32_t);
            case TopologyViewArray::block_input_orientations:
                return sizeof(std::uint8_t);
            case TopologyViewArray::block_input_endpoints:
                return sizeof(TopologyEndpointRecord);
            case TopologyViewArray::cuts:
                return sizeof(TopologyCutRecord);
            case TopologyViewArray::cut_incidences:
                return sizeof(TopologyCutIncidenceRecord);
            case TopologyViewArray::count:
                break;
            }
            fail("array type");
        }

        std::uint64_t element_size(TopologyViewArray array)
        {
            return element_size(array, format_version);
        }

        void write_bytes(std::ostream &out, const void *source, std::uint64_t bytes)
        {
            const auto *data = static_cast<const char *>(source);
            while (bytes != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(bytes, kIoChunk);
                out.write(data, static_cast<std::streamsize>(chunk));
                if (!out)
                    throw std::runtime_error("cannot write TOPOLOGY section");
                data += static_cast<std::size_t>(chunk);
                bytes -= chunk;
            }
        }

        void write_zeroes(std::ostream &out, std::uint64_t bytes)
        {
            std::array<char, kAlignment> zeroes{};
            while (bytes != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(bytes, zeroes.size());
                write_bytes(out, zeroes.data(), chunk);
                bytes -= chunk;
            }
        }

        std::uint64_t output_offset(std::ostream &out)
        {
            const std::streampos position = out.tellp();
            if (position == std::streampos(-1))
            {
                throw std::runtime_error("cannot tell TOPOLOGY output position");
            }
            const std::streamoff offset = static_cast<std::streamoff>(position);
            if (offset < 0)
                throw std::runtime_error("invalid TOPOLOGY output position");
            return static_cast<std::uint64_t>(offset);
        }

        std::uint64_t read_u64(const std::uint8_t *source)
        {
            std::uint64_t value = 0;
            std::memcpy(&value, source, sizeof(value));
            return value;
        }

        struct Column;
        using ColumnWriteFn = void (*)(std::ostream &out, const Column &column,
                                       std::uint64_t bytes);

        struct Column
        {
            TopologyViewArray array;
            const void *data;
            const void *context;
            std::uint64_t values;
            std::uint64_t stride;
            ColumnWriteFn write;
        };

        void write_memory_column(std::ostream &out, const Column &column, std::uint64_t bytes)
        {
            if (bytes == 0)
                return;
            if (column.data == nullptr)
                fail("memory column source");
            write_bytes(out, column.data, bytes);
        }

        void write_packed_edge_column(std::ostream &out, const Column &column, std::uint64_t bytes)
        {
            if (bytes != multiply(column.values, sizeof(PackedTopologyEdgeRecordV3),
                                  "packed edge bytes") ||
                (column.values != 0u && column.data == nullptr))
            {
                fail("packed edge column source");
            }
            const auto *source = static_cast<const TopologyEdgeRecord *>(column.data);
            constexpr std::size_t chunk_records = 1u << 16;
            std::vector<PackedTopologyEdgeRecordV3> packed(chunk_records);
            for (std::uint64_t first = 0; first < column.values;)
            {
                const std::size_t current = static_cast<std::size_t>(
                    std::min<std::uint64_t>(chunk_records, column.values - first));
                for (std::size_t i = 0; i < current; ++i)
                {
                    const TopologyEdgeRecord &value = source[static_cast<std::size_t>(first) + i];
                    packed[i] = {value.source, value.target,
                                 value.source_edge_id |
                                     (std::uint32_t{value.orientation} << packed_id_bits)};
                }
                write_bytes(out, packed.data(), current * sizeof(packed.front()));
                first += current;
            }
        }

        void write_packed_offset_column(std::ostream &out, const Column &column,
                                        std::uint64_t bytes)
        {
            if (bytes != multiply(column.values, sizeof(std::uint32_t), "packed offset bytes") ||
                (column.values != 0u && column.data == nullptr))
            {
                fail("packed offset column source");
            }
            const auto *source = static_cast<const std::uint64_t *>(column.data);
            constexpr std::size_t chunk_values = 1u << 17;
            std::vector<std::uint32_t> packed(chunk_values);
            for (std::uint64_t first = 0; first < column.values;)
            {
                const std::size_t current = static_cast<std::size_t>(
                    std::min<std::uint64_t>(chunk_values, column.values - first));
                for (std::size_t i = 0; i < current; ++i)
                {
                    packed[i] =
                        static_cast<std::uint32_t>(source[static_cast<std::size_t>(first) + i]);
                }
                write_bytes(out, packed.data(), current * sizeof(packed.front()));
                first += current;
            }
        }

        void write_packed_arc_column(std::ostream &out, const Column &column, std::uint64_t bytes)
        {
            if (bytes != multiply(column.values, sizeof(PackedTopologyArcRecordV3),
                                  "packed arc bytes") ||
                (column.values != 0u && column.data == nullptr))
            {
                fail("packed arc column source");
            }
            const auto *source = static_cast<const TopologyArcRecord *>(column.data);
            constexpr std::size_t chunk_records = 1u << 16;
            std::vector<PackedTopologyArcRecordV3> packed(chunk_records);
            for (std::uint64_t first = 0; first < column.values;)
            {
                const std::size_t current = static_cast<std::size_t>(
                    std::min<std::uint64_t>(chunk_records, column.values - first));
                for (std::size_t i = 0; i < current; ++i)
                {
                    const TopologyArcRecord &value = source[static_cast<std::size_t>(first) + i];
                    packed[i] = {value.neighbor,
                                 value.edge | (std::uint32_t{value.flags} << packed_id_bits)};
                }
                write_bytes(out, packed.data(), current * sizeof(packed.front()));
                first += current;
            }
        }

        void write_stream_column(std::ostream &out, const Column &column, std::uint64_t bytes)
        {
            if (bytes == 0)
                return;
            const auto *source = static_cast<const TopologyViewStreamColumn *>(column.context);
            if (source == nullptr || source->write == nullptr)
                fail("stream column writer");
            const std::uint64_t before = output_offset(out);
            source->write(out, source->context, bytes);
            if (!out)
                throw std::runtime_error("cannot write TOPOLOGY stream column");
            const std::uint64_t after = output_offset(out);
            if (after < before || after - before != bytes)
                fail("stream column byte count");
        }

        template <class T> Column column(TopologyViewArray array, const std::vector<T> &values)
        {
            static_assert(std::is_trivially_copyable<T>::value,
                          "TOPOLOGY columns must be trivially copyable");
            return {array,     values.empty() ? nullptr : values.data(),
                    nullptr,   count(values.size(), "column count"),
                    sizeof(T), write_memory_column};
        }

        Column stream_column(TopologyViewArray array, const TopologyViewStreamColumn &source)
        {
            return {
                array, nullptr, &source, source.values, element_size(array), write_stream_column};
        }

        struct alignas(8) TopologyViewHeaderDiskV1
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
            std::array<TopologyViewArrayRefDisk, topology_view_array_count - 1u> arrays{};
        };

        TopologyViewHeaderDisk promote_v1_header(const TopologyViewHeaderDiskV1 &old)
        {
            TopologyViewHeaderDisk out{};
            out.magic = old.magic;
            out.version = old.version;
            out.header_bytes = old.header_bytes;
            out.total_bytes = old.total_bytes;
            out.shard_index = old.shard_index;
            out.shard_offset = old.shard_offset;
            out.shard_size = old.shard_size;
            out.flags = old.flags;
            out.component_count = old.component_count;
            out.node_count = old.node_count;
            out.edge_count = old.edge_count;
            out.block_count = old.block_count;
            out.arc_count = old.arc_count;
            out.cut_count = old.cut_count;
            out.cut_incidence_count = old.cut_incidence_count;
            for (std::size_t i = 0; i <= static_cast<std::size_t>(TopologyViewArray::block_nodes);
                 ++i)
            {
                out.arrays[i] = old.arrays[i];
            }
            const std::size_t old_next_after_block_nodes =
                static_cast<std::size_t>(TopologyViewArray::block_nodes) + 1u;
            out.arrays[array_index(TopologyViewArray::block_node_degree_codes)] = {
                old.arrays[old_next_after_block_nodes].offset, 0};
            for (std::size_t old_i = old_next_after_block_nodes; old_i != old.arrays.size();
                 ++old_i)
            {
                out.arrays[old_i + 1u] = old.arrays[old_i];
            }
            return out;
        }

        std::array<Column, topology_view_array_count> columns(const TopologyViewData &data)
        {
            return {
                {column(TopologyViewArray::components, data.components),
                 column(TopologyViewArray::node_records, data.nodes),
                 column(TopologyViewArray::edge_records, data.edges),
                 column(TopologyViewArray::csr_offsets, data.csr_offsets),
                 column(TopologyViewArray::csr_arcs, data.csr_arcs),
                 column(TopologyViewArray::blocks, data.blocks),
                 column(TopologyViewArray::block_nodes, data.block_nodes),
                 column(TopologyViewArray::block_node_degree_codes, data.block_node_degree_codes),
                 column(TopologyViewArray::block_input_edge_ids, data.block_input_edge_ids),
                 column(TopologyViewArray::block_input_orientations, data.block_input_orientations),
                 column(TopologyViewArray::block_input_endpoints, data.block_input_endpoints),
                 column(TopologyViewArray::cuts, data.cuts),
                 column(TopologyViewArray::cut_incidences, data.cut_incidences)}};
        }

        bool can_pack_v3(const TopologyViewData &data)
        {
            if (data.edges.size() >= packed_id_limit ||
                data.csr_arcs.size() > std::numeric_limits<std::uint32_t>::max())
            {
                return false;
            }
            for (const TopologyEdgeRecord &edge : data.edges)
            {
                if (edge.source_edge_id >= packed_id_limit || edge.orientation > 3u ||
                    edge.reserved0 != 0u || edge.reserved1 != 0u || edge.reserved2 != 0u)
                {
                    return false;
                }
            }
            for (const TopologyArcRecord &arc : data.csr_arcs)
            {
                if (arc.edge >= packed_id_limit || arc.flags > 3u || arc.reserved0 != 0u ||
                    arc.reserved1 != 0u || arc.reserved2 != 0u)
                {
                    return false;
                }
            }
            return std::all_of(data.csr_offsets.begin(), data.csr_offsets.end(),
                               [](std::uint64_t value)
                               { return value <= std::numeric_limits<std::uint32_t>::max(); });
        }

        std::array<Column, topology_view_array_count>
        packed_v3_columns(const TopologyViewData &data)
        {
            auto result = columns(data);
            result[array_index(TopologyViewArray::edge_records)] = {
                TopologyViewArray::edge_records,
                data.edges.empty() ? nullptr : data.edges.data(),
                nullptr,
                count(data.edges.size(), "packed edge count"),
                sizeof(PackedTopologyEdgeRecordV3),
                write_packed_edge_column};
            result[array_index(TopologyViewArray::csr_offsets)] = {
                TopologyViewArray::csr_offsets,
                data.csr_offsets.empty() ? nullptr : data.csr_offsets.data(),
                nullptr,
                count(data.csr_offsets.size(), "packed offset count"),
                sizeof(std::uint32_t),
                write_packed_offset_column};
            result[array_index(TopologyViewArray::csr_arcs)] = {
                TopologyViewArray::csr_arcs,
                data.csr_arcs.empty() ? nullptr : data.csr_arcs.data(),
                nullptr,
                count(data.csr_arcs.size(), "packed arc count"),
                sizeof(PackedTopologyArcRecordV3),
                write_packed_arc_column};
            return result;
        }

        std::array<Column, topology_view_array_count> columns(const TopologyViewStreamData &data)
        {
            const auto &source = data.columns;
            return {
                {stream_column(TopologyViewArray::components,
                               source[array_index(TopologyViewArray::components)]),
                 stream_column(TopologyViewArray::node_records,
                               source[array_index(TopologyViewArray::node_records)]),
                 stream_column(TopologyViewArray::edge_records,
                               source[array_index(TopologyViewArray::edge_records)]),
                 stream_column(TopologyViewArray::csr_offsets,
                               source[array_index(TopologyViewArray::csr_offsets)]),
                 stream_column(TopologyViewArray::csr_arcs,
                               source[array_index(TopologyViewArray::csr_arcs)]),
                 stream_column(TopologyViewArray::blocks,
                               source[array_index(TopologyViewArray::blocks)]),
                 stream_column(TopologyViewArray::block_nodes,
                               source[array_index(TopologyViewArray::block_nodes)]),
                 stream_column(TopologyViewArray::block_node_degree_codes,
                               source[array_index(TopologyViewArray::block_node_degree_codes)]),
                 stream_column(TopologyViewArray::block_input_edge_ids,
                               source[array_index(TopologyViewArray::block_input_edge_ids)]),
                 stream_column(TopologyViewArray::block_input_orientations,
                               source[array_index(TopologyViewArray::block_input_orientations)]),
                 stream_column(TopologyViewArray::block_input_endpoints,
                               source[array_index(TopologyViewArray::block_input_endpoints)]),
                 stream_column(TopologyViewArray::cuts,
                               source[array_index(TopologyViewArray::cuts)]),
                 stream_column(TopologyViewArray::cut_incidences,
                               source[array_index(TopologyViewArray::cut_incidences)])}};
        }

        std::uint64_t column_values(const std::array<Column, topology_view_array_count> &columns,
                                    TopologyViewArray array)
        {
            return columns[array_index(array)].values;
        }

        void validate_topology_stream_columns(
            const std::array<Column, topology_view_array_count> &all_columns, std::uint64_t flags)
        {
            if ((flags & ~known_header_flags) != 0)
                fail("header flags");
            for (std::size_t i = 0; i != topology_view_array_count; ++i)
            {
                const auto array = static_cast<TopologyViewArray>(i);
                const Column &column = all_columns[i];
                if (column.array != array || column.stride != element_size(array))
                {
                    fail("stream column layout");
                }
                native_size(column.values, "stream column count");
                multiply(column.values, column.stride, "stream column bytes");
                if (column.values != 0 && column.write == nullptr)
                    fail("stream column writer");
            }

            const std::uint64_t node_count =
                column_values(all_columns, TopologyViewArray::node_records);
            const std::uint64_t edge_count =
                column_values(all_columns, TopologyViewArray::edge_records);
            const std::uint64_t arc_count = column_values(all_columns, TopologyViewArray::csr_arcs);
            if (column_values(all_columns, TopologyViewArray::csr_offsets) !=
                    add(node_count, 1, "CSR offsets") ||
                arc_count != multiply(edge_count, 2, "CSR arc count"))
            {
                fail("stream CSR columns");
            }

            const std::uint64_t block_input_edges =
                column_values(all_columns, TopologyViewArray::block_input_edge_ids);
            if (column_values(all_columns, TopologyViewArray::block_input_orientations) !=
                    block_input_edges ||
                column_values(all_columns, TopologyViewArray::block_input_endpoints) !=
                    block_input_edges)
            {
                fail("stream block input columns");
            }

            const std::uint64_t degree_count =
                column_values(all_columns, TopologyViewArray::block_node_degree_codes);
            const std::uint64_t block_node_count =
                column_values(all_columns, TopologyViewArray::block_nodes);
            if (((flags & has_block_node_degree_codes_flag) != 0) != (degree_count != 0) ||
                (degree_count != 0 && degree_count != block_node_count))
            {
                fail("stream block node degree column");
            }
        }

        struct ExactDegreeTrailer
        {
            std::array<char, 8> magic{'B', 'F', 'D', 'E', 'G', 'R', 'E', 'E'};
            std::uint32_t version = 1u;
            std::uint32_t word_bytes = 4u;
            std::uint64_t nodes = 0u;
        };
        static_assert(sizeof(ExactDegreeTrailer) == 24u);

        bool can_write_exact_degrees(const TopologyViewData &data)
        {
            if (std::getenv("BF_DISABLE_EXACT_DEGREE_INDEX") != nullptr || data.block_nodes.empty())
                return false;
            std::uint64_t cursor = 0u;
            for (const auto &block : data.blocks)
            {
                if (block.node_begin != cursor || block.node_end < cursor)
                    return false;
                cursor = block.node_end;
            }
            return cursor == data.block_nodes.size();
        }

        template <class Word>
        void write_exact_degrees(std::ostream &out, const TopologyViewData &data)
        {
            std::vector<std::array<Word, 2>> values;
            for (const auto &block : data.blocks)
            {
                values.assign(
                    native_size(block.node_end - block.node_begin, "exact degree block nodes"), {});
                for (auto edge = block.input_edge_begin; edge < block.input_edge_end; ++edge)
                {
                    const auto endpoints = data.block_input_endpoints.at(edge);
                    const auto orientation = data.block_input_orientations.at(edge);
                    if (orientation > 3u)
                        fail("exact degree edge orientation");
                    const auto increment = [&](std::uint32_t vertex, unsigned side)
                    {
                        auto &value = values.at(vertex)[side];
                        if (value == std::numeric_limits<Word>::max())
                            fail("exact degree overflow");
                        ++value;
                    };
                    increment(endpoints.source, orientation & 1u);
                    increment(endpoints.target, (orientation & 2u) == 0u ? 1u : 0u);
                }
                write_bytes(out, values.data(),
                            multiply(values.size(), sizeof(values[0]), "exact degree block bytes"));
            }
        }

        void write_topology_view_columns(
            std::ostream &out, std::uint64_t shard_index, std::uint64_t shard_offset,
            std::uint64_t shard_size, std::uint64_t flags, std::uint32_t physical_version,
            const std::array<Column, topology_view_array_count> &all_columns,
            const TopologyViewData *exact_source = nullptr)
        {
            if (physical_version != format_version && physical_version != format_version_v3)
            {
                fail("writer physical version");
            }
            const std::uint64_t section_begin = output_offset(out);
            const std::uint64_t header_begin =
                align(add(section_begin, sizeof(TopologyViewPreambleDisk), "header begin"),
                      "header alignment");
            const std::uint64_t header_offset = header_begin - section_begin;
            if (header_offset > std::numeric_limits<std::uint32_t>::max())
                fail("header offset");

            TopologyViewPreambleDisk preamble{};
            preamble.magic = magic;
            preamble.version = physical_version;
            preamble.header_offset = static_cast<std::uint32_t>(header_offset);

            TopologyViewHeaderDisk header{};
            header.magic = magic;
            header.version = physical_version;
            header.header_bytes = sizeof(TopologyViewHeaderDisk);
            header.shard_index = shard_index;
            header.shard_offset = shard_offset;
            header.shard_size = shard_size;
            header.flags = flags | required_header_flags;
            header.component_count = column_values(all_columns, TopologyViewArray::components);
            header.node_count = column_values(all_columns, TopologyViewArray::node_records);
            header.edge_count = column_values(all_columns, TopologyViewArray::edge_records);
            header.block_count = column_values(all_columns, TopologyViewArray::blocks);
            header.arc_count = column_values(all_columns, TopologyViewArray::csr_arcs);
            header.cut_count = column_values(all_columns, TopologyViewArray::cuts);
            header.cut_incidence_count =
                column_values(all_columns, TopologyViewArray::cut_incidences);

            ExactDegreeTrailer degree_header;
            if (exact_source != nullptr)
            {
                header.flags |= has_exact_block_degrees_flag;
                degree_header.nodes = exact_source->block_nodes.size();
                for (const auto &block : exact_source->blocks)
                {
                    if (block.input_edge_end - block.input_edge_begin >
                        std::numeric_limits<std::uint32_t>::max() / 2u)
                        degree_header.word_bytes = 8u;
                }
            }
            else if ((header.flags & has_exact_block_degrees_flag) != 0u)
            {
                fail("exact degree flag without source");
            }

            std::uint64_t cursor = align(sizeof(TopologyViewHeaderDisk), "header size");
            for (const Column &column : all_columns)
            {
                cursor = align(cursor, "column alignment");
                header.arrays[array_index(column.array)] = {cursor, column.values};
                cursor = add(cursor, multiply(column.values, column.stride, "column bytes"),
                             "column end");
            }
            const std::uint64_t degree_begin = align(cursor, "degree trailer alignment");
            if (exact_source != nullptr)
            {
                cursor = add(degree_begin,
                             add(sizeof(degree_header),
                                 multiply(degree_header.nodes, 2u * degree_header.word_bytes,
                                          "exact degree payload"),
                                 "degree trailer"),
                             "degree trailer end");
            }
            const std::uint64_t total_cursor = align(cursor, "section size alignment");
            header.total_bytes = add(header_offset, total_cursor, "section size");

            write_bytes(out, &preamble, sizeof(preamble));
            write_zeroes(out, header_offset - sizeof(preamble));
            write_bytes(out, &header, sizeof(header));
            std::uint64_t written = sizeof(TopologyViewHeaderDisk);
            for (const Column &column : all_columns)
            {
                const TopologyViewArrayRefDisk &ref = header.arrays[array_index(column.array)];
                if (ref.offset < written)
                    fail("column order");
                write_zeroes(out, ref.offset - written);
                const std::uint64_t bytes = multiply(ref.count, column.stride, "write size");
                if (bytes != 0)
                {
                    if (column.write == nullptr)
                        fail("column writer");
                    column.write(out, column, bytes);
                }
                written = add(ref.offset, bytes, "write end");
            }
            if (exact_source != nullptr)
            {
                write_zeroes(out, degree_begin - written);
                write_bytes(out, &degree_header, sizeof(degree_header));
                if (degree_header.word_bytes == 4u)
                    write_exact_degrees<std::uint32_t>(out, *exact_source);
                else
                    write_exact_degrees<std::uint64_t>(out, *exact_source);
                written = cursor;
            }
            if (written > total_cursor)
                fail("section layout");
            write_zeroes(out, total_cursor - written);
        }

        const SectionDescriptor *section_for_shard(const Reader &reader, std::uint64_t shard_index)
        {
            const auto &shards = reader.shards();
            if (shard_index >= shards.size())
                fail("shard index");
            const ShardDescriptor &shard = shards[static_cast<std::size_t>(shard_index)];
            const std::uint64_t expected_offset = add(shard.offset, shard.size, "shard end");
            for (const SectionDescriptor &section : reader.sections())
            {
                if (section.type == topology_section_type && section.offset == expected_offset)
                {
                    return &section;
                }
            }
            return nullptr;
        }

        void validate_range(std::uint64_t begin, std::uint64_t end, std::uint64_t size,
                            std::string_view what)
        {
            if (begin > end || end > size)
                fail(what);
        }

        void validate_header(const TopologyViewHeaderDisk &header, std::uint64_t header_offset,
                             std::uint64_t section_size)
        {
            if (header.version == format_version_v3 &&
                (header.edge_count >= packed_id_limit ||
                 header.arc_count > std::numeric_limits<std::uint32_t>::max()))
            {
                fail("packed header counts");
            }
            if (header.arrays[array_index(TopologyViewArray::components)].count !=
                    header.component_count ||
                header.arrays[array_index(TopologyViewArray::node_records)].count !=
                    header.node_count ||
                header.arrays[array_index(TopologyViewArray::edge_records)].count !=
                    header.edge_count ||
                header.arrays[array_index(TopologyViewArray::csr_offsets)].count !=
                    add(header.node_count, 1, "CSR offsets") ||
                header.arrays[array_index(TopologyViewArray::csr_arcs)].count != header.arc_count ||
                header.arrays[array_index(TopologyViewArray::blocks)].count != header.block_count ||
                header.arrays[array_index(TopologyViewArray::cuts)].count != header.cut_count ||
                header.arrays[array_index(TopologyViewArray::cut_incidences)].count !=
                    header.cut_incidence_count ||
                header.arrays[array_index(TopologyViewArray::block_input_edge_ids)].count !=
                    header.arrays[array_index(TopologyViewArray::block_input_orientations)].count ||
                header.arrays[array_index(TopologyViewArray::block_input_edge_ids)].count !=
                    header.arrays[array_index(TopologyViewArray::block_input_endpoints)].count ||
                header.arc_count != multiply(header.edge_count, 2, "CSR arcs"))
            {
                fail("header counts");
            }
            const auto degree_count =
                header.arrays[array_index(TopologyViewArray::block_node_degree_codes)].count;
            const auto block_node_count =
                header.arrays[array_index(TopologyViewArray::block_nodes)].count;
            if (((header.flags & has_block_node_degree_codes_flag) != 0) != (degree_count != 0) ||
                (degree_count != 0 && degree_count != block_node_count))
            {
                fail("block node degree column count");
            }
            if ((header.flags & required_header_flags) != required_header_flags ||
                (header.flags & ~known_header_flags) != 0)
            {
                fail("header flags");
            }

            std::uint64_t previous_end = align(header.header_bytes, "header end");
            for (std::size_t i = 0; i != topology_view_array_count; ++i)
            {
                const auto array = static_cast<TopologyViewArray>(i);
                const TopologyViewArrayRefDisk &ref = header.arrays[i];
                if (ref.offset < header.header_bytes || ref.offset % kAlignment != 0)
                {
                    fail("column alignment");
                }
                if (ref.offset < previous_end)
                    fail("column order");
                native_size(ref.count, "column count");
                const std::uint64_t bytes =
                    multiply(ref.count, element_size(array, header.version), "column size");
                native_size(bytes, "column native size");
                const std::uint64_t end = add(ref.offset, bytes, "column end");
                if (header_offset > section_size || end > section_size - header_offset)
                {
                    fail("column bounds");
                }
                previous_end = end;
            }
        }

        class ColumnSpool
        {
          public:
            ColumnSpool() = default;
            ~ColumnSpool() { reset(); }

            ColumnSpool(const ColumnSpool &) = delete;
            ColumnSpool &operator=(const ColumnSpool &) = delete;

            ColumnSpool(ColumnSpool &&other) noexcept
                : directory_(other.directory_), file_(other.file_), values_(other.values_),
                  bytes_(other.bytes_), temporary_owner_(std::move(other.temporary_owner_))
            {
                other.directory_ = nullptr;
                other.file_ = nullptr;
                other.values_ = 0;
                other.bytes_ = 0;
            }

            ColumnSpool &operator=(ColumnSpool &&other) noexcept
            {
                if (this != &other)
                {
                    reset();
                    directory_ = other.directory_;
                    file_ = other.file_;
                    values_ = other.values_;
                    bytes_ = other.bytes_;
                    temporary_owner_ = std::move(other.temporary_owner_);
                    other.directory_ = nullptr;
                    other.file_ = nullptr;
                    other.values_ = 0;
                    other.bytes_ = 0;
                }
                return *this;
            }

            void reset() noexcept
            {
                if (file_ != nullptr)
                {
                    // include the buffered tail and record the peak before closing the file
                    if (temporary_owner_)
                        temporary_owner_->resize(bytes_);
                    temporary_owner_.reset();
                    std::fclose(file_);
                    file_ = nullptr;
                }
                values_ = 0;
                bytes_ = 0;
            }

            std::uint64_t values() const noexcept { return values_; }

            void set_directory(const secure_temp::PrivateDirectory *directory)
            {
                if (file_ != nullptr)
                    fail("TOPOLOGY spool directory changed while open");
                if (directory == nullptr)
                    fail("TOPOLOGY spool directory");
                directory_ = directory;
            }

            void append(const void *source, std::uint64_t stride, std::string_view what)
            {
                if (source == nullptr)
                    fail(what);
                const std::size_t native_stride = native_size(stride, what);
                ensure_file();
                if (std::fwrite(source, 1, native_stride, file_) != native_stride)
                {
                    throw std::runtime_error("cannot write TOPOLOGY spool");
                }
                values_ = add(values_, 1, "spool count");
                bytes_ = add(bytes_, stride, "spool bytes");
            }

            void write_to(std::ostream &out, std::uint64_t expected_bytes) const
            {
                if (expected_bytes != bytes_)
                    fail("spool byte count");
                if (expected_bytes == 0)
                    return;
                if (file_ == nullptr)
                    fail("spool source");
                if (std::fflush(file_) != 0 || std::fseek(file_, 0, SEEK_SET) != 0)
                {
                    throw std::runtime_error("cannot rewind TOPOLOGY spool");
                }
                std::array<char, kIoChunk> buffer{};
                std::uint64_t remaining = expected_bytes;
                while (remaining != 0)
                {
                    const std::uint64_t chunk64 = std::min<std::uint64_t>(
                        remaining, static_cast<std::uint64_t>(buffer.size()));
                    const std::size_t chunk = static_cast<std::size_t>(chunk64);
                    const std::size_t got = std::fread(buffer.data(), 1, chunk, file_);
                    if (got != chunk)
                        throw std::runtime_error("cannot read TOPOLOGY spool");
                    write_bytes(out, buffer.data(), got);
                    remaining -= static_cast<std::uint64_t>(got);
                }
            }

          private:
            void ensure_file()
            {
                if (file_ != nullptr)
                    return;
                if (directory_ == nullptr)
                    fail("TOPOLOGY spool directory");
                const secure_temp::CreatedFile created =
                    directory_->create_temp("bubblefinder-topology-", ".spool");
                if (::unlinkat(directory_->fd(), created.name.c_str(), 0) != 0)
                {
                    const int error = errno;
                    ::close(created.fd);
                    throw std::runtime_error("cannot unlink private TOPOLOGY spool: " +
                                             std::string(std::strerror(error)));
                }
                std::FILE *opened = ::fdopen(created.fd, "r+b");
                if (opened == nullptr)
                {
                    const int error = errno;
                    ::close(created.fd);
                    throw std::runtime_error("cannot open private TOPOLOGY spool: " +
                                             std::string(std::strerror(error)));
                }
                file_ = opened;
                temporary_owner_ = bfcore::temporary_space::track(0, false, ::fileno(file_));
            }

            const secure_temp::PrivateDirectory *directory_ = nullptr;
            mutable std::FILE *file_ = nullptr;
            std::uint64_t values_ = 0;
            std::uint64_t bytes_ = 0;
            bfcore::temporary_space::Owner temporary_owner_;
        };

        void write_spooled_column(std::ostream &out, const void *context, std::uint64_t bytes)
        {
            const auto *spool = static_cast<const ColumnSpool *>(context);
            if (spool == nullptr)
                fail("spooled column source");
            spool->write_to(out, bytes);
        }

    }

    TopologyEdgeRecord MappedTopologyEdgeColumn::at(std::uint64_t index) const
    {
        if (index >= size)
            throw std::out_of_range("TOPOLOGY edge index");
        if (data != nullptr)
            return data[static_cast<std::size_t>(index)];
        if (packed_data == nullptr)
            fail("packed edge access");
        const auto &packed = static_cast<const PackedTopologyEdgeRecordV3 *>(
            packed_data)[static_cast<std::size_t>(index)];
        TopologyEdgeRecord result{};
        result.source = packed.source;
        result.target = packed.target;
        result.source_edge_id = packed.edge_and_orientation & packed_id_mask;
        result.orientation =
            static_cast<std::uint8_t>(packed.edge_and_orientation >> packed_id_bits);
        return result;
    }

    std::uint64_t MappedTopologyCsrOffsetColumn::at(std::uint64_t index) const
    {
        if (index >= size)
            throw std::out_of_range("TOPOLOGY CSR offset index");
        if (data != nullptr)
            return data[static_cast<std::size_t>(index)];
        if (packed_data == nullptr)
            fail("packed CSR offset access");
        return static_cast<const std::uint32_t *>(packed_data)[static_cast<std::size_t>(index)];
    }

    TopologyArcRecord MappedTopologyArcColumn::at(std::uint64_t index) const
    {
        if (index >= size)
            throw std::out_of_range("TOPOLOGY CSR arc index");
        if (data != nullptr)
            return data[static_cast<std::size_t>(index)];
        if (packed_data == nullptr)
            fail("packed CSR arc access");
        const auto &packed = static_cast<const PackedTopologyArcRecordV3 *>(
            packed_data)[static_cast<std::size_t>(index)];
        TopologyArcRecord result{};
        result.neighbor = packed.neighbor;
        result.edge = packed.edge_and_flags & packed_id_mask;
        result.flags = static_cast<std::uint8_t>(packed.edge_and_flags >> packed_id_bits);
        return result;
    }

    void validate_topology_view_structure(const TopologyViewData &data)
    {
        if (!is_little_endian())
        {
            throw std::runtime_error("TOPOLOGY requires a little-endian host");
        }
        if ((data.flags & ~known_header_flags) != 0)
            fail("header flags");

        const std::uint64_t component_count = count(data.components.size(), "component count");
        const std::uint64_t node_count = count(data.nodes.size(), "node count");
        const std::uint64_t edge_count = count(data.edges.size(), "edge count");
        const std::uint64_t arc_count = count(data.csr_arcs.size(), "arc count");
        const std::uint64_t block_count = count(data.blocks.size(), "block count");
        const std::uint64_t block_nodes = count(data.block_nodes.size(), "block nodes");
        const std::uint64_t block_input_edges =
            count(data.block_input_edge_ids.size(), "block input edges");
        const std::uint64_t cuts = count(data.cuts.size(), "cuts");
        const std::uint64_t cut_incidences = count(data.cut_incidences.size(), "cut incidences");

        if (data.csr_offsets.size() != data.nodes.size() + 1u || data.csr_offsets.empty() ||
            data.csr_offsets.front() != 0 || data.csr_offsets.back() != arc_count ||
            arc_count != multiply(edge_count, 2, "CSR arc count"))
        {
            fail("CSR columns");
        }
        for (std::size_t i = 1; i < data.csr_offsets.size(); ++i)
        {
            if (data.csr_offsets[i - 1] > data.csr_offsets[i] || data.csr_offsets[i] > arc_count)
                fail("CSR offsets");
        }
        if (data.block_input_orientations.size() != data.block_input_edge_ids.size() ||
            data.block_input_endpoints.size() != data.block_input_edge_ids.size())
        {
            fail("block input columns");
        }
        const bool has_block_node_degrees = (data.flags & has_block_node_degree_codes_flag) != 0;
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
        for (const TopologyNodeRecord &node : data.nodes)
        {
            if ((node.flags & ~allowed_node_flags) != 0)
                fail("node flags");
            if (has_snarl_ready_metadata)
            {
                if ((node.reserved & node_snarl_ready_valid_mask) == 0)
                {
                    fail("snarl-ready node metadata missing");
                }
                const std::uint32_t bad_class = (node.reserved & node_snarl_ready_bad_class_mask) >>
                                                node_snarl_ready_bad_class_shift;
                if (bad_class > 2u)
                    fail("snarl-ready node bad class");
            }
            else if (node.reserved != 0)
            {
                fail("reserved node metadata");
            }
        }
        for (const TopologyEdgeRecord &edge : data.edges)
        {
            if (edge.source >= node_count || edge.target >= node_count)
                fail("edge endpoints");
        }
        for (const TopologyArcRecord &arc : data.csr_arcs)
        {
            if (arc.neighbor >= node_count || arc.edge >= edge_count ||
                (arc.flags & ~allowed_arc_flags) != 0)
                fail("CSR arc");
        }
        for (const TopologyComponentRecord &component : data.components)
        {
            validate_range(component.node_begin, component.node_end, node_count, "component nodes");
            validate_range(component.edge_begin, component.edge_end, edge_count, "component edges");
            validate_range(component.block_begin, component.block_end, block_count,
                           "component blocks");
            validate_range(component.cut_begin, component.cut_end, cuts, "component cuts");
        }
        for (std::size_t i = 0; i < data.blocks.size(); ++i)
        {
            const TopologyBlockRecord &block = data.blocks[i];
            if (block.block != i || block.component >= component_count)
                fail("block identity");
            validate_range(block.node_begin, block.node_end, block_nodes, "block nodes");
            const std::uint64_t local_nodes = block.node_end - block.node_begin;
            validate_range(block.input_edge_begin, block.input_edge_end, block_input_edges,
                           "block input edges");
            for (std::uint64_t j = block.node_begin; j != block.node_end; ++j)
            {
                if (data.block_nodes[static_cast<std::size_t>(j)] >= node_count)
                {
                    fail("block node");
                }
            }
            for (std::uint64_t j = block.input_edge_begin; j != block.input_edge_end; ++j)
            {
                const auto &endpoint = data.block_input_endpoints[static_cast<std::size_t>(j)];
                if (endpoint.source >= local_nodes || endpoint.target >= local_nodes)
                {
                    fail("block input endpoints");
                }
                if (data.block_input_edge_ids[static_cast<std::size_t>(j)] >= edge_count)
                {
                    fail("block input edge id");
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
        for (const TopologyCutRecord &cut : data.cuts)
        {
            if (cut.node >= node_count || cut.component >= component_count)
                fail("cut identity");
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

    void validate_topology_view_data(const TopologyViewData &data)
    {
        validate_topology_view_structure(data);
        if (data.shard_index == std::numeric_limits<std::uint64_t>::max())
        {
            fail("missing shard binding");
        }
    }

    void write_topology_view(std::ostream &out, const TopologyViewData &data)
    {
        validate_topology_view_data(data);
        std::uint64_t flags = data.flags;
        for (const TopologyArcRecord &arc : data.csr_arcs)
        {
            if (arc.flags != 0)
                flags |= has_self_loop_incidences_flag;
        }
        const bool packed = can_pack_v3(data);
        write_topology_view_columns(out, data.shard_index, data.shard_offset, data.shard_size,
                                    flags, packed ? format_version_v3 : format_version,
                                    packed ? packed_v3_columns(data) : columns(data),
                                    can_write_exact_degrees(data) ? &data : nullptr);
    }

    void validate_topology_view_stream_data(const TopologyViewStreamData &data)
    {
        if (!is_little_endian())
        {
            throw std::runtime_error("TOPOLOGY requires a little-endian host");
        }
        if (data.shard_index == std::numeric_limits<std::uint64_t>::max())
        {
            fail("missing shard binding");
        }
        for (std::size_t i = 0; i != topology_view_array_count; ++i)
        {
            const TopologyViewStreamColumn &source = data.columns[i];
            native_size(source.values, "stream column count");
            if (source.values != 0 && source.write == nullptr)
                fail("stream column writer");
        }
        validate_topology_stream_columns(columns(data), data.flags);
    }

    void write_topology_view(std::ostream &out, const TopologyViewStreamData &data)
    {
        validate_topology_view_stream_data(data);
        write_topology_view_columns(out, data.shard_index, data.shard_offset, data.shard_size,
                                    data.flags, format_version, columns(data));
    }

    TopologyViewData &TopologyViewBuilder::begin(std::uint64_t flags)
    {
        if ((flags & ~known_header_flags) != 0)
            fail("builder flags");
        data_ = TopologyViewData{};
        data_.flags = flags;
        active_ = true;
        return data_;
    }

    TopologyViewData &TopologyViewBuilder::begin_from(TopologyViewData seed)
    {
        if ((seed.flags & ~known_header_flags) != 0)
            fail("builder flags");
        data_ = std::move(seed);
        active_ = true;
        return data_;
    }

    void TopologyViewBuilder::set_shard_binding(std::uint64_t shard_index,
                                                std::uint64_t shard_offset,
                                                std::uint64_t shard_size)
    {
        require_active();
        data_.shard_index = shard_index;
        data_.shard_offset = shard_offset;
        data_.shard_size = shard_size;
    }

    void TopologyViewBuilder::set_flags(std::uint64_t flags)
    {
        require_active();
        if ((flags & ~known_header_flags) != 0)
            fail("builder flags");
        if ((flags & has_block_node_degree_codes_flag) != 0 &&
            data_.block_node_degree_codes.size() < data_.block_nodes.size())
        {
            data_.block_node_degree_codes.resize(data_.block_nodes.size(), 0u);
        }
        if ((flags & has_block_node_degree_codes_flag) == 0 &&
            !data_.block_node_degree_codes.empty())
        {
            fail("builder block degree column state");
        }
        data_.flags = flags;
    }

    TopologyViewData &TopologyViewBuilder::data()
    {
        require_active();
        return data_;
    }

    const TopologyViewData &TopologyViewBuilder::data() const
    {
        require_active();
        return data_;
    }

    void TopologyViewBuilder::reserve_blocks(std::uint64_t block_count,
                                             std::uint64_t block_node_count,
                                             std::uint64_t block_input_edge_count)
    {
        require_active();
        data_.blocks.reserve(native_size(
            add(count(data_.blocks.size(), "block reserve"), block_count, "block reserve"),
            "block reserve"));
        data_.block_nodes.reserve(
            native_size(add(count(data_.block_nodes.size(), "block node reserve"), block_node_count,
                            "block node reserve"),
                        "block node reserve"));
        data_.block_node_degree_codes.reserve(
            native_size(add(count(data_.block_node_degree_codes.size(), "block degree reserve"),
                            block_node_count, "block degree reserve"),
                        "block degree reserve"));
        data_.block_input_edge_ids.reserve(
            native_size(add(count(data_.block_input_edge_ids.size(), "block input reserve"),
                            block_input_edge_count, "block input reserve"),
                        "block input reserve"));
        data_.block_input_orientations.reserve(
            native_size(add(count(data_.block_input_orientations.size(), "block input reserve"),
                            block_input_edge_count, "block input reserve"),
                        "block input reserve"));
        data_.block_input_endpoints.reserve(
            native_size(add(count(data_.block_input_endpoints.size(), "block input reserve"),
                            block_input_edge_count, "block input reserve"),
                        "block input reserve"));
    }

    std::uint32_t TopologyViewBuilder::append_block(const TopologyViewBlockColumns &block)
    {
        require_active();
        if (block.node_count != 0 && block.nodes == nullptr)
            fail("builder block nodes");
        if (block.input_edge_count != 0 &&
            (block.input_edge_ids == nullptr || block.input_orientations == nullptr ||
             block.input_endpoints == nullptr))
        {
            fail("builder block input columns");
        }
        if (data_.blocks.size() >= static_cast<std::size_t>(invalid_id))
        {
            fail("builder block id");
        }
        const std::size_t node_count = native_size(block.node_count, "builder block nodes");
        const std::size_t input_edge_count =
            native_size(block.input_edge_count, "builder block input edges");

        const bool degree_input = block.block_node_degree_codes != nullptr;
        if (degree_input)
            data_.flags |= has_block_node_degree_codes_flag;
        const bool degree_enabled = (data_.flags & has_block_node_degree_codes_flag) != 0 ||
                                    !data_.block_node_degree_codes.empty();
        if (degree_enabled && data_.block_node_degree_codes.size() < data_.block_nodes.size())
        {
            data_.block_node_degree_codes.resize(data_.block_nodes.size(), 0u);
        }
        if (data_.block_node_degree_codes.size() > data_.block_nodes.size())
        {
            fail("builder block degree column state");
        }

        TopologyBlockRecord record{};
        record.block = static_cast<std::uint32_t>(data_.blocks.size());
        record.component = block.component;
        record.node_begin = count(data_.block_nodes.size(), "builder block node begin");
        if (node_count != 0)
        {
            data_.block_nodes.insert(data_.block_nodes.end(), block.nodes,
                                     block.nodes + node_count);
        }
        if (degree_enabled)
        {
            if (degree_input)
            {
                for (std::size_t i = 0; i != node_count; ++i)
                {
                    const std::uint8_t code = block.block_node_degree_codes[i];
                    if ((code & static_cast<std::uint8_t>(~0x0fu)) != 0u)
                    {
                        fail("block node degree code");
                    }
                    data_.block_node_degree_codes.push_back(code);
                }
            }
            else
            {
                data_.block_node_degree_codes.insert(data_.block_node_degree_codes.end(),
                                                     node_count, 0u);
            }
        }
        record.node_end = count(data_.block_nodes.size(), "builder block node end");

        record.input_edge_begin =
            count(data_.block_input_edge_ids.size(), "builder block input begin");
        if (input_edge_count != 0)
        {
            data_.block_input_edge_ids.insert(data_.block_input_edge_ids.end(),
                                              block.input_edge_ids,
                                              block.input_edge_ids + input_edge_count);
            data_.block_input_orientations.insert(data_.block_input_orientations.end(),
                                                  block.input_orientations,
                                                  block.input_orientations + input_edge_count);
            data_.block_input_endpoints.insert(data_.block_input_endpoints.end(),
                                               block.input_endpoints,
                                               block.input_endpoints + input_edge_count);
        }
        record.input_edge_end = count(data_.block_input_edge_ids.size(), "builder block input end");
        data_.blocks.push_back(record);
        return record.block;
    }

    void TopologyViewBuilder::validate_ready_to_write() const
    {
        require_active();
        validate_topology_view_data(data_);
    }

    TopologyViewData TopologyViewBuilder::finish()
    {
        require_active();
        active_ = false;
        return std::move(data_);
    }

    void TopologyViewBuilder::require_active() const
    {
        if (!active_)
            throw std::runtime_error("TOPOLOGY builder is not active");
    }

    class SpooledTopologyViewCollector::Impl
    {
      public:
        explicit Impl(const std::string &spool_directory)
            : directory(spool_directory, "BUBBLEFINDER_TOPOLOGY_SPOOL_DIR")
        {
            if (directory.path().compare(0, 6, "/abga/") != 0)
            {
                throw std::runtime_error("unsafe BUBBLEFINDER_TOPOLOGY_SPOOL_DIR '" +
                                         directory.path() + "': must resolve below /abga");
            }
            if (::access(directory.path().c_str(), W_OK | X_OK) != 0)
            {
                const int error = errno;
                throw std::runtime_error("cannot use BUBBLEFINDER_TOPOLOGY_SPOOL_DIR '" +
                                         directory.path() + "': " + std::strerror(error));
            }
            for (ColumnSpool &spool : spools)
                spool.set_directory(&directory);
        }

        void set_shard_binding(std::uint64_t index, std::uint64_t offset,
                               std::uint64_t size) noexcept
        {
            shard_index = index;
            shard_offset = offset;
            shard_size = size;
        }

        void set_flags(std::uint64_t next_flags)
        {
            if ((next_flags & ~known_header_flags) != 0)
                fail("collector flags");
            flags = next_flags;
        }

        std::uint64_t effective_flags() const noexcept
        {
            std::uint64_t out = flags;
            if (saw_self_loop_arc)
                out |= has_self_loop_incidences_flag;
            return out;
        }

        void reset()
        {
            shard_index = std::numeric_limits<std::uint64_t>::max();
            shard_offset = 0;
            shard_size = 0;
            flags = 0;
            saw_self_loop_arc = false;
            node_reserved_nonzero = false;
            node_missing_snarl_metadata = false;
            node_bad_class_invalid = false;
            for (ColumnSpool &spool : spools)
                spool.reset();
        }

        std::uint64_t count(TopologyViewArray array) const
        {
            return spools[array_index(array)].values();
        }

        template <class T>
        void append_value(TopologyViewArray array, const T &value, std::string_view what)
        {
            static_assert(std::is_trivially_copyable<T>::value,
                          "TOPOLOGY columns must be trivially copyable");
            spools[array_index(array)].append(&value, sizeof(T), what);
        }

        void append_node(const TopologyNodeRecord &record)
        {
            if ((record.flags & ~allowed_node_flags) != 0)
                fail("node flags");
            if (record.reserved != 0)
                node_reserved_nonzero = true;
            if ((record.reserved & node_snarl_ready_valid_mask) == 0)
            {
                node_missing_snarl_metadata = true;
            }
            const std::uint32_t bad_class = (record.reserved & node_snarl_ready_bad_class_mask) >>
                                            node_snarl_ready_bad_class_shift;
            if (bad_class > 2u)
                node_bad_class_invalid = true;
            append_value(TopologyViewArray::node_records, record, "node record");
        }

        void append_csr_arc(const TopologyArcRecord &record)
        {
            if ((record.flags & ~allowed_arc_flags) != 0)
                fail("CSR arc");
            if (record.flags != 0)
                saw_self_loop_arc = true;
            append_value(TopologyViewArray::csr_arcs, record, "CSR arc");
        }

        void append_block_node_degree_code(std::uint8_t code)
        {
            if ((code & static_cast<std::uint8_t>(~0x0fu)) != 0u)
            {
                fail("block node degree code");
            }
            append_value(TopologyViewArray::block_node_degree_codes, code,
                         "block node degree code");
        }

        TopologyViewStreamData stream_data() const
        {
            TopologyViewStreamData data;
            data.shard_index = shard_index;
            data.shard_offset = shard_offset;
            data.shard_size = shard_size;
            data.flags = effective_flags();
            for (std::size_t i = 0; i != topology_view_array_count; ++i)
            {
                data.columns[i].values = spools[i].values();
                data.columns[i].write = write_spooled_column;
                data.columns[i].context = &spools[i];
            }
            return data;
        }

        void validate() const
        {
            const TopologyViewStreamData data = stream_data();
            validate_topology_view_stream_data(data);
            const bool has_snarl_metadata = (data.flags & has_snarl_ready_node_metadata_flag) != 0;
            if (has_snarl_metadata)
            {
                if (node_missing_snarl_metadata)
                    fail("snarl-ready node metadata missing");
                if (node_bad_class_invalid)
                    fail("snarl-ready node bad class");
            }
            else if (node_reserved_nonzero)
            {
                fail("reserved node metadata");
            }
        }

        secure_temp::PrivateDirectory directory;
        std::uint64_t shard_index = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t flags = 0;
        std::array<ColumnSpool, topology_view_array_count> spools{};
        bool saw_self_loop_arc = false;
        bool node_reserved_nonzero = false;
        bool node_missing_snarl_metadata = false;
        bool node_bad_class_invalid = false;
    };

    SpooledTopologyViewCollector::SpooledTopologyViewCollector(const std::string &spool_directory)
        : impl_(std::make_unique<Impl>(spool_directory))
    {
    }

    SpooledTopologyViewCollector::~SpooledTopologyViewCollector() = default;
    SpooledTopologyViewCollector::SpooledTopologyViewCollector(
        SpooledTopologyViewCollector &&) noexcept = default;
    SpooledTopologyViewCollector &
    SpooledTopologyViewCollector::operator=(SpooledTopologyViewCollector &&) noexcept = default;

    SpooledTopologyViewCollector::Impl &SpooledTopologyViewCollector::impl()
    {
        if (impl_ == nullptr)
            throw std::runtime_error("TOPOLOGY collector is moved-from");
        return *impl_;
    }

    const SpooledTopologyViewCollector::Impl &SpooledTopologyViewCollector::impl() const
    {
        if (impl_ == nullptr)
            throw std::runtime_error("TOPOLOGY collector is moved-from");
        return *impl_;
    }

    void SpooledTopologyViewCollector::set_shard_binding(std::uint64_t shard_index,
                                                         std::uint64_t shard_offset,
                                                         std::uint64_t shard_size) noexcept
    {
        if (impl_ != nullptr)
        {
            impl_->set_shard_binding(shard_index, shard_offset, shard_size);
        }
    }

    void SpooledTopologyViewCollector::set_flags(std::uint64_t next_flags)
    {
        impl().set_flags(next_flags);
    }

    std::uint64_t SpooledTopologyViewCollector::flags() const noexcept
    {
        return impl_ == nullptr ? 0 : impl_->effective_flags();
    }

    std::uint64_t SpooledTopologyViewCollector::count(TopologyViewArray array) const
    {
        return impl().count(array);
    }

    void SpooledTopologyViewCollector::reset()
    {
        impl().reset();
    }

    void SpooledTopologyViewCollector::append_component(const TopologyComponentRecord &record)
    {
        impl().append_value(TopologyViewArray::components, record, "component record");
    }

    void SpooledTopologyViewCollector::append_node(const TopologyNodeRecord &record)
    {
        impl().append_node(record);
    }

    void SpooledTopologyViewCollector::append_edge(const TopologyEdgeRecord &record)
    {
        impl().append_value(TopologyViewArray::edge_records, record, "edge record");
    }

    void SpooledTopologyViewCollector::append_csr_offset(std::uint64_t offset)
    {
        impl().append_value(TopologyViewArray::csr_offsets, offset, "CSR offset");
    }

    void SpooledTopologyViewCollector::append_csr_arc(const TopologyArcRecord &record)
    {
        impl().append_csr_arc(record);
    }

    void SpooledTopologyViewCollector::append_block(const TopologyBlockRecord &record)
    {
        impl().append_value(TopologyViewArray::blocks, record, "block record");
    }

    void SpooledTopologyViewCollector::append_block_node(std::uint32_t node)
    {
        impl().append_value(TopologyViewArray::block_nodes, node, "block node");
    }

    void SpooledTopologyViewCollector::append_block_node_degree_code(std::uint8_t code)
    {
        impl().append_block_node_degree_code(code);
    }

    void SpooledTopologyViewCollector::append_block_input_edge_id(std::uint32_t edge_id)
    {
        impl().append_value(TopologyViewArray::block_input_edge_ids, edge_id,
                            "block input edge id");
    }

    void SpooledTopologyViewCollector::append_block_input_orientation(std::uint8_t orientation)
    {
        impl().append_value(TopologyViewArray::block_input_orientations, orientation,
                            "block input orientation");
    }

    void
    SpooledTopologyViewCollector::append_block_input_endpoint(const TopologyEndpointRecord &record)
    {
        impl().append_value(TopologyViewArray::block_input_endpoints, record,
                            "block input endpoint");
    }

    void SpooledTopologyViewCollector::append_block_input_edge(
        std::uint32_t edge_id, std::uint8_t orientation, const TopologyEndpointRecord &endpoints)
    {
        append_block_input_edge_id(edge_id);
        append_block_input_orientation(orientation);
        append_block_input_endpoint(endpoints);
    }

    void SpooledTopologyViewCollector::append_cut(const TopologyCutRecord &record)
    {
        impl().append_value(TopologyViewArray::cuts, record, "cut record");
    }

    void
    SpooledTopologyViewCollector::append_cut_incidence(const TopologyCutIncidenceRecord &record)
    {
        impl().append_value(TopologyViewArray::cut_incidences, record, "cut incidence");
    }

    TopologyViewStreamData SpooledTopologyViewCollector::stream_data() const
    {
        return impl().stream_data();
    }

    void SpooledTopologyViewCollector::validate() const
    {
        impl().validate();
    }

    void SpooledTopologyViewCollector::write(std::ostream &out) const
    {
        validate();
        write_topology_view(out, stream_data());
    }

    const SectionDescriptor *MappedTopologyView::find_section(const Reader &reader,
                                                              std::uint64_t shard_index)
    {
        return section_for_shard(reader, shard_index);
    }

    MappedTopologyView MappedTopologyView::bind(const void *mapped_file,
                                                std::uint64_t mapped_file_size,
                                                const SectionDescriptor &section,
                                                const ShardDescriptor &shard,
                                                std::uint64_t expected_shard_index)
    {
        if (!is_little_endian())
            throw std::runtime_error("TOPOLOGY requires a little-endian host");
        if (mapped_file == nullptr)
            fail("mapping");
        native_size(mapped_file_size, "mapped source size");
        const std::uint64_t file_size = mapped_file_size;
        if (section.type != topology_section_type ||
            section.size < sizeof(TopologyViewPreambleDisk) ||
            add(section.offset, section.size, "section end") > file_size)
        {
            fail("section bounds");
        }
        const auto *file = static_cast<const std::uint8_t *>(mapped_file);
        const std::uint8_t *section_bytes = file + section.offset;
        TopologyViewPreambleDisk preamble{};
        std::memcpy(&preamble, section_bytes, sizeof(preamble));
        const bool supported_version = preamble.version == format_version_v1 ||
                                       preamble.version == format_version ||
                                       preamble.version == format_version_v3;
        const std::uint64_t minimum_header_bytes =
            preamble.version == format_version_v1
                ? static_cast<std::uint64_t>(sizeof(TopologyViewHeaderDiskV1))
                : static_cast<std::uint64_t>(sizeof(TopologyViewHeaderDisk));
        if (preamble.magic != magic || !supported_version ||
            preamble.header_offset < sizeof(preamble) || preamble.header_offset > section.size)
        {
            fail(std::string("preamble magic=") +
                 std::string(preamble.magic.begin(), preamble.magic.end()) +
                 " version=" + std::to_string(preamble.version) +
                 " supported=" + std::to_string(supported_version ? 1 : 0) +
                 " header_offset=" + std::to_string(preamble.header_offset) +
                 " section_size=" + std::to_string(section.size) +
                 " min_preamble=" + std::to_string(sizeof(preamble)));
        }
        if (section.size - preamble.header_offset < minimum_header_bytes)
        {
            fail("preamble header bounds");
        }
        const std::uint8_t *header_bytes = section_bytes + preamble.header_offset;
        if (reinterpret_cast<std::uintptr_t>(header_bytes) % alignof(TopologyViewHeaderDisk) != 0)
        {
            fail("header alignment");
        }
        TopologyViewHeaderDisk promoted_header{};
        const TopologyViewHeaderDisk *header = nullptr;
        bool use_promoted_header = false;
        if (preamble.version == format_version_v1)
        {
            const auto *old_header =
                reinterpret_cast<const TopologyViewHeaderDiskV1 *>(header_bytes);
            if (old_header->magic != magic || old_header->version != format_version_v1 ||
                old_header->header_bytes != sizeof(TopologyViewHeaderDiskV1))
            {
                fail("v1 header binding");
            }
            promoted_header = promote_v1_header(*old_header);
            header = &promoted_header;
            use_promoted_header = true;
        }
        else
        {
            header = reinterpret_cast<const TopologyViewHeaderDisk *>(header_bytes);
            if (header->magic != magic || header->version != preamble.version ||
                (header->version != format_version && header->version != format_version_v3) ||
                header->header_bytes != sizeof(TopologyViewHeaderDisk))
            {
                fail("header binding");
            }
        }
        if (header->total_bytes != section.size || header->shard_index != expected_shard_index ||
            header->shard_offset != shard.offset || header->shard_size != shard.size ||
            header->component_count != shard.counts.components ||
            header->node_count != shard.counts.nodes || header->edge_count != shard.counts.edges ||
            header->block_count != shard.counts.blocks)
        {
            fail("header binding");
        }
        validate_header(*header, preamble.header_offset, section.size);

        if (shard.size < 16 || add(shard.offset, shard.size, "shard end") > file_size)
        {
            fail("shard bounds");
        }
        const std::uint8_t *shard_bytes = file + shard.offset;
        const std::uint64_t mapping_count = read_u64(shard_bytes);
        const std::uint64_t payload_size = read_u64(shard_bytes + sizeof(std::uint64_t));
        if (mapping_count != 0 && mapping_count != shard.counts.nodes)
            fail("mapping count");
        const std::uint64_t serialised_size = add(
            add(16, multiply(mapping_count, sizeof(std::uint64_t), "mapping bytes"), "mapping end"),
            payload_size, "payload end");
        if (serialised_size != shard.size)
            fail("shard serialisation");

        MappedTopologyView view;
        view.file_bytes_ = file;
        view.file_size_ = file_size;
        view.section_ = section;
        view.shard_ = shard;
        view.header_bytes_ = header_bytes;
        view.mapping_bytes_ = shard_bytes + 16;
        if (use_promoted_header)
        {
            view.header_storage_ = promoted_header;
            view.use_header_storage_ = true;
            view.header_ = nullptr;
        }
        else
        {
            view.header_ = header;
        }
        view.mapping_count_ = mapping_count;
        view.identity_mapping_ = mapping_count == 0;
        if ((header->flags & has_exact_block_degrees_flag) != 0u)
        {
            const auto last = header->arrays[array_index(TopologyViewArray::cut_incidences)];
            const auto offset =
                align(add(last.offset,
                          multiply(last.count, sizeof(TopologyCutIncidenceRecord), "last column"),
                          "last column end"),
                      "degree trailer alignment");
            const auto relative_limit = section.size - preamble.header_offset;
            if (offset > relative_limit || relative_limit - offset < sizeof(ExactDegreeTrailer))
                fail("exact degree trailer bounds");
            ExactDegreeTrailer degree_header;
            std::memcpy(&degree_header, header_bytes + offset, sizeof(degree_header));
            if (degree_header.magic != ExactDegreeTrailer{}.magic || degree_header.version != 1u ||
                (degree_header.word_bytes != 4u && degree_header.word_bytes != 8u) ||
                degree_header.nodes !=
                    header->arrays[array_index(TopologyViewArray::block_nodes)].count)
                fail("exact degree trailer header");
            const auto bytes = multiply(degree_header.nodes, 2u * degree_header.word_bytes,
                                        "exact degree payload");
            if (bytes != relative_limit - offset - sizeof(degree_header))
                fail("exact degree payload bounds");
            view.exact_degrees_ = {header_bytes + offset + sizeof(degree_header),
                                   degree_header.nodes, degree_header.word_bytes};
        }
        view.binding_id_ = binding_detail::next_id();
        return view;
    }

    MappedTopologyView
    MappedTopologyView::bind_owned_once(const TopologyViewData &data,
                                        const LiveTopologyLogicalBinding &binding)
    {
        // Full check once per index part, and callers share the result
        validate_topology_view_structure(data);
        if (binding.shard_index == std::numeric_limits<std::uint64_t>::max() ||
            data.components.size() != binding.counts.components ||
            data.nodes.size() != binding.counts.nodes ||
            data.edges.size() != binding.counts.edges ||
            data.blocks.size() != binding.counts.blocks)
        {
            fail("owned logical binding");
        }
        const MappedColumn<std::uint64_t> mapping = binding.local_to_global;
        if ((mapping.size != 0u &&
             (mapping.size != data.nodes.size() || mapping.data == nullptr)) ||
            (mapping.size == 0u && mapping.data != nullptr))
        {
            fail("owned mapping binding");
        }
        if (mapping.empty())
        {
            if (binding.global_node_begin > binding.global_node_count ||
                data.nodes.size() > binding.global_node_count - binding.global_node_begin)
            {
                fail("owned contiguous mapping range");
            }
        }
        else
        {
            for (std::uint64_t i = 0; i != mapping.size; ++i)
            {
                if (mapping.data[static_cast<std::size_t>(i)] >= binding.global_node_count)
                {
                    fail("owned mapping range");
                }
            }
            detail::require_injective_mapping(mapping.data, mapping.size,
                                              "invalid TOPOLOGY section: owned mapping duplicate",
                                              binding.global_node_count);
        }

        MappedTopologyView view;
        view.section_.type = topology_section_type;
        view.shard_.counts = binding.counts;
        TopologyViewHeaderDisk &header = view.header_storage_;
        header.magic = magic;
        header.version = format_version;
        header.header_bytes = sizeof(TopologyViewHeaderDisk);
        header.shard_index = binding.shard_index;
        header.shard_offset = 0u;
        header.shard_size = 0u;
        header.flags = required_header_flags | data.flags;
        header.component_count = data.components.size();
        header.node_count = data.nodes.size();
        header.edge_count = data.edges.size();
        header.block_count = data.blocks.size();
        header.arc_count = data.csr_arcs.size();
        header.cut_count = data.cuts.size();
        header.cut_incidence_count = data.cut_incidences.size();

        const auto bind_column = [&](TopologyViewArray array, const auto &values)
        {
            const std::size_t column_index = static_cast<std::size_t>(array);
            const void *bytes = values.empty() ? nullptr : static_cast<const void *>(values.data());
            const std::uint64_t count = static_cast<std::uint64_t>(values.size());
            view.owned_columns_[column_index] = {bytes, count};
            header.arrays[column_index].count = count;
        };
        bind_column(TopologyViewArray::components, data.components);
        bind_column(TopologyViewArray::node_records, data.nodes);
        bind_column(TopologyViewArray::edge_records, data.edges);
        bind_column(TopologyViewArray::csr_offsets, data.csr_offsets);
        bind_column(TopologyViewArray::csr_arcs, data.csr_arcs);
        bind_column(TopologyViewArray::blocks, data.blocks);
        bind_column(TopologyViewArray::block_nodes, data.block_nodes);
        bind_column(TopologyViewArray::block_node_degree_codes, data.block_node_degree_codes);
        bind_column(TopologyViewArray::block_input_edge_ids, data.block_input_edge_ids);
        bind_column(TopologyViewArray::block_input_orientations, data.block_input_orientations);
        bind_column(TopologyViewArray::block_input_endpoints, data.block_input_endpoints);
        bind_column(TopologyViewArray::cuts, data.cuts);
        bind_column(TopologyViewArray::cut_incidences, data.cut_incidences);

        view.mapping_words_ = mapping.data;
        view.mapping_count_ = mapping.size;
        view.global_node_count_ = binding.global_node_count;
        view.global_node_begin_ = binding.global_node_begin;
        view.identity_mapping_ = mapping.empty();
        view.use_header_storage_ = true;
        view.use_owned_columns_ = true;
        view.live_logical_binding_ = true;
        view.binding_id_ = binding_detail::next_id();
        return view;
    }

    void write_topology_view_owned_validated(std::ostream &out, const TopologyViewData &data,
                                             const MappedTopologyView &validated,
                                             std::uint64_t shard_index, std::uint64_t shard_offset,
                                             std::uint64_t shard_size)
    {
        if (!validated.valid() || validated.physical_binding() ||
            shard_index == std::numeric_limits<std::uint64_t>::max() ||
            data.shard_index != std::numeric_limits<std::uint64_t>::max() ||
            data.shard_offset != 0u || data.shard_size != 0u ||
            validated.header().shard_index != shard_index ||
            validated.header().flags != (required_header_flags | data.flags))
        {
            fail("owned validated writer binding");
        }
        const auto require_owner = [](const auto &column, const auto &owner)
        {
            const auto *const owner_data = owner.empty() ? nullptr : owner.data();
            if (column.data != owner_data ||
                column.size != static_cast<std::uint64_t>(owner.size()))
            {
                fail("owned validated writer column identity");
            }
        };
        require_owner(validated.components(), data.components);
        require_owner(validated.nodes(), data.nodes);
        require_owner(validated.edges(), data.edges);
        require_owner(validated.csr_offsets(), data.csr_offsets);
        require_owner(validated.csr_arcs(), data.csr_arcs);
        require_owner(validated.blocks(), data.blocks);
        require_owner(validated.block_nodes(), data.block_nodes);
        require_owner(validated.block_node_degree_codes(), data.block_node_degree_codes);
        require_owner(validated.block_input_edge_ids(), data.block_input_edge_ids);
        require_owner(validated.block_input_orientations(), data.block_input_orientations);
        require_owner(validated.block_input_endpoints(), data.block_input_endpoints);
        require_owner(validated.cuts(), data.cuts);
        require_owner(validated.cut_incidences(), data.cut_incidences);
        if (validated.counts().nodes != data.nodes.size() ||
            validated.counts().edges != data.edges.size() ||
            validated.counts().components != data.components.size() ||
            validated.counts().blocks != data.blocks.size())
        {
            fail("owned validated writer logical counts");
        }
        const bool packed = can_pack_v3(data);
        write_topology_view_columns(out, shard_index, shard_offset, shard_size, data.flags,
                                    packed ? format_version_v3 : format_version,
                                    packed ? packed_v3_columns(data) : columns(data),
                                    can_write_exact_degrees(data) ? &data : nullptr);
    }

    void LiveTopologyFacadeIdentity::capture_once(const MappedTopologyView &facade,
                                                  std::uint64_t expected_shard_index,
                                                  std::uint64_t expected_global_node_count)
    {
        if (active() || !facade.valid() || facade.physical_binding() ||
            facade.header().shard_index != expected_shard_index ||
            facade.logical_global_node_count() != expected_global_node_count ||
            facade.header().node_count != facade.counts().nodes ||
            facade.header().edge_count != facade.counts().edges ||
            facade.header().component_count != facade.counts().components ||
            facade.header().block_count != facade.counts().blocks)
        {
            fail("live facade identity capture");
        }
        const auto capture_column = [&](TopologyViewArray array, const auto &column)
        {
            const std::size_t index = array_index(array);
            column_data_[index] = column.data;
            column_sizes_[index] = column.size;
        };
        capture_column(TopologyViewArray::components, facade.components());
        capture_column(TopologyViewArray::node_records, facade.nodes());
        capture_column(TopologyViewArray::edge_records, facade.edges());
        capture_column(TopologyViewArray::csr_offsets, facade.csr_offsets());
        capture_column(TopologyViewArray::csr_arcs, facade.csr_arcs());
        capture_column(TopologyViewArray::blocks, facade.blocks());
        capture_column(TopologyViewArray::block_nodes, facade.block_nodes());
        capture_column(TopologyViewArray::block_node_degree_codes,
                       facade.block_node_degree_codes());
        capture_column(TopologyViewArray::block_input_edge_ids, facade.block_input_edge_ids());
        capture_column(TopologyViewArray::block_input_orientations,
                       facade.block_input_orientations());
        capture_column(TopologyViewArray::block_input_endpoints, facade.block_input_endpoints());
        capture_column(TopologyViewArray::cuts, facade.cuts());
        capture_column(TopologyViewArray::cut_incidences, facade.cut_incidences());
        const auto mapping = facade.logical_local_to_global();
        mapping_data_ = mapping.data;
        mapping_count_ = mapping.size;
        shard_index_ = expected_shard_index;
        global_node_count_ = expected_global_node_count;
        global_node_begin_ = facade.logical_global_node_begin();
        active_ = true;
    }

    void LiveTopologyFacadeIdentity::require_same(const MappedTopologyView &facade) const
    {
        if (!active() || !facade.valid() || facade.physical_binding() ||
            facade.header().shard_index != shard_index_ ||
            facade.logical_global_node_count() != global_node_count_ ||
            facade.logical_global_node_begin() != global_node_begin_)
        {
            fail("live facade identity changed during block callbacks");
        }
        const auto mapping = facade.logical_local_to_global();
        if (mapping.data != mapping_data_ || mapping.size != mapping_count_)
        {
            fail("live facade identity changed during block callbacks");
        }
        const auto require_column = [&](TopologyViewArray array, const auto &column)
        {
            const std::size_t index = array_index(array);
            if (column.data != column_data_[index] || column.size != column_sizes_[index])
            {
                fail("live facade identity changed during block callbacks");
            }
        };
        require_column(TopologyViewArray::components, facade.components());
        require_column(TopologyViewArray::node_records, facade.nodes());
        require_column(TopologyViewArray::edge_records, facade.edges());
        require_column(TopologyViewArray::csr_offsets, facade.csr_offsets());
        require_column(TopologyViewArray::csr_arcs, facade.csr_arcs());
        require_column(TopologyViewArray::blocks, facade.blocks());
        require_column(TopologyViewArray::block_nodes, facade.block_nodes());
        require_column(TopologyViewArray::block_node_degree_codes,
                       facade.block_node_degree_codes());
        require_column(TopologyViewArray::block_input_edge_ids, facade.block_input_edge_ids());
        require_column(TopologyViewArray::block_input_orientations,
                       facade.block_input_orientations());
        require_column(TopologyViewArray::block_input_endpoints, facade.block_input_endpoints());
        require_column(TopologyViewArray::cuts, facade.cuts());
        require_column(TopologyViewArray::cut_incidences, facade.cut_incidences());
    }

    void LiveTopologyFacadeIdentity::release_after_join()
    {
        if (!active())
            fail("live facade identity release");
        column_data_.fill(nullptr);
        column_sizes_.fill(0u);
        mapping_data_ = nullptr;
        mapping_count_ = 0u;
        shard_index_ = 0u;
        global_node_count_ = 0u;
        global_node_begin_ = 0u;
        active_ = false;
    }

    std::optional<MappedTopologyView> MappedTopologyView::try_bind(const void *mapped_file,
                                                                   std::uint64_t mapped_file_size,
                                                                   const Reader &reader,
                                                                   std::uint64_t shard_index)
    {
        const SectionDescriptor *section = find_section(reader, shard_index);
        if (section == nullptr)
            return std::nullopt;
        return bind(mapped_file, mapped_file_size, *section,
                    reader.shards()[static_cast<std::size_t>(shard_index)], shard_index);
    }

    const TopologyViewHeaderDisk &MappedTopologyView::header() const
    {
        if (use_header_storage_)
            return header_storage_;
        if (header_ != nullptr)
            return *header_;
        throw std::runtime_error("TOPOLOGY is not bound");
    }

    std::uint64_t MappedTopologyView::logical_global_node_count() const
    {
        if (!valid() || physical_binding())
        {
            throw std::runtime_error("TOPOLOGY has no live logical global-node binding");
        }
        return global_node_count_;
    }

    std::uint64_t MappedTopologyView::logical_global_node_begin() const
    {
        if (!valid() || physical_binding())
        {
            throw std::runtime_error("TOPOLOGY has no live logical global-node binding");
        }
        return global_node_begin_;
    }

    MappedColumn<std::uint64_t> MappedTopologyView::logical_local_to_global() const
    {
        if (!valid() || physical_binding())
        {
            throw std::runtime_error("TOPOLOGY has no live logical mapping binding");
        }
        return {mapping_words_, mapping_count_};
    }

    const SectionDescriptor &MappedTopologyView::section() const
    {
        if (!valid())
            throw std::runtime_error("TOPOLOGY is not bound");
        if (live_logical_binding_)
        {
            throw std::runtime_error("live logical TOPOLOGY has no physical section binding");
        }
        return section_;
    }

    const ShardDescriptor &MappedTopologyView::shard() const
    {
        if (!valid())
            throw std::runtime_error("TOPOLOGY is not bound");
        if (live_logical_binding_)
        {
            throw std::runtime_error("live logical TOPOLOGY has no physical shard binding");
        }
        return shard_;
    }

    std::uint64_t MappedTopologyView::global_node(std::uint64_t local_node) const
    {
        const auto &hdr = header();
        if (local_node >= hdr.node_count)
        {
            throw std::out_of_range("TOPOLOGY local node");
        }
        if (identity_mapping_)
        {
            if (!live_logical_binding_)
                return local_node;
            if (global_node_begin_ > global_node_count_ ||
                local_node > global_node_count_ - global_node_begin_)
            {
                throw std::out_of_range("TOPOLOGY global node");
            }
            return global_node_begin_ + local_node;
        }
        if (use_owned_columns_)
        {
            if (mapping_words_ == nullptr || local_node >= mapping_count_)
            {
                fail("owned mapping access");
            }
            return mapping_words_[static_cast<std::size_t>(local_node)];
        }
        return read_u64(mapping_bytes_ +
                        multiply(local_node, sizeof(std::uint64_t), "mapping offset"));
    }

#define BF_TOPOLOGY_COLUMN(method, type, field)                                                    \
    MappedColumn<type> MappedTopologyView::method() const                                          \
    {                                                                                              \
        return column<type>(TopologyViewArray::field);                                             \
    }

    BF_TOPOLOGY_COLUMN(components, TopologyComponentRecord, components)
    BF_TOPOLOGY_COLUMN(nodes, TopologyNodeRecord, node_records)
    BF_TOPOLOGY_COLUMN(blocks, TopologyBlockRecord, blocks)
    BF_TOPOLOGY_COLUMN(block_nodes, std::uint32_t, block_nodes)
    BF_TOPOLOGY_COLUMN(block_node_degree_codes, std::uint8_t, block_node_degree_codes)
    BF_TOPOLOGY_COLUMN(block_input_edge_ids, std::uint32_t, block_input_edge_ids)
    BF_TOPOLOGY_COLUMN(block_input_orientations, std::uint8_t, block_input_orientations)
    BF_TOPOLOGY_COLUMN(block_input_endpoints, TopologyEndpointRecord, block_input_endpoints)
    BF_TOPOLOGY_COLUMN(cuts, TopologyCutRecord, cuts)
    BF_TOPOLOGY_COLUMN(cut_incidences, TopologyCutIncidenceRecord, cut_incidences)

#undef BF_TOPOLOGY_COLUMN

    void MappedTopologyView::forget_owned_column(TopologyViewArray array)
    {
        if (!valid() || !use_owned_columns_ || !live_logical_binding_ ||
            array >= TopologyViewArray::count)
        {
            throw std::logic_error("TOPOLOGY column release requires a live owned facade");
        }
        owned_columns_[array_index(array)] = {};
    }

    MappedTopologyEdgeColumn MappedTopologyView::edges() const
    {
        if (!use_owned_columns_ && header().version == format_version_v3)
        {
            const auto &ref = header().arrays[array_index(TopologyViewArray::edge_records)];
            return {nullptr, header_bytes_ + ref.offset, ref.count};
        }
        const auto native = column<TopologyEdgeRecord>(TopologyViewArray::edge_records);
        return {native.data, nullptr, native.size};
    }

    MappedTopologyCsrOffsetColumn MappedTopologyView::csr_offsets() const
    {
        if (!use_owned_columns_ && header().version == format_version_v3)
        {
            const auto &ref = header().arrays[array_index(TopologyViewArray::csr_offsets)];
            return {nullptr, header_bytes_ + ref.offset, ref.count};
        }
        const auto native = column<std::uint64_t>(TopologyViewArray::csr_offsets);
        return {native.data, nullptr, native.size};
    }

    MappedTopologyArcColumn MappedTopologyView::csr_arcs() const
    {
        if (!use_owned_columns_ && header().version == format_version_v3)
        {
            const auto &ref = header().arrays[array_index(TopologyViewArray::csr_arcs)];
            return {nullptr, header_bytes_ + ref.offset, ref.count};
        }
        const auto native = column<TopologyArcRecord>(TopologyViewArray::csr_arcs);
        return {native.data, nullptr, native.size};
    }

}

// Writes and reads the index section that stores the SPQR tree of each block as packed arrays.
namespace spqr_partition_index::spqr_view
{
    namespace
    {

        constexpr std::uint64_t kAlignment = 8;
        constexpr std::size_t kIoChunk = 1u << 20;
        // Caps memory when there are millions of tiny blocks. Most sections are written once, at finish()
        constexpr std::size_t kCatalogueBatchRecords = 4096;

        bool is_little_endian() noexcept
        {
            const std::uint16_t one = 1;
            return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
        }

        [[noreturn]] void fail(std::string_view message)
        {
            throw std::runtime_error(std::string("invalid SPQRVIEW: ") + std::string(message));
        }

        std::uint64_t add(std::uint64_t left, std::uint64_t right, std::string_view what)
        {
            if (left > std::numeric_limits<std::uint64_t>::max() - right)
                fail(what);
            return left + right;
        }

        std::uint64_t multiply(std::uint64_t left, std::uint64_t right, std::string_view what)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail(what);
            }
            return left * right;
        }

        std::uint64_t count(std::size_t value, std::string_view what)
        {
            if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()))
            {
                fail(what);
            }
            return static_cast<std::uint64_t>(value);
        }

        std::uint64_t align(std::uint64_t value, std::string_view what)
        {
            const std::uint64_t remainder = value % kAlignment;
            return remainder == 0 ? value : add(value, kAlignment - remainder, what);
        }

        std::size_t array_index(SpqrBlockArray array)
        {
            const std::size_t index = static_cast<std::size_t>(array);
            if (index >= spqr_block_array_count)
                fail("block array index");
            return index;
        }

        void write_bytes(std::ostream &out, const void *source, std::uint64_t bytes)
        {
            const auto *data = static_cast<const char *>(source);
            while (bytes != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(bytes, kIoChunk);
                out.write(data, static_cast<std::streamsize>(chunk));
                if (!out)
                    throw std::runtime_error("cannot write SPQRVIEW");
                data += static_cast<std::size_t>(chunk);
                bytes -= chunk;
            }
        }

        void write_zeroes(std::ostream &out, std::uint64_t bytes)
        {
            std::array<char, kAlignment> zeroes{};
            while (bytes != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(bytes, zeroes.size());
                write_bytes(out, zeroes.data(), chunk);
                bytes -= chunk;
            }
        }

        std::uint64_t output_offset(std::ostream &out)
        {
            const std::streampos position = out.tellp();
            if (position == std::streampos(-1))
            {
                throw std::runtime_error("cannot tell SPQRVIEW output position");
            }
            const std::streamoff offset = static_cast<std::streamoff>(position);
            if (offset < 0)
                throw std::runtime_error("invalid SPQRVIEW output position");
            return static_cast<std::uint64_t>(offset);
        }

        void seek_output(std::ostream &out, std::uint64_t offset)
        {
            if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
            {
                throw std::runtime_error("SPQRVIEW output offset does not fit stream");
            }
            out.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!out)
                throw std::runtime_error("cannot seek SPQRVIEW output");
        }

        struct Column
        {
            SpqrBlockArray array = SpqrBlockArray::node_types;
            const void *data = nullptr;
            std::uint64_t values = 0;
            std::uint64_t stride = 0;
        };

        template <class T> Column column(SpqrBlockArray array, const std::vector<T> &values)
        {
            static_assert(std::is_trivially_copyable<T>::value,
                          "SPQRVIEW columns must be trivially copyable");
            return {array, values.empty() ? nullptr : values.data(),
                    count(values.size(), "column count"), sizeof(T)};
        }

        template <class T>
        Column external_column(SpqrBlockArray array, const std::vector<T> &values, bool external)
        {
            return external ? Column{array, nullptr, 0u, sizeof(T)} : column(array, values);
        }

        using BlockColumns = std::array<Column, spqr_block_array_count>;

        bool pack_static_edges(const SpqrTreeBlockData &tree) noexcept
        {
            // Pack edges only when ids fit in 31 bits (plus a tag bit). Other blocks keep the larger form
            return !tree.prefer_wide_static_edges && !tree.skeleton_edges.empty() &&
                   tree.node_types.size() <= 0x80000000ull &&
                   tree.input_edge_count <= 0x80000000ull;
        }

        Column static_edge_column(const SpqrTreeBlockData &tree)
        {
            auto value = column(SpqrBlockArray::skeleton_edges, tree.skeleton_edges);
            if (pack_static_edges(tree))
                value.stride = sizeof(PackedSpqrSkeletonEdgeRecord);
            return value;
        }

        void write_column(std::ostream &out, const Column &column)
        {
            if (column.array != SpqrBlockArray::skeleton_edges ||
                column.stride != sizeof(PackedSpqrSkeletonEdgeRecord))
            {
                write_bytes(out, column.data,
                            multiply(column.values, column.stride, "column bytes"));
                return;
            }
            const auto *edges = static_cast<const SpqrSkeletonEdgeRecord *>(column.data);
            std::array<PackedSpqrSkeletonEdgeRecord, 3276u> buffer;
            for (std::uint64_t begin = 0u; begin != column.values;)
            {
                const auto count = std::min<std::uint64_t>(buffer.size(), column.values - begin);
                for (std::uint64_t i = 0u; i != count; ++i)
                {
                    const auto &e = edges[begin + i];
                    const bool is_virtual = e.real_edge == invalid_id;
                    const auto payload = is_virtual ? e.twin_tree_node : e.real_edge;
                    if (payload >= 0x80000000u || (!is_virtual && e.twin_tree_node != invalid_id))
                        fail("static edge packed domain");
                    buffer[i] = {e.source, e.target, payload | (is_virtual ? 0x80000000u : 0u),
                                 e.virtual_id, e.twin_edge_index};
                }
                write_bytes(out, buffer.data(), count * sizeof(buffer[0]));
                begin += count;
            }
        }

        BlockColumns columns(const SpqrTreeBlockData &data)
        {
            return {
                {column(SpqrBlockArray::node_types, data.node_types),
                 column(SpqrBlockArray::node_parents, data.node_parents),
                 column(SpqrBlockArray::skeleton_node_counts, data.skeleton_node_counts),
                 column(SpqrBlockArray::child_offsets, data.child_offsets),
                 column(SpqrBlockArray::children, data.children),
                 column(SpqrBlockArray::skeleton_offsets, data.skeleton_offsets),
                 static_edge_column(data),
                 column(SpqrBlockArray::mapping_offsets, data.mapping_offsets),
                 column(SpqrBlockArray::mappings, data.mappings),
                 column(SpqrBlockArray::skeleton_csr_ranges, data.skeleton_csr_ranges),
                 column(SpqrBlockArray::skeleton_csr_offsets, data.skeleton_csr_offsets),
                 column(SpqrBlockArray::skeleton_csr_incidences, data.skeleton_csr_incidences),
                 column(SpqrBlockArray::edge_to_tree_node, data.edge_to_tree_node),
                 data.packed_sp_reduction_u31
                     ? (data.packed_sp_reduction_node_kind_bit
                            ? column(SpqrBlockArray::sp_reduction_nodes,
                                     data.packed_sp_reduction_nodes16)
                            : column(SpqrBlockArray::sp_reduction_nodes,
                                     data.packed_sp_reduction_nodes))
                     : column(SpqrBlockArray::sp_reduction_nodes, data.sp_reduction_nodes),
                 data.packed_sp_reduction_u31
                     ? column(SpqrBlockArray::sp_reduction_children,
                              data.packed_sp_reduction_children)
                     : column(SpqrBlockArray::sp_reduction_children, data.sp_reduction_children),
                 data.packed_sp_reduction_u31 ? column(SpqrBlockArray::sp_reduction_core_edges,
                                                       data.packed_sp_reduction_core_edges)
                                              : column(SpqrBlockArray::sp_reduction_core_edges,
                                                       data.sp_reduction_core_edges),
                 column(SpqrBlockArray::sp_reduction_core_nodes, data.sp_reduction_core_nodes),
                 external_column(SpqrBlockArray::sp_reduction_input_endpoints,
                                 data.sp_reduction_input_endpoints, data.external_input_endpoints),
                 external_column(SpqrBlockArray::sp_reduction_input_edge_ids,
                                 data.sp_reduction_input_edge_ids, data.external_input_edge_ids),
                 column(SpqrBlockArray::sp_reduction_core_node_inv,
                        data.sp_reduction_core_node_inv),
                 column(SpqrBlockArray::sp_reduction_stats, data.sp_reduction_stats),
                 column(SpqrBlockArray::sp_reduction_core_tree_header,
                        data.sp_reduction_core_tree_header),
                 column(SpqrBlockArray::sp_reduction_core_tree_node_types,
                        data.sp_reduction_core_tree_node_types),
                 column(SpqrBlockArray::sp_reduction_core_tree_node_parents,
                        data.sp_reduction_core_tree_node_parents),
                 column(SpqrBlockArray::sp_reduction_core_tree_child_offsets,
                        data.sp_reduction_core_tree_child_offsets),
                 column(SpqrBlockArray::sp_reduction_core_tree_children,
                        data.sp_reduction_core_tree_children),
                 column(SpqrBlockArray::sp_reduction_core_tree_skeleton_offsets,
                        data.sp_reduction_core_tree_skeleton_offsets),
                 data.packed_core_spqr_edges_u31
                     ? (data.packed_core_spqr_edges_u22_26
                            ? column(SpqrBlockArray::sp_reduction_core_tree_skeleton_edges,
                                     data.packed16_sp_reduction_core_tree_skeleton_edges)
                            : column(SpqrBlockArray::sp_reduction_core_tree_skeleton_edges,
                                     data.packed_sp_reduction_core_tree_skeleton_edges))
                     : column(SpqrBlockArray::sp_reduction_core_tree_skeleton_edges,
                              data.sp_reduction_core_tree_skeleton_edges),
                 column(SpqrBlockArray::sp_reduction_core_tree_mapping_offsets,
                        data.sp_reduction_core_tree_mapping_offsets),
                 column(SpqrBlockArray::sp_reduction_core_tree_mappings,
                        data.sp_reduction_core_tree_mappings),
                 column(SpqrBlockArray::sp_reduction_core_tree_skeleton_node_counts,
                        data.sp_reduction_core_tree_skeleton_node_counts),
                 column(SpqrBlockArray::traversal_preorder, data.traversal_preorder),
                 column(SpqrBlockArray::traversal_postorder, data.traversal_postorder),
                 column(SpqrBlockArray::parent_edge, data.transient_parent_edge),
                 column(SpqrBlockArray::parent_twin_edge, data.transient_parent_twin_edge),
                 column(SpqrBlockArray::s_membership_offsets, data.s_membership_offsets),
                 column(SpqrBlockArray::s_membership_nodes, data.s_membership_nodes),
                 column(SpqrBlockArray::microtree_slots, data.microtree_slots),
                 column(SpqrBlockArray::microtree_roots, data.microtree_roots),
                 column(SpqrBlockArray::microtree_preorder, data.microtree_preorder),
                 column(SpqrBlockArray::microtree_postorder, data.microtree_postorder)}};
        }

        bool has_sp_reduction_snapshot(const SpqrTreeBlockData &tree)
        {
            return !tree.sp_reduction_stats.empty();
        }

        bool is_empty_tree(const SpqrTreeBlockData &tree)
        {
            return tree.root == invalid_id && tree.input_edge_count == 0 &&
                   !tree.external_input_endpoints && !tree.external_input_edge_ids &&
                   !tree.packed_sp_reduction_u31 && !tree.packed_core_spqr_edges_u31 &&
                   !tree.packed_sp_reduction_node_kind_bit && !tree.packed_core_spqr_edges_u22_26 &&
                   tree.node_types.empty() && tree.node_parents.empty() &&
                   tree.skeleton_node_counts.empty() && tree.child_offsets.empty() &&
                   tree.children.empty() && tree.skeleton_offsets.empty() &&
                   tree.skeleton_edges.empty() && tree.mapping_offsets.empty() &&
                   tree.mappings.empty() && tree.skeleton_csr_ranges.empty() &&
                   tree.skeleton_csr_offsets.empty() && tree.skeleton_csr_incidences.empty() &&
                   tree.edge_to_tree_node.empty() && !has_sp_reduction_snapshot(tree);
        }

        void validate_prefix(const std::vector<std::uint32_t> &offsets, std::uint64_t payload_count,
                             std::string_view what)
        {
            if (offsets.empty())
                fail(what);
            if (offsets.front() != 0 || offsets.back() != payload_count)
                fail(what);
            for (std::size_t i = 1; i != offsets.size(); ++i)
            {
                if (offsets[i - 1u] > offsets[i] || offsets[i] > payload_count)
                {
                    fail(what);
                }
            }
        }

        void validate_csr(const SpqrTreeBlockData &tree, std::uint64_t tree_nodes,
                          std::uint64_t skeleton_edges)
        {
            const std::uint64_t csr_ranges =
                count(tree.skeleton_csr_ranges.size(), "skeleton csr ranges");
            const std::uint64_t csr_offsets =
                count(tree.skeleton_csr_offsets.size(), "skeleton csr offsets");
            const std::uint64_t csr_incidences =
                count(tree.skeleton_csr_incidences.size(), "skeleton csr incidences");

            if (csr_ranges != add(tree_nodes, 1, "skeleton csr range count"))
            {
                fail("skeleton csr ranges");
            }
            validate_prefix(tree.skeleton_csr_ranges, csr_offsets, "skeleton csr ranges");

            if (csr_offsets == 0 && (!tree.implicit_sp_csr || csr_incidences != 0u))
                fail("skeleton csr offsets");
            if (csr_offsets != 0u && (tree.skeleton_csr_offsets.front() != 0 ||
                                      tree.skeleton_csr_offsets.back() != csr_incidences))
            {
                fail("skeleton csr offsets");
            }
            for (std::size_t i = 1; i < tree.skeleton_csr_offsets.size(); ++i)
            {
                if (tree.skeleton_csr_offsets[i - 1u] > tree.skeleton_csr_offsets[i] ||
                    tree.skeleton_csr_offsets[i] > csr_incidences)
                {
                    fail("skeleton csr offsets");
                }
            }

            for (std::uint64_t local_node = 0; local_node != tree_nodes; ++local_node)
            {
                const std::uint64_t range_begin =
                    tree.skeleton_csr_ranges[static_cast<std::size_t>(local_node)];
                const std::uint64_t range_end =
                    tree.skeleton_csr_ranges[static_cast<std::size_t>(local_node + 1u)];
                const std::uint64_t skeleton_node_count =
                    tree.skeleton_node_counts[static_cast<std::size_t>(local_node)];
                if (tree.implicit_sp_csr && tree.node_types.at(local_node) <= 1u)
                {
                    if (range_begin != range_end)
                        fail("implicit SP has explicit CSR");
                    const auto begin = tree.skeleton_offsets.at(local_node);
                    const auto end = tree.skeleton_offsets.at(local_node + 1u);
                    const bool cycle = tree.node_types.at(local_node) == 0u;
                    if (cycle ? skeleton_node_count < 2u || end - begin != skeleton_node_count
                              : skeleton_node_count != 2u || begin == end)
                        fail("implicit SP shape");
                    for (auto i = begin; i < end; ++i)
                    {
                        const auto &e = tree.skeleton_edges.at(i);
                        const auto a = cycle ? i - begin : 0u;
                        const auto b = cycle ? (a + 1u) % skeleton_node_count : 1u;
                        if (!((e.source == a && e.target == b) || (e.source == b && e.target == a)))
                            fail("implicit SP endpoints");
                    }
                    continue;
                }
                if (range_end - range_begin !=
                    add(skeleton_node_count, 1, "skeleton csr node range"))
                {
                    fail("skeleton csr ranges");
                }

                const std::uint64_t skeleton_edge_begin =
                    tree.skeleton_offsets[static_cast<std::size_t>(local_node)];
                const std::uint64_t skeleton_edge_end =
                    tree.skeleton_offsets[static_cast<std::size_t>(local_node + 1u)];
                const std::uint64_t local_skeleton_edges = skeleton_edge_end - skeleton_edge_begin;
                if (skeleton_edge_end > skeleton_edges)
                    fail("skeleton csr edge range");

                for (std::uint64_t skeleton_node = 0; skeleton_node != skeleton_node_count;
                     ++skeleton_node)
                {
                    const std::uint64_t offset_index =
                        add(range_begin, skeleton_node, "skeleton csr offset index");
                    const std::uint64_t incidence_begin =
                        tree.skeleton_csr_offsets[static_cast<std::size_t>(offset_index)];
                    const std::uint64_t incidence_end =
                        tree.skeleton_csr_offsets[static_cast<std::size_t>(offset_index + 1u)];
                    for (std::uint64_t incidence = incidence_begin; incidence != incidence_end;
                         ++incidence)
                    {
                        const std::uint32_t local_edge =
                            tree.skeleton_csr_incidences[static_cast<std::size_t>(incidence)];
                        if (local_edge >= local_skeleton_edges)
                            fail("skeleton csr incidence");
                        const SpqrSkeletonEdgeRecord &edge =
                            tree.skeleton_edges[static_cast<std::size_t>(skeleton_edge_begin +
                                                                         local_edge)];
                        if (edge.source != skeleton_node && edge.target != skeleton_node)
                        {
                            fail("skeleton csr incidence endpoint");
                        }
                    }
                }
            }
        }

        bool sp_reduction_child_ref_ok(std::uint64_t child, std::uint64_t edge_count,
                                       std::uint64_t node_count) noexcept
        {
            constexpr std::uint64_t tag = 0x8000000000000000ull;
            constexpr std::uint64_t mask = 0x7fffffffffffffffull;
            const std::uint64_t payload = child & mask;
            return (child & tag) != 0 ? payload < node_count : payload < edge_count;
        }

        void validate_sp_reduction_snapshot(const SpqrTreeBlockData &tree)
        {
            if (!has_sp_reduction_snapshot(tree))
            {
                if (tree.external_input_endpoints || tree.external_input_edge_ids)
                {
                    fail("external input catalogue without SP-reduction snapshot");
                }
                return;
            }

            const bool packed = tree.packed_sp_reduction_u31;
            const bool packed16 = tree.packed_sp_reduction_node_kind_bit;
            if (packed16 && !packed)
            {
                fail("16-byte SP-reduction nodes without packed-u31 flag");
            }
            if (packed &&
                (!tree.sp_reduction_nodes.empty() || !tree.sp_reduction_children.empty() ||
                 !tree.sp_reduction_core_edges.empty()))
            {
                fail("mixed packed and wide SP-reduction columns");
            }
            if (packed16 && !tree.packed_sp_reduction_nodes.empty())
            {
                fail("mixed 16-byte and 20-byte packed SP-reduction nodes");
            }
            if (!packed16 && !tree.packed_sp_reduction_nodes16.empty())
            {
                fail("16-byte SP-reduction nodes without flag");
            }
            if (!packed && (!tree.packed_sp_reduction_nodes.empty() ||
                            !tree.packed_sp_reduction_children.empty() ||
                            !tree.packed_sp_reduction_core_edges.empty()))
            {
                fail("packed SP-reduction columns without flag");
            }
            const std::uint64_t nodes =
                count(packed ? (packed16 ? tree.packed_sp_reduction_nodes16.size()
                                         : tree.packed_sp_reduction_nodes.size())
                             : tree.sp_reduction_nodes.size(),
                      "compression nodes");
            const std::uint64_t children = count(packed ? tree.packed_sp_reduction_children.size()
                                                        : tree.sp_reduction_children.size(),
                                                 "compression children");
            const std::uint64_t core_edges =
                count(packed ? tree.packed_sp_reduction_core_edges.size()
                             : tree.sp_reduction_core_edges.size(),
                      "compression core edges");
            const std::uint64_t core_nodes =
                count(tree.sp_reduction_core_nodes.size(), "compression core nodes");
            const std::uint64_t input_endpoints =
                count(tree.sp_reduction_input_endpoints.size(), "compression input endpoints");
            const std::uint64_t input_edge_ids =
                count(tree.sp_reduction_input_edge_ids.size(), "compression input edge ids");
            const std::uint64_t stats = count(tree.sp_reduction_stats.size(), "compression stats");
            const std::uint64_t core_headers =
                count(tree.sp_reduction_core_tree_header.size(), "compression core tree header");

            if (stats != 1)
                fail("SP-reduction snapshot stats");
            const auto &snapshot_stats = tree.sp_reduction_stats.front();
            if (snapshot_stats.fully_sp_reducible > 1u || snapshot_stats.reserved[0] != 0 ||
                snapshot_stats.reserved[1] != 0 || snapshot_stats.reserved[2] != 0)
            {
                fail("SP-reduction stats flags");
            }
            if (snapshot_stats.input_edges != tree.input_edge_count)
            {
                fail("SP-reduction stats input edge count");
            }
            const std::uint64_t expected_edge_ids = tree.input_edge_count;
            const std::uint64_t expected_endpoints = 2u * tree.input_edge_count;
            if ((!tree.external_input_edge_ids && input_edge_ids != expected_edge_ids) ||
                (tree.external_input_edge_ids && input_edge_ids != 0u &&
                 input_edge_ids != expected_edge_ids))
            {
                fail("SP-reduction input edge id width");
            }
            if ((!tree.external_input_endpoints && input_endpoints != expected_endpoints) ||
                (tree.external_input_endpoints && input_endpoints != 0u &&
                 input_endpoints != expected_endpoints))
            {
                fail("SP-reduction input endpoint width");
            }
            if (snapshot_stats.macro_count != nodes)
            {
                fail("SP-reduction stats macro count");
            }
            if (snapshot_stats.core_nodes != core_nodes)
            {
                fail("SP-reduction stats core node count");
            }
            if (snapshot_stats.core_edges_count != core_edges)
            {
                fail("SP-reduction stats core edge count");
            }
            if (snapshot_stats.core_nodes > snapshot_stats.input_nodes ||
                snapshot_stats.macro_series > snapshot_stats.macro_count ||
                snapshot_stats.macro_parallel > snapshot_stats.macro_count)
            {
                fail("SP-reduction stats consistency");
            }
            const bool has_dense_core_node_inv =
                tree.sp_reduction_core_node_inv.size() == snapshot_stats.input_nodes;
            if (!tree.sp_reduction_core_node_inv.empty() && !has_dense_core_node_inv)
            {
                fail("SP-reduction core-node inverse width");
            }

            const auto check_node = [&](const auto &node)
            {
                if (node.kind != 1u && node.kind != 2u)
                    fail("SP-reduction node kind");
                if (node.reserved[0] != 0 || node.reserved[1] != 0 || node.reserved[2] != 0 ||
                    node.left >= snapshot_stats.input_nodes ||
                    node.right >= snapshot_stats.input_nodes)
                {
                    fail("SP-reduction node endpoints");
                }
                if (node.children_offset > children ||
                    node.children_count > children - node.children_offset)
                {
                    fail("SP-reduction node children");
                }
            };
            if (packed16)
            {
                for (const auto &node : tree.packed_sp_reduction_nodes16)
                {
                    const std::uint8_t kind = (node.kind_left & 0x80000000u) != 0u ? 2u : 1u;
                    const std::uint32_t left = node.kind_left & 0x7fffffffu;
                    if ((kind != 1u && kind != 2u) || left >= snapshot_stats.input_nodes ||
                        node.right >= snapshot_stats.input_nodes ||
                        node.children_offset > children ||
                        node.children_count > children - node.children_offset)
                    {
                        fail("SP-reduction node endpoints");
                    }
                }
            }
            else if (packed)
            {
                for (const auto &node : tree.packed_sp_reduction_nodes)
                    check_node(node);
            }
            else
            {
                for (const auto &node : tree.sp_reduction_nodes)
                    check_node(node);
            }
            const auto decode_packed_child = [](std::uint32_t child)
            {
                return (child & 0x80000000u) != 0u
                           ? 0x8000000000000000ull | static_cast<std::uint64_t>(child & 0x7fffffffu)
                           : static_cast<std::uint64_t>(child);
            };
            const auto check_child = [&](std::uint64_t child)
            {
                if (!sp_reduction_child_ref_ok(child, tree.input_edge_count, nodes))
                {
                    fail("SP-reduction child ref");
                }
            };
            if (packed)
            {
                for (const auto child : tree.packed_sp_reduction_children)
                {
                    check_child(decode_packed_child(child));
                }
            }
            else
            {
                for (const auto child : tree.sp_reduction_children)
                    check_child(child);
            }
            const auto check_core_edge = [&](const auto &edge, std::uint64_t child)
            {
                if (edge.source >= snapshot_stats.input_nodes ||
                    edge.target >= snapshot_stats.input_nodes ||
                    !sp_reduction_child_ref_ok(child, tree.input_edge_count, nodes))
                {
                    fail("SP-reduction core edge");
                }
            };
            if (packed)
            {
                for (const auto &edge : tree.packed_sp_reduction_core_edges)
                {
                    check_core_edge(edge, decode_packed_child(edge.child));
                }
            }
            else
            {
                for (const auto &edge : tree.sp_reduction_core_edges)
                {
                    check_core_edge(edge, edge.child);
                }
            }
            for (const std::uint32_t edge_id : tree.sp_reduction_input_edge_ids)
            {
                if (edge_id == invalid_id)
                    fail("SP-reduction input edge id");
            }
            for (const std::uint32_t endpoint : tree.sp_reduction_input_endpoints)
            {
                if (endpoint >= snapshot_stats.input_nodes)
                {
                    fail("SP-reduction input endpoint");
                }
            }
            for (std::size_t i = 0; i != tree.sp_reduction_core_nodes.size(); ++i)
            {
                const std::uint32_t node = tree.sp_reduction_core_nodes[i];
                if (node >= snapshot_stats.input_nodes)
                    fail("SP-reduction core node");
                if (has_dense_core_node_inv &&
                    tree.sp_reduction_core_node_inv[static_cast<std::size_t>(node)] != i)
                {
                    fail("SP-reduction core-node inverse");
                }
            }
            if (has_dense_core_node_inv)
            {
                for (std::size_t i = 0; i != tree.sp_reduction_core_node_inv.size(); ++i)
                {
                    const std::uint32_t inv = tree.sp_reduction_core_node_inv[i];
                    if (inv == invalid_id)
                        continue;
                    if (inv >= core_nodes || tree.sp_reduction_core_nodes[inv] != i)
                    {
                        fail("SP-reduction core-node inverse");
                    }
                }
            }

            if (core_headers == 0)
            {
                if (snapshot_stats.core_edges_count != 0 && snapshot_stats.fully_sp_reducible == 0)
                {
                    fail("SP-reduction core tree missing");
                }
                return;
            }
            if (core_headers != 1)
                fail("SP-reduction core tree header count");
            const auto &header = tree.sp_reduction_core_tree_header.front();
            const std::uint64_t n = header.node_count;
            if (n == 0)
                fail("SP-reduction core tree empty header");
            if (header.root >= n)
                fail("SP-reduction core tree root");
            if (snapshot_stats.core_nodes == 0)
                fail("SP-reduction core tree without core nodes");
            if (tree.sp_reduction_core_tree_node_types.size() != n ||
                tree.sp_reduction_core_tree_node_parents.size() != n ||
                tree.sp_reduction_core_tree_skeleton_node_counts.size() != n ||
                tree.sp_reduction_core_tree_child_offsets.size() != n + 1u ||
                tree.sp_reduction_core_tree_skeleton_offsets.size() != n + 1u ||
                tree.sp_reduction_core_tree_mapping_offsets.size() != n + 1u)
            {
                fail("SP-reduction core tree column widths");
            }
            const std::uint64_t core_skeleton_edge_count =
                tree.packed_core_spqr_edges_u31
                    ? (tree.packed_core_spqr_edges_u22_26
                           ? tree.packed16_sp_reduction_core_tree_skeleton_edges.size()
                           : tree.packed_sp_reduction_core_tree_skeleton_edges.size())
                    : tree.sp_reduction_core_tree_skeleton_edges.size();
            if (tree.packed_core_spqr_edges_u22_26 && !tree.packed_core_spqr_edges_u31)
            {
                fail("16-byte core edges without packed-u31 flag");
            }
            if ((tree.packed_core_spqr_edges_u31 &&
                 !tree.sp_reduction_core_tree_skeleton_edges.empty()) ||
                (tree.packed_core_spqr_edges_u22_26 &&
                 !tree.packed_sp_reduction_core_tree_skeleton_edges.empty()) ||
                (!tree.packed_core_spqr_edges_u22_26 &&
                 !tree.packed16_sp_reduction_core_tree_skeleton_edges.empty()) ||
                (!tree.packed_core_spqr_edges_u31 &&
                 !tree.packed_sp_reduction_core_tree_skeleton_edges.empty()))
            {
                fail("SP-reduction core tree mixed skeleton-edge representation");
            }
            validate_prefix(tree.sp_reduction_core_tree_child_offsets,
                            tree.sp_reduction_core_tree_children.size(),
                            "SP-reduction core tree child offsets");
            validate_prefix(tree.sp_reduction_core_tree_skeleton_offsets, core_skeleton_edge_count,
                            "SP-reduction core tree skeleton offsets");
            validate_prefix(tree.sp_reduction_core_tree_mapping_offsets,
                            tree.sp_reduction_core_tree_mappings.size(),
                            "SP-reduction core tree mapping offsets");
            if (tree.sp_reduction_core_tree_node_parents[header.root] != invalid_id)
            {
                fail("SP-reduction core tree root parent");
            }
            for (const std::uint32_t parent : tree.sp_reduction_core_tree_node_parents)
            {
                if (parent != invalid_id && parent >= n)
                    fail("SP-reduction core tree parent");
            }
            for (const std::uint32_t child : tree.sp_reduction_core_tree_children)
            {
                if (child >= n)
                    fail("SP-reduction core tree child");
            }
            for (const std::uint32_t mapped : tree.sp_reduction_core_tree_mappings)
            {
                if (mapped >= snapshot_stats.input_nodes)
                {
                    fail("SP-reduction core tree mapping");
                }
            }

            const auto core_edge_at = [&](std::uint64_t edge_index, std::uint32_t owner)
            {
                if (!tree.packed_core_spqr_edges_u31)
                {
                    return tree.sp_reduction_core_tree_skeleton_edges[static_cast<std::size_t>(
                        edge_index)];
                }
                const auto at = static_cast<std::size_t>(edge_index);
                SpqrSkeletonEdgeRecord edge{};
                std::uint32_t payload = 0, virtual_id = invalid_id, aux = invalid_id;
                if (tree.packed_core_spqr_edges_u22_26)
                {
                    const auto &packed = tree.packed16_sp_reduction_core_tree_skeleton_edges[at];
                    if (!packed.reserved_zero())
                        fail("SP-reduction packed16 reserved bits");
                    edge.source = packed.source();
                    edge.target = packed.target();
                    payload = packed.payload();
                    virtual_id = packed.virtual_id();
                    aux = packed.aux();
                }
                else
                {
                    const auto &packed = tree.packed_sp_reduction_core_tree_skeleton_edges[at];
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
                        fail("SP-reduction packed real-edge auxiliary value");
                    }
                    return edge;
                }
                edge.real_edge = invalid_id;
                edge.virtual_id = virtual_id;
                edge.twin_tree_node = payload & 0x7fffffffu;
                edge.twin_edge_index = aux;
                if (edge.virtual_id == invalid_id || edge.twin_tree_node >= n)
                {
                    fail("SP-reduction packed virtual twin node");
                }
                const auto &parents = tree.sp_reduction_core_tree_node_parents;
                if (parents[owner] != edge.twin_tree_node && parents[edge.twin_tree_node] != owner)
                {
                    fail("SP-reduction packed virtual edge is not a tree arc");
                }
                return edge;
            };

            for (std::uint64_t local_node = 0; local_node != n; ++local_node)
            {
                const std::uint64_t skeleton_begin =
                    tree.sp_reduction_core_tree_skeleton_offsets[static_cast<std::size_t>(
                        local_node)];
                const std::uint64_t skeleton_end =
                    tree.sp_reduction_core_tree_skeleton_offsets[static_cast<std::size_t>(
                        local_node + 1u)];
                const std::uint64_t skeleton_node_count =
                    tree.sp_reduction_core_tree_skeleton_node_counts[static_cast<std::size_t>(
                        local_node)];
                if (skeleton_end > core_skeleton_edge_count)
                {
                    fail("SP-reduction core tree skeleton range");
                }
                for (std::uint64_t edge_index = skeleton_begin; edge_index != skeleton_end;
                     ++edge_index)
                {
                    const std::uint64_t local_edge_index = edge_index - skeleton_begin;
                    const SpqrSkeletonEdgeRecord edge =
                        core_edge_at(edge_index, static_cast<std::uint32_t>(local_node));
                    if (edge.source >= skeleton_node_count || edge.target >= skeleton_node_count)
                    {
                        fail("SP-reduction core tree skeleton endpoint");
                    }
                    if (edge.real_edge != invalid_id)
                    {
                        if (edge.real_edge >= snapshot_stats.core_edges_count)
                        {
                            fail("SP-reduction core tree real edge");
                        }
                        if (edge.twin_tree_node != invalid_id || edge.twin_edge_index != invalid_id)
                        {
                            fail("SP-reduction core tree real-edge twin");
                        }
                        continue;
                    }
                    if (edge.twin_tree_node == invalid_id || edge.twin_tree_node >= n ||
                        edge.twin_edge_index == invalid_id)
                    {
                        fail("SP-reduction core tree virtual twin");
                    }
                    const std::uint64_t twin_node = edge.twin_tree_node;
                    const std::uint64_t twin_begin =
                        tree.sp_reduction_core_tree_skeleton_offsets[static_cast<std::size_t>(
                            twin_node)];
                    const std::uint64_t twin_end =
                        tree.sp_reduction_core_tree_skeleton_offsets[static_cast<std::size_t>(
                            twin_node + 1u)];
                    if (edge.twin_edge_index >= twin_end - twin_begin ||
                        local_edge_index >= invalid_id)
                    {
                        fail("SP-reduction core tree virtual twin index");
                    }
                    const SpqrSkeletonEdgeRecord twin = core_edge_at(
                        twin_begin + edge.twin_edge_index, static_cast<std::uint32_t>(twin_node));
                    if (twin.twin_tree_node != static_cast<std::uint32_t>(local_node) ||
                        twin.twin_edge_index != static_cast<std::uint32_t>(local_edge_index))
                    {
                        fail("SP-reduction core tree virtual twin reciprocity");
                    }
                }
            }
        }

        void validate_tree_block_internal(const SpqrTreeBlockData &tree, bool has_previous,
                                          std::uint32_t previous_block)
        {
            if (tree.block == invalid_id)
                fail("tree block id");
            if (has_previous && tree.block <= previous_block)
                fail("block catalogue order");
            if (tree.node_types.empty() &&
                (!tree.microtree_slots.empty() || !tree.microtree_roots.empty() ||
                 !tree.microtree_preorder.empty() || !tree.microtree_postorder.empty()))
                fail("microtree index without static tree");

            if (is_empty_tree(tree))
                return;

            const std::uint64_t tree_nodes = count(tree.node_types.size(), "tree nodes");
            const std::uint64_t child_offsets = count(tree.child_offsets.size(), "child offsets");
            const std::uint64_t children = count(tree.children.size(), "children");
            const std::uint64_t skeleton_offsets =
                count(tree.skeleton_offsets.size(), "skeleton offsets");
            const std::uint64_t skeleton_edges =
                count(tree.skeleton_edges.size(), "skeleton edges");
            const std::uint64_t mapping_offsets =
                count(tree.mapping_offsets.size(), "mapping offsets");
            const std::uint64_t mappings = count(tree.mappings.size(), "mappings");
            const std::uint64_t skeleton_node_counts =
                count(tree.skeleton_node_counts.size(), "skeleton node counts");
            const std::uint64_t edge_owners = count(tree.edge_to_tree_node.size(), "edge owners");

            if (tree_nodes == 0)
            {
                if (!tree.node_parents.empty() || !tree.skeleton_node_counts.empty() ||
                    !tree.child_offsets.empty() || !tree.children.empty() ||
                    !tree.skeleton_offsets.empty() || !tree.skeleton_edges.empty() ||
                    !tree.mapping_offsets.empty() || !tree.mappings.empty() ||
                    !tree.skeleton_csr_ranges.empty() || !tree.skeleton_csr_offsets.empty() ||
                    !tree.skeleton_csr_incidences.empty() || !tree.edge_to_tree_node.empty())
                {
                    fail("snapshot-only tree static columns");
                }
                if (tree.root != invalid_id)
                    fail("snapshot-only tree root");
                validate_sp_reduction_snapshot(tree);
                if (has_sp_reduction_snapshot(tree))
                    return;
                fail("empty tree columns");
            }
            if (tree.node_parents.size() != tree.node_types.size() ||
                tree.skeleton_node_counts.size() != tree.node_types.size())
            {
                fail("tree node columns");
            }
            if (!tree.traversal_preorder.empty() &&
                (tree.traversal_preorder.size() != tree_nodes ||
                 tree.traversal_postorder.size() != tree_nodes ||
                 tree.transient_parent_edge.size() != tree_nodes ||
                 tree.transient_parent_twin_edge.size() != tree_nodes))
                fail("generic navigation widths");
            if (tree_nodes > std::numeric_limits<std::uint32_t>::max())
            {
                fail("tree too large for u32 local references");
            }
            if (tree.root >= tree_nodes)
                fail("tree root");
            if (edge_owners != tree.input_edge_count)
                fail("edge owner width");
            for (const std::uint32_t owner : tree.edge_to_tree_node)
            {
                if (owner != invalid_id && owner >= tree_nodes)
                    fail("edge owner");
            }

            const std::uint64_t prefix_count = add(tree_nodes, 1, "tree prefix count");
            if (child_offsets != prefix_count || skeleton_offsets != prefix_count ||
                mapping_offsets != prefix_count || skeleton_node_counts != tree_nodes)
            {
                fail("tree range widths");
            }

            validate_prefix(tree.child_offsets, children, "child offset prefix");
            validate_prefix(tree.skeleton_offsets, skeleton_edges, "skeleton offset prefix");
            validate_prefix(tree.mapping_offsets, mappings, "mapping offset prefix");
            validate_csr(tree, tree_nodes, skeleton_edges);
            validate_spqr_microtrees(
                tree.root, {tree.node_types.data(), tree.node_types.size()},
                {tree.node_parents.data(), tree.node_parents.size()},
                {tree.child_offsets.data(), tree.child_offsets.size()},
                {tree.children.data(), tree.children.size()},
                {tree.skeleton_node_counts.data(), tree.skeleton_node_counts.size()},
                {tree.skeleton_offsets.data(), tree.skeleton_offsets.size()},
                {tree.traversal_preorder.data(), tree.traversal_preorder.size()},
                {tree.traversal_postorder.data(), tree.traversal_postorder.size()},
                {tree.microtree_slots.data(), tree.microtree_slots.size()},
                {tree.microtree_roots.data(), tree.microtree_roots.size()},
                {tree.microtree_preorder.data(), tree.microtree_preorder.size()},
                {tree.microtree_postorder.data(), tree.microtree_postorder.size()});
            if (!tree.s_membership_offsets.empty())
            {
                validate_prefix(tree.s_membership_offsets, tree.s_membership_nodes.size(),
                                "S membership offsets");
                for (std::size_t v = 0u; v + 1u < tree.s_membership_offsets.size(); ++v)
                {
                    const auto begin = tree.s_membership_offsets[v];
                    const auto end = tree.s_membership_offsets[v + 1u];
                    for (auto i = begin; i < end; ++i)
                    {
                        const auto owner = tree.s_membership_nodes[i];
                        if (owner >= tree_nodes || tree.node_types[owner] != 0u ||
                            (i != begin && tree.s_membership_nodes[i - 1u] >= owner))
                            fail("S membership owner/order");
                    }
                }
            }
            else if (!tree.s_membership_nodes.empty())
            {
                fail("S memberships without offsets");
            }
            validate_sp_reduction_snapshot(tree);

            if (tree.node_parents[static_cast<std::size_t>(tree.root)] != invalid_id)
            {
                fail("tree root parent");
            }
            for (const std::uint32_t parent : tree.node_parents)
            {
                if (parent != invalid_id && parent >= tree_nodes)
                    fail("tree parent");
            }
            for (const std::uint32_t child : tree.children)
            {
                if (child >= tree_nodes)
                    fail("tree child");
            }

            const auto skeleton_offset_at = [&](std::uint64_t local_node) -> std::uint64_t
            { return tree.skeleton_offsets[static_cast<std::size_t>(local_node)]; };

            for (std::uint64_t local_node = 0; local_node != tree_nodes; ++local_node)
            {
                const std::uint64_t node_skeleton_begin = skeleton_offset_at(local_node);
                const std::uint64_t node_skeleton_end = skeleton_offset_at(local_node + 1u);
                const std::uint64_t skeleton_node_count =
                    tree.skeleton_node_counts[static_cast<std::size_t>(local_node)];

                for (std::uint64_t edge_index = node_skeleton_begin;
                     edge_index != node_skeleton_end; ++edge_index)
                {
                    const std::uint64_t local_edge_index = edge_index - node_skeleton_begin;
                    const SpqrSkeletonEdgeRecord &edge =
                        tree.skeleton_edges[static_cast<std::size_t>(edge_index)];
                    if (edge.source >= skeleton_node_count || edge.target >= skeleton_node_count)
                    {
                        fail("skeleton edge endpoint");
                    }

                    if (edge.real_edge != invalid_id)
                    {
                        if (edge.real_edge >= tree.input_edge_count)
                            fail("skeleton real edge");
                        const std::uint32_t owner =
                            tree.edge_to_tree_node[static_cast<std::size_t>(edge.real_edge)];
                        if (owner != static_cast<std::uint32_t>(local_node))
                        {
                            fail("real edge owner");
                        }
                        if (edge.twin_tree_node != invalid_id || edge.twin_edge_index != invalid_id)
                        {
                            fail("real edge twin");
                        }
                        continue;
                    }

                    if (edge.twin_tree_node == invalid_id)
                    {
                        fail("skeleton virtual twin");
                    }
                    if (edge.twin_tree_node >= tree_nodes)
                        fail("skeleton twin tree node");
                    if (edge.twin_edge_index == invalid_id)
                        fail("skeleton twin edge index");

                    const std::uint64_t twin_node = edge.twin_tree_node;
                    const std::uint64_t twin_skeleton_begin = skeleton_offset_at(twin_node);
                    const std::uint64_t twin_skeleton_end = skeleton_offset_at(twin_node + 1u);
                    const std::uint64_t twin_skeleton_length =
                        twin_skeleton_end - twin_skeleton_begin;
                    if (edge.twin_edge_index >= twin_skeleton_length)
                    {
                        fail("skeleton twin edge index");
                    }
                    if (local_edge_index >= invalid_id)
                        fail("skeleton twin reciprocity");

                    const std::uint64_t twin_edge_index =
                        add(twin_skeleton_begin, edge.twin_edge_index, "twin skeleton edge index");
                    const SpqrSkeletonEdgeRecord &twin =
                        tree.skeleton_edges[static_cast<std::size_t>(twin_edge_index)];
                    if (twin.twin_tree_node != static_cast<std::uint32_t>(local_node) ||
                        twin.twin_edge_index != static_cast<std::uint32_t>(local_edge_index))
                    {
                        fail("skeleton twin reciprocity");
                    }
                }
            }
        }

        struct LayoutBlock
        {
            SpqrTreeBlockRecord record{};
            SpqrTreeBlockBlobHeaderV8Disk blob{};
            BlockColumns columns{};
            bool empty = true;
        };

        std::uint64_t layout_block(LayoutBlock &block, std::uint64_t cursor)
        {
            if (block.empty)
                return cursor;
            cursor = align(cursor, "block blob alignment");
            block.record.blob_offset = cursor;

            std::uint64_t blob_cursor =
                align(sizeof(SpqrTreeBlockBlobHeaderV8Disk), "block header size");
            for (const Column &column : block.columns)
            {
                blob_cursor = align(blob_cursor, "block column alignment");
                block.blob.arrays[array_index(column.array)] = {blob_cursor, column.values};
                blob_cursor =
                    add(blob_cursor, multiply(column.values, column.stride, "block column bytes"),
                        "block column end");
            }
            block.record.blob_size = align(blob_cursor, "block blob size");
            return add(cursor, block.record.blob_size, "block blob end");
        }

        // for each vertex, the S nodes that hold it (inverse of the mapping)
        void prepare_s_memberships(SpqrTreeBlockData &data)
        {
            std::size_t offset_count = 1u;
            data.s_membership_nodes.clear();
            const auto n = data.node_types.size();
            for (std::uint32_t node = 0u; node < n; ++node)
            {
                if (data.node_types[node] != 0u)
                    continue;
                const auto begin = data.mapping_offsets.at(node);
                const auto end = data.mapping_offsets.at(static_cast<std::size_t>(node) + 1u);
                if (begin > end || end > data.mappings.size())
                    fail("S mapping range");
                for (auto i = begin; i < end; ++i)
                {
                    const auto v = data.mappings[i];
                    if (v == invalid_id)
                        fail("S mapping invalid vertex");
                    offset_count = std::max(offset_count, static_cast<std::size_t>(v) + 2u);
                }
            }
            std::vector<std::uint32_t>(offset_count, 0u).swap(data.s_membership_offsets);
            const auto vertices = data.s_membership_offsets.size() - 1u;
            std::vector<std::uint32_t> seen(vertices, invalid_id);
            const auto visit = [&](auto &&emit)
            {
                for (std::uint32_t node = 0u; node < n; ++node)
                {
                    if (data.node_types[node] != 0u)
                        continue;
                    const auto begin = data.mapping_offsets.at(node);
                    const auto end = data.mapping_offsets.at(static_cast<std::size_t>(node) + 1u);
                    for (auto i = begin; i < end; ++i)
                    {
                        const auto v = data.mappings.at(i);
                        if (seen.at(v) == node)
                            continue;
                        seen[v] = node;
                        emit(v, node);
                    }
                }
            };
            visit(
                [&](std::uint32_t v, std::uint32_t)
                {
                    auto &count = data.s_membership_offsets[static_cast<std::size_t>(v) + 1u];
                    if (count == invalid_id)
                        fail("S membership degree overflow");
                    ++count;
                });
            std::uint64_t total = 0u;
            for (std::size_t v = 1u; v < data.s_membership_offsets.size(); ++v)
            {
                total += data.s_membership_offsets[v];
                if (total > invalid_id)
                    fail("S membership offset overflow");
                data.s_membership_offsets[v] = static_cast<std::uint32_t>(total);
            }
            data.s_membership_nodes.resize(static_cast<std::size_t>(total));
            std::fill(seen.begin(), seen.end(), invalid_id);
            visit([&](std::uint32_t v, std::uint32_t node)
                  { data.s_membership_nodes.at(data.s_membership_offsets[v]++) = node; });
            // reuse the prefix sums as write cursors, then shift them back
            for (std::size_t v = data.s_membership_offsets.size() - 1u; v != 0u; --v)
                data.s_membership_offsets[v] = data.s_membership_offsets[v - 1u];
            data.s_membership_offsets[0] = 0u;
        }

    }

    void canonicalize_spqr_s_cycles(SpqrTreeBlockData &d)
    {
        if (d.node_types.empty() || d.implicit_sp_csr)
            return;
        std::vector<std::uint32_t> edge_permutation(d.skeleton_edges.size());
        for (std::uint32_t n = 0; n < d.node_types.size(); ++n)
            for (auto e = d.skeleton_offsets.at(n); e < d.skeleton_offsets.at(n + 1u); ++e)
                edge_permutation[e] = e - d.skeleton_offsets[n];
        std::vector<std::uint32_t> inverse, order, mapping;
        std::vector<std::array<std::uint32_t, 2>> incidence;
        std::vector<SpqrSkeletonEdgeRecord> edges;
        for (std::uint32_t n = 0; n < d.node_types.size(); ++n)
        {
            if (d.node_types[n] != 0u)
                continue;
            const auto count = d.skeleton_node_counts.at(n), begin = d.skeleton_offsets.at(n);
            if (count < 2u || d.skeleton_offsets.at(n + 1u) - begin != count)
                fail("canonical S is not a cycle");
            inverse.assign(count, invalid_id);
            order.clear();
            edges.clear();
            mapping.clear();
            // small scratch for this one cycle, not a full tree CSR thrown away later
            incidence.assign(count, {invalid_id, invalid_id});
            for (std::uint32_t e = 0; e < count; ++e)
            {
                const auto &value = d.skeleton_edges.at(begin + e);
                const auto add_incidence = [&](std::uint32_t vertex)
                {
                    auto &pair = incidence.at(vertex);
                    if (pair[0] == invalid_id)
                        pair[0] = e;
                    else if (pair[1] == invalid_id)
                        pair[1] = e;
                    else
                        fail("canonical S degree");
                };
                add_incidence(value.source);
                add_incidence(value.target);
            }
            std::uint32_t current = 0u, previous = invalid_id;
            for (std::uint32_t step = 0; step < count; ++step)
            {
                if (current >= count || inverse[current] != invalid_id)
                    fail("canonical S repeats vertex");
                inverse[current] = step;
                order.push_back(current);
                const auto &pair = incidence.at(current);
                if (pair[1] == invalid_id)
                    fail("canonical S degree");
                auto e = pair[0];
                if (e == previous)
                    e = pair[1];
                if (e == previous || e >= count)
                    fail("canonical S edge");
                const auto value = d.skeleton_edges.at(begin + e);
                if (value.source != current && value.target != current)
                    fail("canonical S incidence");
                edge_permutation[begin + e] = step;
                edges.push_back(value);
                previous = e;
                current = value.source == current ? value.target : value.source;
            }
            if (current != 0u)
                fail("canonical S is not closed");
            const auto map_begin = d.mapping_offsets.at(n);
            if (d.mapping_offsets.at(n + 1u) - map_begin != count)
                fail("canonical S mapping");
            for (const auto old : order)
                mapping.push_back(d.mappings.at(map_begin + old));
            for (auto &e : edges)
            {
                e.source = inverse.at(e.source);
                e.target = inverse.at(e.target);
            }
            std::copy(mapping.begin(), mapping.end(), d.mappings.begin() + map_begin);
            std::copy(edges.begin(), edges.end(), d.skeleton_edges.begin() + begin);
        }
        for (auto &e : d.skeleton_edges)
            if (e.real_edge == invalid_id)
            {
                const auto begin = d.skeleton_offsets.at(e.twin_tree_node);
                const auto end =
                    d.skeleton_offsets.at(static_cast<std::size_t>(e.twin_tree_node) + 1u);
                if (e.twin_edge_index >= end - begin)
                    fail("canonical S twin");
                e.twin_edge_index = edge_permutation.at(begin + e.twin_edge_index);
            }
        d.transient_parent_edge.clear();
        d.transient_parent_twin_edge.clear();
    }

    void compact_spqr_sp_csr(SpqrTreeBlockData &d)
    {
        if (d.node_types.empty() || d.implicit_sp_csr)
            return;
        std::vector<std::uint32_t> ranges, offsets, incidences;
        ranges.reserve(d.node_types.size() + 1u);
        ranges.push_back(0u);
        for (std::uint32_t n = 0; n < d.node_types.size(); ++n)
        {
            if (d.node_types[n] > 1u)
            {
                const auto b = d.skeleton_csr_ranges.at(n), e = d.skeleton_csr_ranges.at(n + 1u);
                if (e - b != static_cast<std::uint64_t>(d.skeleton_node_counts.at(n)) + 1u)
                    fail("compact R CSR shape");
                const auto ib = d.skeleton_csr_offsets.at(b),
                           ie = d.skeleton_csr_offsets.at(e - 1u);
                const auto new_begin = incidences.size();
                if (ie < ib || ie > d.skeleton_csr_incidences.size() ||
                    new_begin + ie - ib > invalid_id || offsets.size() + e - b > invalid_id)
                    fail("compact R CSR bounds");
                for (auto i = b; i < e; ++i)
                    offsets.push_back(
                        static_cast<std::uint32_t>(new_begin + d.skeleton_csr_offsets.at(i) - ib));
                incidences.insert(incidences.end(), d.skeleton_csr_incidences.begin() + ib,
                                  d.skeleton_csr_incidences.begin() + ie);
            }
            ranges.push_back(static_cast<std::uint32_t>(offsets.size()));
        }
        d.skeleton_csr_ranges.swap(ranges);
        d.skeleton_csr_offsets.swap(offsets);
        d.skeleton_csr_incidences.swap(incidences);
        d.implicit_sp_csr = true;
        validate_csr(d, d.node_types.size(), d.skeleton_edges.size());
    }

    void reorder_spqr_dfs_layout(SpqrTreeBlockData &d)
    {
        if (d.node_types.empty())
            return;
        const auto n = d.node_types.size();
        std::vector<std::uint32_t> order, stack{d.root}, inverse(n, invalid_id);
        order.reserve(n);
        while (!stack.empty())
        {
            const auto v = stack.back();
            stack.pop_back();
            if (v >= n || inverse[v] != invalid_id)
                fail("DFS layout tree");
            inverse[v] = static_cast<std::uint32_t>(order.size());
            order.push_back(v);
            for (auto i = d.child_offsets.at(v + 1u); i > d.child_offsets.at(v);)
                stack.push_back(d.children.at(--i));
        }
        if (order.size() != n)
            fail("DFS layout disconnected");
        bool identity = true;
        for (std::uint32_t i = 0; i < n; ++i)
            identity &= order[i] == i;
        if (identity)
            return;
        const auto fixed = [&](auto &values)
        {
            using Vector = std::decay_t<decltype(values)>;
            if (values.empty())
                return;
            if (values.size() != n)
                fail("DFS layout node column");
            Vector next;
            next.reserve(n);
            for (auto old : order)
                next.push_back(values[old]);
            values.swap(next);
        };
        const auto variable = [&](auto &prefix, auto &values)
        {
            using Vector = std::decay_t<decltype(values)>;
            std::vector<std::uint32_t> next_prefix;
            next_prefix.reserve(n + 1u);
            Vector next;
            next.reserve(values.size());
            next_prefix.push_back(0u);
            for (auto old : order)
            {
                const auto b = prefix.at(old), e = prefix.at(old + 1u);
                if (b > e || e > values.size())
                    fail("DFS layout prefix");
                next.insert(next.end(), values.begin() + b, values.begin() + e);
                if (next.size() > invalid_id)
                    fail("DFS layout offset overflow");
                next_prefix.push_back(static_cast<std::uint32_t>(next.size()));
            }
            prefix.swap(next_prefix);
            values.swap(next);
        };
        // replace one column at a time instead of copying the whole tree
        fixed(d.node_types);
        fixed(d.node_parents);
        fixed(d.skeleton_node_counts);
        variable(d.child_offsets, d.children);
        variable(d.skeleton_offsets, d.skeleton_edges);
        variable(d.mapping_offsets, d.mappings);
        // Two level CSR. Remap the lower level first, then the ranges
        std::vector<std::uint32_t> ranges{0u}, offsets, incidences;
        ranges.reserve(n + 1u);
        offsets.reserve(d.skeleton_csr_offsets.size());
        incidences.reserve(d.skeleton_csr_incidences.size());
        for (auto old : order)
        {
            const auto b = d.skeleton_csr_ranges.at(old), e = d.skeleton_csr_ranges.at(old + 1u);
            if (b != e)
            {
                const auto ib = d.skeleton_csr_offsets.at(b),
                           ie = d.skeleton_csr_offsets.at(e - 1u);
                if (ie < ib || ie > d.skeleton_csr_incidences.size())
                    fail("DFS CSR bounds");
                const auto start = incidences.size();
                for (auto i = b; i < e; ++i)
                    offsets.push_back(
                        static_cast<std::uint32_t>(start + d.skeleton_csr_offsets.at(i) - ib));
                incidences.insert(incidences.end(), d.skeleton_csr_incidences.begin() + ib,
                                  d.skeleton_csr_incidences.begin() + ie);
            }
            ranges.push_back(static_cast<std::uint32_t>(offsets.size()));
        }
        d.skeleton_csr_ranges.swap(ranges);
        d.skeleton_csr_offsets.swap(offsets);
        d.skeleton_csr_incidences.swap(incidences);
        for (auto &p : d.node_parents)
            if (p != invalid_id)
                p = inverse.at(p);
        for (auto &c : d.children)
            c = inverse.at(c);
        for (auto &e : d.skeleton_edges)
            if (e.real_edge == invalid_id)
                e.twin_tree_node = inverse.at(e.twin_tree_node);
        for (auto &o : d.edge_to_tree_node)
            if (o != invalid_id)
                o = inverse.at(o);
        d.root = inverse.at(d.root);
        d.traversal_preorder.clear();
        d.traversal_postorder.clear();
        d.transient_parent_edge.clear();
        d.transient_parent_twin_edge.clear();
        d.s_membership_offsets.clear();
        d.s_membership_nodes.clear();
        d.microtree_slots.clear();
        d.microtree_roots.clear();
        d.microtree_preorder.clear();
        d.microtree_postorder.clear();
    }

    void prepare_spqr_navigation(SpqrTreeBlockData &data, bool index_s_memberships,
                                 bool index_microtrees)
    {
        const auto n = data.node_types.size();
        if (n == 0u)
            return;
        if (data.root >= n || data.node_parents.size() != n ||
            data.child_offsets.size() != n + 1u || data.children.size() + 1u != n)
            fail("navigation tree shape");
        data.traversal_preorder.clear();
        data.traversal_postorder.clear();
        data.traversal_preorder.reserve(n);
        data.traversal_postorder.reserve(n);
        struct Frame
        {
            std::uint32_t node, next;
        };
        std::vector<Frame> stack;
        std::vector<std::uint8_t> seen(n, 0u);
        seen[data.root] = 1u;
        data.traversal_preorder.push_back(data.root);
        stack.push_back({data.root, data.child_offsets[data.root]});
        while (!stack.empty())
        {
            auto &f = stack.back();
            const auto end = data.child_offsets[static_cast<std::size_t>(f.node) + 1u];
            if (f.next > end || end > data.children.size())
                fail("navigation child range");
            if (f.next != end)
            {
                const auto child = data.children[f.next++];
                if (child >= n || seen[child] || data.node_parents[child] != f.node)
                    fail("navigation cycle/parent");
                seen[child] = 1u;
                data.traversal_preorder.push_back(child);
                stack.push_back({child, data.child_offsets[child]});
            }
            else
            {
                data.traversal_postorder.push_back(f.node);
                stack.pop_back();
            }
        }
        if (data.traversal_preorder.size() != n)
            fail("navigation disconnected tree");
        if (data.transient_parent_edge.size() != n || data.transient_parent_twin_edge.size() != n)
        {
            data.transient_parent_edge.assign(n, invalid_id);
            data.transient_parent_twin_edge.assign(n, invalid_id);
            for (std::uint32_t node = 0u; node != n; ++node)
            {
                const auto begin = data.skeleton_offsets.at(node);
                const auto end = data.skeleton_offsets.at(static_cast<std::size_t>(node) + 1u);
                for (auto i = begin; i != end; ++i)
                {
                    const auto &edge = data.skeleton_edges.at(i);
                    if (edge.real_edge == invalid_id && node != data.root &&
                        edge.twin_tree_node == data.node_parents[node])
                    {
                        if (data.transient_parent_edge[node] != invalid_id)
                            fail("navigation duplicate parent edge");
                        data.transient_parent_edge[node] = i - begin;
                        data.transient_parent_twin_edge[node] = edge.twin_edge_index;
                    }
                }
            }
        }
        for (std::uint32_t node = 0u; node != n; ++node)
        {
            if (node == data.root)
            {
                if (data.node_parents[node] != invalid_id ||
                    data.transient_parent_edge[node] != invalid_id ||
                    data.transient_parent_twin_edge[node] != invalid_id)
                    fail("navigation root");
                continue;
            }
            const auto local = data.transient_parent_edge[node];
            const auto parent = data.node_parents[node];
            if (local >= data.skeleton_offsets.at(node + 1u) - data.skeleton_offsets.at(node))
                fail("navigation missing parent edge");
            const auto &edge = data.skeleton_edges.at(data.skeleton_offsets[node] + local);
            if (edge.real_edge != invalid_id || edge.twin_tree_node != parent ||
                edge.twin_edge_index != data.transient_parent_twin_edge[node])
                fail("navigation parent twin");
        }
        if (index_s_memberships)
            prepare_s_memberships(data);
        else
        {
            data.s_membership_offsets.clear();
            data.s_membership_nodes.clear();
        }
        data.microtree_slots.clear();
        data.microtree_roots.clear();
        data.microtree_preorder.clear();
        data.microtree_postorder.clear();
        if (!index_microtrees || std::getenv("BF_DISABLE_SPQR_MICROTREE_INDEX"))
            return;
        const bool force_microtrees = std::getenv("BF_SPQR_MICROTREE_INDEX") != nullptr;
        if (!force_microtrees && n < 100000u)
            return;
        data.microtree_slots.assign(n, 0u);
        data.microtree_roots.assign(n, 0u);
        std::uint64_t leaves = 0u;
        for (std::uint32_t node = 0u; node < n; ++node)
        {
            if (data.node_types[node] != 1u)
                continue;
            const auto first = data.child_offsets[node], last = data.child_offsets[node + 1u];
            if (last == first || last - first > 4u)
                continue;
            bool eligible = true;
            for (auto i = first; i < last; ++i)
            {
                const auto child = data.children[i];
                if (data.node_types[child] != 0u ||
                    data.child_offsets[child] != data.child_offsets[child + 1u] ||
                    data.skeleton_node_counts[child] != 3u ||
                    data.skeleton_offsets[child + 1u] - data.skeleton_offsets[child] != 3u)
                {
                    eligible = false;
                    break;
                }
            }
            if (!eligible)
                continue;
            data.microtree_roots[node] = 1u;
            for (auto i = first; i < last; ++i)
                data.microtree_slots[data.children[i]] = invalid_id;
            leaves += last - first;
        }
        if (leaves == 0u || (!force_microtrees && leaves * 4u < n))
        {
            std::vector<std::uint32_t>().swap(data.microtree_slots);
            std::vector<std::uint8_t>().swap(data.microtree_roots);
            return;
        }
        std::uint32_t next_slot = 0u;
        for (auto &slot : data.microtree_slots)
            if (slot != invalid_id)
                slot = next_slot++;
        data.microtree_preorder.reserve(next_slot);
        data.microtree_postorder.reserve(next_slot);
        for (auto node : data.traversal_preorder)
            if (data.microtree_slots[node] != invalid_id)
                data.microtree_preorder.push_back(node);
        for (auto node : data.traversal_postorder)
            if (data.microtree_slots[node] != invalid_id)
                data.microtree_postorder.push_back(node);
    }

    void validate_spqr_tree_block(const SpqrTreeBlockData &tree, bool has_previous,
                                  std::uint32_t previous_block)
    {
        validate_tree_block_internal(tree, has_previous, previous_block);
    }

    void validate_spqr_tree_blocks(std::uint64_t shard_index,
                                   const std::vector<SpqrTreeBlockData> &tree_blocks)
    {
        if (!is_little_endian())
        {
            throw std::runtime_error("SPQRVIEW requires a little-endian host");
        }
        if (shard_index == std::numeric_limits<std::uint64_t>::max())
        {
            fail("missing shard binding");
        }
        count(tree_blocks.size(), "tree block count");
        bool has_previous = false;
        std::uint32_t previous_block = 0;
        for (const SpqrTreeBlockData &tree : tree_blocks)
        {
            validate_spqr_tree_block(tree, has_previous, previous_block);
            previous_block = tree.block;
            has_previous = true;
        }
    }

    void validate_spqr_view_data(const SpqrViewData &data)
    {
        validate_spqr_tree_blocks(data.shard_index, data.tree_blocks);
    }

    SpqrViewStreamWriter::SpqrViewStreamWriter(std::ostream &out, std::uint64_t shard_index,
                                               std::uint64_t shard_offset, std::uint64_t shard_size,
                                               std::uint64_t expected_tree_blocks)
        : out_(&out), expected_tree_blocks_(expected_tree_blocks)
    {
        if (!is_little_endian())
        {
            throw std::runtime_error("SPQRVIEW requires a little-endian host");
        }
        if (shard_index == std::numeric_limits<std::uint64_t>::max())
        {
            fail("missing shard binding");
        }

        const std::uint64_t section_begin = output_offset(out);
        header_file_offset_ =
            align(add(section_begin, sizeof(SpqrViewPreambleDisk), "stream header begin"),
                  "stream header alignment");
        const std::uint64_t header_offset = header_file_offset_ - section_begin;
        if (header_offset > std::numeric_limits<std::uint32_t>::max())
        {
            fail("stream header offset");
        }

        SpqrViewPreambleDisk preamble{};
        preamble.magic = magic;
        preamble.version = current_format_version;
        preamble.header_offset = static_cast<std::uint32_t>(header_offset);

        header_.magic = magic;
        header_.version = current_format_version;
        header_.header_bytes = sizeof(SpqrViewHeaderDisk);
        header_.shard_index = shard_index;
        header_.shard_offset = shard_offset;
        header_.shard_size = shard_size;
        header_.tree_block_count = expected_tree_blocks_;
        header_.flags = has_static_tree_flag;
        cursor_ = align(sizeof(SpqrViewHeaderDisk), "stream header size");
        header_.block_catalog = {cursor_, expected_tree_blocks_};
        cursor_ = add(cursor_,
                      multiply(expected_tree_blocks_, sizeof(SpqrTreeBlockRecord),
                               "stream block catalog bytes"),
                      "stream block catalog end");
        pending_catalogue_.reserve(static_cast<std::size_t>(
            std::min<std::uint64_t>(expected_tree_blocks_, kCatalogueBatchRecords)));

        write_bytes(out, &preamble, sizeof(preamble));
        write_zeroes(out, header_offset - sizeof(preamble));
        write_bytes(out, &header_, sizeof(header_));
        const std::uint64_t header_written = sizeof(SpqrViewHeaderDisk);
        if (header_.block_catalog.offset < header_written)
            fail("stream block catalog order");
        write_zeroes(out, cursor_ - header_written);
    }

    void SpqrViewStreamWriter::append(const SpqrTreeBlockData &tree)
    {
        if (finished_)
            fail("append after stream finish");
        if (appended_tree_blocks_ >= expected_tree_blocks_)
            fail("too many stream blocks");
        validate_spqr_tree_block(tree, has_previous_block_, previous_block_);
        append_impl(tree);
    }

    void SpqrViewStreamWriter::append_validated(const SpqrTreeBlockData &tree)
    {
        if (finished_)
            fail("append after stream finish");
        if (appended_tree_blocks_ >= expected_tree_blocks_)
            fail("too many stream blocks");
        append_impl(tree);
    }

    void SpqrViewStreamWriter::append_impl(const SpqrTreeBlockData &tree)
    {

        LayoutBlock block{};
        block.record.block = tree.block;
        block.empty = is_empty_tree(tree);
        if (!block.empty)
        {
            block.blob.root = tree.root;
            block.blob.reserved =
                (tree.implicit_sp_csr ? implicit_sp_csr_flag : 0u) |
                (pack_static_edges(tree) ? packed_static_edges_u31_flag : 0u) |
                (tree.external_input_endpoints ? external_input_endpoints_flag : 0u) |
                (tree.external_input_edge_ids ? external_input_edge_ids_flag : 0u) |
                (tree.packed_sp_reduction_u31 ? packed_sp_reduction_u31_flag : 0u) |
                (tree.packed_core_spqr_edges_u31 ? packed_core_spqr_edges_u31_flag : 0u) |
                (tree.packed_sp_reduction_node_kind_bit ? packed_sp_reduction_node_kind_bit_flag
                                                        : 0u) |
                (tree.packed_core_spqr_edges_u22_26 ? packed_core_spqr_edges_u22_26_flag : 0u);
            block.blob.tree_node_count = count(tree.node_types.size(), "tree nodes");
            block.blob.input_edge_count = tree.input_edge_count;
            block.columns = columns(tree);
        }

        const std::uint64_t before = cursor_;
        cursor_ = layout_block(block, cursor_);
        if (!block.empty)
        {
            if (block.record.blob_offset < before)
                fail("stream block blob order");
            write_zeroes(*out_, block.record.blob_offset - before);
            write_bytes(*out_, &block.blob, sizeof(block.blob));
            std::uint64_t blob_written = sizeof(block.blob);
            for (const Column &column : block.columns)
            {
                const SpqrViewArrayRefDisk &ref = block.blob.arrays[array_index(column.array)];
                if (ref.offset < blob_written)
                    fail("stream block column order");
                write_zeroes(*out_, ref.offset - blob_written);
                const std::uint64_t column_bytes =
                    multiply(column.values, column.stride, "stream block column write size");
                if (column.values != 0)
                    write_column(*out_, column);
                blob_written = add(ref.offset, column_bytes, "stream block column write end");
            }
            if (block.record.blob_size < blob_written)
                fail("stream block blob size");
            write_zeroes(*out_, block.record.blob_size - blob_written);
        }

        pending_catalogue_.push_back(block.record);
        previous_block_ = tree.block;
        has_previous_block_ = true;
        ++appended_tree_blocks_;
        if (pending_catalogue_.size() == kCatalogueBatchRecords)
            flush_catalogue();
    }

    void SpqrViewStreamWriter::flush_catalogue()
    {
        if (pending_catalogue_.empty())
            return;
        const std::uint64_t pending_count =
            count(pending_catalogue_.size(), "stream pending catalog count");
        if (pending_count > appended_tree_blocks_)
            fail("stream pending catalog range");
        const std::uint64_t record_offset =
            add(header_.block_catalog.offset,
                multiply(appended_tree_blocks_ - pending_count, sizeof(SpqrTreeBlockRecord),
                         "stream block record offset"),
                "stream block record end");
        const std::uint64_t end_offset = add(header_file_offset_, cursor_, "stream end offset");
        seek_output(*out_,
                    add(header_file_offset_, record_offset, "stream record absolute offset"));
        write_bytes(
            *out_, pending_catalogue_.data(),
            multiply(pending_count, sizeof(SpqrTreeBlockRecord), "stream pending catalog bytes"));
        seek_output(*out_, end_offset);
        pending_catalogue_.clear();
    }

    void SpqrViewStreamWriter::finish()
    {
        if (finished_)
            fail("stream already finished");
        if (appended_tree_blocks_ != expected_tree_blocks_)
            fail("stream block count");
        flush_catalogue();
        header_.total_bytes = cursor_;
        const std::uint64_t end_offset = add(header_file_offset_, cursor_, "stream finish offset");
        seek_output(*out_, header_file_offset_);
        write_bytes(*out_, &header_, sizeof(header_));
        seek_output(*out_, end_offset);
        finished_ = true;
    }

    SpqrViewHeaderDisk SpqrViewStreamWriter::bound_header(std::uint64_t shard_offset,
                                                          std::uint64_t shard_size) const
    {
        if (!finished_)
            fail("bind unfinished stream");
        SpqrViewHeaderDisk bound = header_;
        bound.shard_offset = shard_offset;
        bound.shard_size = shard_size;
        return bound;
    }

    void write_spqr_view(std::ostream &out, const SpqrViewData &data)
    {
        // plain ostreams can't seek. Only the partition Writer may patch its file in place
        validate_spqr_view_data(data);
        const std::uint64_t section_begin = output_offset(out);
        const std::uint64_t header_begin = align(
            add(section_begin, sizeof(SpqrViewPreambleDisk), "header begin"), "header alignment");
        const std::uint64_t header_offset = header_begin - section_begin;
        if (header_offset > std::numeric_limits<std::uint32_t>::max())
            fail("header offset");

        SpqrViewPreambleDisk preamble{};
        preamble.magic = magic;
        preamble.version = current_format_version;
        preamble.header_offset = static_cast<std::uint32_t>(header_offset);

        SpqrViewHeaderDisk header{};
        header.magic = magic;
        header.version = current_format_version;
        header.header_bytes = sizeof(SpqrViewHeaderDisk);
        header.shard_index = data.shard_index;
        header.shard_offset = data.shard_offset;
        header.shard_size = data.shard_size;
        header.tree_block_count = count(data.tree_blocks.size(), "tree block count");
        header.flags = has_static_tree_flag;

        std::vector<LayoutBlock> blocks;
        blocks.reserve(data.tree_blocks.size());
        for (const SpqrTreeBlockData &tree : data.tree_blocks)
        {
            LayoutBlock block{};
            block.record.block = tree.block;
            block.empty = is_empty_tree(tree);
            if (!block.empty)
            {
                block.blob.root = tree.root;
                block.blob.reserved =
                    (tree.implicit_sp_csr ? implicit_sp_csr_flag : 0u) |
                    (pack_static_edges(tree) ? packed_static_edges_u31_flag : 0u) |
                    (tree.external_input_endpoints ? external_input_endpoints_flag : 0u) |
                    (tree.external_input_edge_ids ? external_input_edge_ids_flag : 0u) |
                    (tree.packed_sp_reduction_u31 ? packed_sp_reduction_u31_flag : 0u) |
                    (tree.packed_core_spqr_edges_u31 ? packed_core_spqr_edges_u31_flag : 0u) |
                    (tree.packed_sp_reduction_node_kind_bit ? packed_sp_reduction_node_kind_bit_flag
                                                            : 0u) |
                    (tree.packed_core_spqr_edges_u22_26 ? packed_core_spqr_edges_u22_26_flag : 0u);
                block.blob.tree_node_count = count(tree.node_types.size(), "tree nodes");
                block.blob.input_edge_count = tree.input_edge_count;
                block.columns = columns(tree);
            }
            blocks.push_back(block);
        }

        std::uint64_t cursor = align(sizeof(SpqrViewHeaderDisk), "header size");
        header.block_catalog = {cursor, header.tree_block_count};
        cursor = add(
            cursor,
            multiply(header.tree_block_count, sizeof(SpqrTreeBlockRecord), "block catalog bytes"),
            "block catalog end");
        for (LayoutBlock &block : blocks)
        {
            cursor = layout_block(block, cursor);
        }
        header.total_bytes = cursor;

        write_bytes(out, &preamble, sizeof(preamble));
        write_zeroes(out, header_offset - sizeof(preamble));
        write_bytes(out, &header, sizeof(header));

        std::uint64_t written = sizeof(SpqrViewHeaderDisk);
        if (header.block_catalog.offset < written)
            fail("block catalog order");
        write_zeroes(out, header.block_catalog.offset - written);
        for (const LayoutBlock &block : blocks)
        {
            write_bytes(out, &block.record, sizeof(block.record));
        }
        written = add(header.block_catalog.offset,
                      multiply(header.block_catalog.count, sizeof(SpqrTreeBlockRecord),
                               "block catalog write bytes"),
                      "block catalog write end");

        for (const LayoutBlock &block : blocks)
        {
            if (block.empty)
                continue;
            if (block.record.blob_offset < written)
                fail("block blob order");
            write_zeroes(out, block.record.blob_offset - written);
            write_bytes(out, &block.blob, sizeof(block.blob));
            std::uint64_t blob_written = sizeof(block.blob);
            for (const Column &column : block.columns)
            {
                const SpqrViewArrayRefDisk &ref = block.blob.arrays[array_index(column.array)];
                if (ref.offset < blob_written)
                    fail("block column order");
                write_zeroes(out, ref.offset - blob_written);
                const std::uint64_t column_bytes =
                    multiply(column.values, column.stride, "block column write size");
                if (column.values != 0)
                {
                    write_column(out, column);
                }
                blob_written = add(ref.offset, column_bytes, "block column write end");
            }
            if (block.record.blob_size < blob_written)
                fail("block blob size");
            write_zeroes(out, block.record.blob_size - blob_written);
            written = add(block.record.blob_offset, block.record.blob_size, "block blob write end");
        }
        if (written != cursor)
            fail("section layout");
    }

}

// Splits a mapped partitioned index into views, one per part, and checks the section sizes.
namespace spqr_partition_index::split_view
{
    namespace
    {

        constexpr std::uint64_t kAlignment = 8;
        constexpr std::size_t kIoChunk = 1u << 20;

        [[noreturn]] void fail(std::string_view detail)
        {
            throw std::runtime_error(std::string("invalid DIRSPQR: ") + std::string(detail));
        }

        bool same_undirected_endpoints(std::uint32_t first_source, std::uint32_t first_target,
                                       std::uint32_t second_source,
                                       std::uint32_t second_target) noexcept
        {
            return (first_source == second_source && first_target == second_target) ||
                   (first_source == second_target && first_target == second_source);
        }

        bool is_little_endian() noexcept
        {
            const std::uint16_t one = 1;
            return *reinterpret_cast<const std::uint8_t *>(&one) == 1;
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, std::string_view what)
        {
            if (left > std::numeric_limits<std::uint64_t>::max() - right)
                fail(what);
            return left + right;
        }

        std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                                       std::string_view what)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail(what);
            }
            return left * right;
        }

        std::uint64_t as_count(std::size_t value, std::string_view what)
        {
            if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()))
            {
                fail(what);
            }
            return static_cast<std::uint64_t>(value);
        }

        std::size_t as_size(std::uint64_t value, std::string_view what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail(what);
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t align_up(std::uint64_t value, std::string_view what)
        {
            const std::uint64_t remainder = value % kAlignment;
            return remainder == 0 ? value : checked_add(value, kAlignment - remainder, what);
        }

        bool supported_profile(GraphProfile profile) noexcept
        {
            return profile == GraphProfile::oriented_bidirected ||
                   profile == GraphProfile::oriented_directed;
        }

        bool has_all_superbubbles_capabilities(const SplitViewHeaderDisk &header) noexcept
        {
            return (header.capabilities & all_superbubbles_capabilities) ==
                   all_superbubbles_capabilities;
        }

        bool has_tree_traversal_capabilities(const SplitViewHeaderDisk &header) noexcept
        {
            return has_all_superbubbles_capabilities(header) ||
                   ((header.capabilities & tree_traversal_capabilities) ==
                    tree_traversal_capabilities) ||
                   ((header.capabilities & block_arc_tree_traversal_capabilities) ==
                    block_arc_tree_traversal_capabilities) ||
                   ((header.capabilities & legacy_tree_traversal_capabilities) ==
                    legacy_tree_traversal_capabilities);
        }

        bool block_arcs_are_authoritative(const SplitViewHeaderDisk &header) noexcept
        {
            return (header.capabilities & block_arcs_authoritative_capability) != 0u;
        }

        bool compact_block_records(const SplitViewHeaderDisk &header) noexcept
        {
            return (header.capabilities & compact_block_records_capability) != 0u;
        }

        std::uint64_t output_offset(std::ostream &out)
        {
            const std::streampos position = out.tellp();
            if (position == std::streampos(-1))
                fail("cannot tell output position");
            const std::streamoff offset = static_cast<std::streamoff>(position);
            if (offset < 0)
                fail("negative output position");
            return static_cast<std::uint64_t>(offset);
        }

        void seek_output(std::ostream &out, std::uint64_t offset)
        {
            if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
            {
                fail("output offset does not fit stream");
            }
            out.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
            if (!out)
                fail("cannot seek output");
        }

        void write_bytes(std::ostream &out, const void *source, std::uint64_t bytes)
        {
            const auto *cursor = static_cast<const char *>(source);
            while (bytes != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(bytes, kIoChunk);
                out.write(cursor, static_cast<std::streamsize>(chunk));
                if (!out)
                    fail("cannot write section");
                cursor += static_cast<std::size_t>(chunk);
                bytes -= chunk;
            }
        }

        void write_zeroes(std::ostream &out, std::uint64_t bytes)
        {
            std::array<char, kAlignment> zeroes{};
            while (bytes != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(bytes, zeroes.size());
                write_bytes(out, zeroes.data(), chunk);
                bytes -= chunk;
            }
        }

        std::uint64_t element_size(SplitViewArray array, bool compact_blocks = false)
        {
            switch (array)
            {
            case SplitViewArray::vertex_degrees:
                return sizeof(SplitVertexDegreeRecord);
            case SplitViewArray::out_offsets:
                return sizeof(std::uint64_t);
            case SplitViewArray::arcs:
                return sizeof(SplitArcRecord);
            case SplitViewArray::components:
                return sizeof(SplitComponentRecord);
            case SplitViewArray::blocks:
                return sizeof(SplitBlockRecord);
            case SplitViewArray::block_vertices:
                return compact_blocks ? sizeof(CompactSplitBlockVertexRecordDisk)
                                      : sizeof(SplitBlockVertexRecord);
            case SplitViewArray::block_arcs:
                return compact_blocks ? sizeof(CompactSplitBlockArcRecordDisk)
                                      : sizeof(SplitBlockArcRecord);
            case SplitViewArray::embedded_spqr_view:
                return sizeof(std::uint8_t);
            case SplitViewArray::count:
                break;
            }
            fail("unknown array kind");
        }

        std::size_t element_alignment(SplitViewArray array, bool compact_blocks = false)
        {
            switch (array)
            {
            case SplitViewArray::vertex_degrees:
                return alignof(SplitVertexDegreeRecord);
            case SplitViewArray::out_offsets:
                return alignof(std::uint64_t);
            case SplitViewArray::arcs:
                return alignof(SplitArcRecord);
            case SplitViewArray::components:
                return alignof(SplitComponentRecord);
            case SplitViewArray::blocks:
                return alignof(SplitBlockRecord);
            case SplitViewArray::block_vertices:
                return compact_blocks ? alignof(CompactSplitBlockVertexRecordDisk)
                                      : alignof(SplitBlockVertexRecord);
            case SplitViewArray::block_arcs:
                return compact_blocks ? alignof(CompactSplitBlockArcRecordDisk)
                                      : alignof(SplitBlockArcRecord);
            case SplitViewArray::embedded_spqr_view:
                return alignof(std::uint8_t);
            case SplitViewArray::count:
                break;
            }
            fail("unknown array alignment");
        }

        struct RawColumn
        {
            SplitViewArray array = SplitViewArray::vertex_degrees;
            const void *data = nullptr;
            std::uint64_t count = 0;
        };

        template <class T> RawColumn raw_column(SplitViewArray array, const std::vector<T> &values)
        {
            static_assert(std::is_trivially_copyable<T>::value,
                          "DIRSPQR columns must be trivially copyable");
            return {array, values.empty() ? nullptr : values.data(),
                    as_count(values.size(), "column count")};
        }

        void write_raw_column(std::ostream &out, const RawColumn &column, bool compact_blocks)
        {
            if (column.count == 0u)
                return;
            if (!compact_blocks || (column.array != SplitViewArray::block_vertices &&
                                    column.array != SplitViewArray::block_arcs))
            {
                write_bytes(out, column.data,
                            checked_multiply(column.count,
                                             element_size(column.array, compact_blocks),
                                             "column write bytes"));
                return;
            }
            constexpr std::size_t chunk_records = 4096u;
            if (column.array == SplitViewArray::block_vertices)
            {
                const auto *source = static_cast<const SplitBlockVertexRecord *>(column.data);
                std::array<CompactSplitBlockVertexRecordDisk, chunk_records> buffer{};
                for (std::uint64_t begin = 0u; begin != column.count;)
                {
                    const std::uint64_t count =
                        std::min<std::uint64_t>(chunk_records, column.count - begin);
                    for (std::uint64_t i = 0u; i != count; ++i)
                    {
                        buffer[static_cast<std::size_t>(i)].split_vertex =
                            source[static_cast<std::size_t>(begin + i)].split_vertex;
                    }
                    write_bytes(out, buffer.data(),
                                count * sizeof(CompactSplitBlockVertexRecordDisk));
                    begin += count;
                }
                return;
            }
            const auto *source = static_cast<const SplitBlockArcRecord *>(column.data);
            std::array<CompactSplitBlockArcRecordDisk, chunk_records> buffer{};
            for (std::uint64_t begin = 0u; begin != column.count;)
            {
                const std::uint64_t count =
                    std::min<std::uint64_t>(chunk_records, column.count - begin);
                for (std::uint64_t i = 0u; i != count; ++i)
                {
                    const auto &input = source[static_cast<std::size_t>(begin + i)];
                    buffer[static_cast<std::size_t>(i)] = {input.source, input.target};
                }
                write_bytes(out, buffer.data(), count * sizeof(CompactSplitBlockArcRecordDisk));
                begin += count;
            }
        }

        using GraphColumns = std::array<RawColumn, split_view_array_count - 1u>;

        GraphColumns graph_columns(const SplitGraphData &data, SplitViewWriteMode mode)
        {
            const std::vector<SplitVertexDegreeRecord> empty_degrees;
            const std::vector<std::uint64_t> empty_offsets;
            const std::vector<SplitArcRecord> empty_arcs;
            const bool tree_only = mode == SplitViewWriteMode::tree_traversal_only;
            return {{tree_only ? raw_column(SplitViewArray::vertex_degrees, empty_degrees)
                               : raw_column(SplitViewArray::vertex_degrees, data.vertex_degrees),
                     tree_only ? raw_column(SplitViewArray::out_offsets, empty_offsets)
                               : raw_column(SplitViewArray::out_offsets, data.out_offsets),
                     tree_only ? raw_column(SplitViewArray::arcs, empty_arcs)
                               : raw_column(SplitViewArray::arcs, data.arcs),
                     raw_column(SplitViewArray::components, data.components),
                     raw_column(SplitViewArray::blocks, data.blocks),
                     raw_column(SplitViewArray::block_vertices, data.block_vertices),
                     raw_column(SplitViewArray::block_arcs, data.block_arcs)}};
        }

        void require_tree_binding(const SplitGraphData &graph, std::uint64_t block_index,
                                  const spqr_view::SpqrTreeBlockData &tree)
        {
            if (block_index >= graph.blocks.size())
                fail("SPQR block index");
            const auto &block = graph.blocks[static_cast<std::size_t>(block_index)];
            if (tree.block != block.spqr_block)
                fail("SPQR block id binding");

            const std::uint64_t block_vertices = block.vertex_end - block.vertex_begin;
            const std::uint64_t block_arcs = block.arc_end - block.arc_begin;
            const bool has_static_tree = !tree.node_types.empty();
            const bool has_snapshot_tree = !tree.sp_reduction_stats.empty() ||
                                           !tree.sp_reduction_nodes.empty() ||
                                           !tree.sp_reduction_core_edges.empty() ||
                                           !tree.sp_reduction_core_tree_header.empty();
            if (!has_static_tree && !has_snapshot_tree)
            {
                if (block_vertices >= 3u)
                    fail("missing nontrivial SPQR tree");
                return;
            }
            if (tree.input_edge_count != block_arcs)
            {
                fail("SPQR input-edge binding");
            }
            if (!has_static_tree)
            {
                return;
            }
            if (tree.mapping_offsets.size() != tree.node_types.size() + 1u ||
                tree.skeleton_offsets.size() != tree.node_types.size() + 1u ||
                tree.skeleton_node_counts.size() != tree.node_types.size())
            {
                fail("SPQR binding columns");
            }
            for (std::uint8_t type : tree.node_types)
            {
                if (type > 2u)
                    fail("SPQR node type");
            }
            for (std::uint32_t mapped : tree.mappings)
            {
                if (mapped >= block_vertices)
                    fail("SPQR mapping to block vertex");
            }

            for (std::size_t node = 0; node != tree.node_types.size(); ++node)
            {
                const std::uint64_t mapping_begin = tree.mapping_offsets[node];
                const std::uint64_t mapping_end = tree.mapping_offsets[node + 1u];
                if (mapping_end < mapping_begin || mapping_end > tree.mappings.size() ||
                    mapping_end - mapping_begin != tree.skeleton_node_counts[node])
                {
                    fail("SPQR mapping range");
                }
                const std::uint64_t skeleton_begin = tree.skeleton_offsets[node];
                const std::uint64_t skeleton_end = tree.skeleton_offsets[node + 1u];
                if (skeleton_end < skeleton_begin || skeleton_end > tree.skeleton_edges.size())
                {
                    fail("SPQR skeleton range");
                }
                for (std::uint64_t edge_index = skeleton_begin; edge_index != skeleton_end;
                     ++edge_index)
                {
                    const auto &edge = tree.skeleton_edges[static_cast<std::size_t>(edge_index)];
                    if (edge.real_edge == spqr_view::invalid_id)
                        continue;
                    if (edge.real_edge >= block_arcs ||
                        edge.source >= mapping_end - mapping_begin ||
                        edge.target >= mapping_end - mapping_begin)
                    {
                        fail("SPQR real-edge binding");
                    }
                    const auto &directed =
                        graph
                            .block_arcs[static_cast<std::size_t>(block.arc_begin + edge.real_edge)];
                    const std::uint32_t source =
                        tree.mappings[static_cast<std::size_t>(mapping_begin + edge.source)];
                    const std::uint32_t target =
                        tree.mappings[static_cast<std::size_t>(mapping_begin + edge.target)];
                    if (!same_undirected_endpoints(source, target, directed.source,
                                                   directed.target))
                    {
                        fail("SPQR real-edge incidence");
                    }
                }
            }
        }

        void validate_header_contract(const SplitViewHeaderDisk &header)
        {
            if (header.magic != magic || header.version != format_version ||
                header.header_bytes != sizeof(SplitViewHeaderDisk))
            {
                fail("unsupported header");
            }
            if (header.semantic_version != semantic_version)
            {
                fail("unsupported semantic version");
            }
            if (!supported_profile(header.graph_profile))
            {
                fail("unsupported graph profile");
            }
            if ((header.capabilities & ~known_capabilities) != 0)
            {
                fail("unknown capabilities");
            }
            if (!has_all_superbubbles_capabilities(header) &&
                !has_tree_traversal_capabilities(header))
            {
                fail("missing DIRSPQR capability set");
            }
        }

        void validate_ref(const SplitViewArrayRefDisk &ref, SplitViewArray array,
                          std::uint64_t total_bytes, bool compact_blocks)
        {
            const std::uint64_t stride = element_size(array, compact_blocks);
            const std::size_t alignment = element_alignment(array, compact_blocks);
            if (ref.offset > total_bytes || ref.offset % kAlignment != 0 ||
                ref.offset % alignment != 0 || ref.count > (total_bytes - ref.offset) / stride)
            {
                fail("array bounds/alignment");
            }
        }

        void validate_physical_layout(const SplitViewHeaderDisk &header)
        {
            const bool compact_blocks = compact_block_records(header);
            std::uint64_t cursor = align_up(sizeof(SplitViewHeaderDisk), "header layout");
            for (std::size_t i = 0; i != split_view_array_count; ++i)
            {
                const auto array = static_cast<SplitViewArray>(i);
                const auto &ref = header.arrays[i];
                validate_ref(ref, array, header.total_bytes, compact_blocks);
                cursor = align_up(cursor, "array layout");
                if (ref.offset != cursor)
                    fail("non-canonical array placement");
                cursor =
                    checked_add(ref.offset,
                                checked_multiply(ref.count, element_size(array, compact_blocks),
                                                 "array byte size"),
                                "array end");
            }
            if (cursor != header.total_bytes)
                fail("section trailing bytes");
        }

        template <class T>
        T load_pod(const std::uint8_t *bytes, std::uint64_t size, std::uint64_t offset,
                   std::string_view what)
        {
            if (offset > size || sizeof(T) > size - offset)
                fail(what);
            T value{};
            std::memcpy(&value, bytes + static_cast<std::size_t>(offset), sizeof(value));
            return value;
        }

        void validate_mapped_tree_payload(const SplitView &view)
        {
            const auto &header = view.header();
            const auto graph_arcs = view.arcs();
            const bool compact_arc_catalogue = block_arcs_are_authoritative(header);
            const auto components = view.components();
            const auto blocks = view.blocks();
            const auto block_vertices = view.block_vertices();
            const auto block_arcs = view.block_arcs();

            if ((compact_arc_catalogue ? graph_arcs.size != 0u
                                       : graph_arcs.size != header.arc_count) ||
                components.size != header.component_count || blocks.size != header.block_count ||
                block_arcs.size != header.arc_count)
            {
                fail("tree-only column widths");
            }

            for (std::uint64_t arc_id = 0; arc_id != graph_arcs.size; ++arc_id)
            {
                const auto &arc = graph_arcs.at(arc_id);
                if (arc.target >= header.split_vertex_count ||
                    arc.raw_edge >= header.raw_edge_count ||
                    (arc.flags & ~allowed_arc_flags) != 0 ||
                    arc.reserved != std::array<std::uint8_t, 3>{})
                {
                    fail("tree-only arc record");
                }
                if (header.graph_profile == GraphProfile::oriented_directed &&
                    (arc.flags & reverse_complement_arc_flag) != 0)
                {
                    fail("tree-only directed profile reverse arc");
                }
            }

            std::uint64_t previous_vertex = 0;
            std::uint64_t previous_arc = 0;
            std::uint64_t previous_block = 0;
            for (std::uint64_t component_id = 0; component_id != components.size; ++component_id)
            {
                const auto &component = components.at(component_id);
                if (component.vertex_begin != previous_vertex ||
                    component.arc_begin != previous_arc ||
                    component.block_begin != previous_block ||
                    component.vertex_begin > component.vertex_end ||
                    component.vertex_end > header.split_vertex_count ||
                    component.arc_begin > component.arc_end ||
                    component.arc_end > header.arc_count ||
                    component.block_begin > component.block_end ||
                    component.block_end > header.block_count ||
                    (component.vertex_begin & 1u) != 0 || (component.vertex_end & 1u) != 0)
                {
                    fail("tree-only component ranges");
                }
                previous_vertex = component.vertex_end;
                previous_arc = component.arc_end;
                previous_block = component.block_end;
            }
            if (previous_vertex != header.split_vertex_count || previous_arc != header.arc_count ||
                previous_block != header.block_count)
            {
                fail("tree-only component coverage");
            }

            std::vector<std::uint8_t> seen_arcs(as_size(header.arc_count, "arc count"), 0u);
            std::uint64_t previous_block_vertex = 0;
            std::uint64_t previous_block_arc = 0;
            for (std::uint64_t block_id = 0; block_id != blocks.size; ++block_id)
            {
                const auto &block = blocks.at(block_id);
                if (block.component >= components.size || block.spqr_block != block_id ||
                    block.vertex_begin != previous_block_vertex ||
                    block.arc_begin != previous_block_arc ||
                    block.vertex_begin >= block.vertex_end ||
                    block.vertex_end > block_vertices.size || block.arc_begin >= block.arc_end ||
                    block.arc_end > block_arcs.size)
                {
                    fail("tree-only block ranges");
                }
                const auto &component = components.at(block.component);
                if (block_id < component.block_begin || block_id >= component.block_end)
                {
                    fail("tree-only block component binding");
                }

                const std::uint64_t vertex_count = block.vertex_end - block.vertex_begin;
                std::vector<std::uint32_t> local_in(as_size(vertex_count, "block vertices"), 0u);
                std::vector<std::uint32_t> local_out(as_size(vertex_count, "block vertices"), 0u);
                std::vector<std::uint32_t> unique_vertices;
                unique_vertices.reserve(as_size(vertex_count, "block vertices"));
                for (std::uint64_t local = 0; local != vertex_count; ++local)
                {
                    const auto &vertex = block_vertices.at(block.vertex_begin + local);
                    if (vertex.split_vertex < component.vertex_begin ||
                        vertex.split_vertex >= component.vertex_end)
                    {
                        fail("tree-only block vertex component");
                    }
                    unique_vertices.push_back(vertex.split_vertex);
                }
                std::sort(unique_vertices.begin(), unique_vertices.end());
                if (std::adjacent_find(unique_vertices.begin(), unique_vertices.end()) !=
                    unique_vertices.end())
                {
                    fail("tree-only duplicate block vertex");
                }
                for (std::uint64_t input = block.arc_begin; input != block.arc_end; ++input)
                {
                    const auto &arc = block_arcs.at(input);
                    if (arc.source >= vertex_count || arc.target >= vertex_count ||
                        arc.arc >= header.arc_count || seen_arcs[arc.arc] != 0)
                    {
                        fail("tree-only block arc");
                    }
                    seen_arcs[arc.arc] = 1;
                    if (local_out[arc.source] == invalid_id || local_in[arc.target] == invalid_id)
                    {
                        fail("tree-only block degree overflow");
                    }
                    ++local_out[arc.source];
                    ++local_in[arc.target];
                }
                for (std::uint64_t local = 0; local != vertex_count; ++local)
                {
                    const auto vertex = block_vertices.at(block.vertex_begin + local);
                    const std::uint32_t derived_in = local_in[static_cast<std::size_t>(local)];
                    const std::uint32_t derived_out = local_out[static_cast<std::size_t>(local)];
                    if ((derived_in == 0u && derived_out == 0u) ||
                        (!compact_arc_catalogue &&
                         (vertex.local_in != derived_in || vertex.local_out != derived_out)))
                    {
                        fail("tree-only block local degrees");
                    }
                }

                const auto tree = view.spqr_view().find_block(block.spqr_block);
                if (!tree.valid())
                    fail("tree-only missing embedded SPQR block");
                if (tree.empty())
                {
                    if (vertex_count >= 3u)
                        fail("tree-only missing nontrivial embedded SPQR tree");
                }
                else
                {
                    if (tree.input_edge_count() != block.arc_end - block.arc_begin)
                    {
                        fail("tree-only embedded SPQR input-edge binding");
                    }
                    const auto types = tree.node_types();
                    const auto skeleton_counts = tree.skeleton_node_counts();
                    const auto skeleton_offsets = tree.skeleton_offsets();
                    const auto skeleton_edges = tree.skeleton_edges();
                    const auto mapping_offsets = tree.mapping_offsets();
                    const auto mappings = tree.mappings();
                    for (std::uint64_t node = 0; node != types.size; ++node)
                    {
                        if (types.at(node) > 2u)
                            fail("tree-only embedded SPQR node type");
                        const std::uint64_t mapping_begin = mapping_offsets.at(node);
                        const std::uint64_t mapping_end = mapping_offsets.at(node + 1u);
                        if (mapping_end - mapping_begin != skeleton_counts.at(node))
                        {
                            fail("tree-only embedded SPQR mapping width");
                        }
                        for (std::uint64_t mapping = mapping_begin; mapping != mapping_end;
                             ++mapping)
                        {
                            if (mappings.at(mapping) >= vertex_count)
                            {
                                fail("tree-only embedded SPQR mapping");
                            }
                        }
                        const std::uint64_t skeleton_begin = skeleton_offsets.at(node);
                        const std::uint64_t skeleton_end = skeleton_offsets.at(node + 1u);
                        for (std::uint64_t edge_id = skeleton_begin; edge_id != skeleton_end;
                             ++edge_id)
                        {
                            const auto &edge = skeleton_edges.at(edge_id);
                            if (edge.real_edge == spqr_view::invalid_id)
                                continue;
                            const auto &directed = block_arcs.at(block.arc_begin + edge.real_edge);
                            const std::uint32_t source = mappings.at(mapping_begin + edge.source);
                            const std::uint32_t target = mappings.at(mapping_begin + edge.target);
                            if (!same_undirected_endpoints(source, target, directed.source,
                                                           directed.target))
                            {
                                fail("tree-only embedded SPQR real-edge incidence");
                            }
                        }
                    }
                }

                previous_block_vertex = block.vertex_end;
                previous_block_arc = block.arc_end;
            }
            if (previous_block_vertex != block_vertices.size ||
                previous_block_arc != block_arcs.size)
            {
                fail("tree-only block coverage");
            }
            for (std::uint8_t seen : seen_arcs)
            {
                if (seen != 1u)
                    fail("tree-only arc block ownership");
            }
        }

        void validate_mapped_payload(const SplitView &view)
        {
            const auto &header = view.header();
            const auto degrees = view.vertex_degrees();
            const auto offsets = view.out_offsets();
            const auto graph_arcs = view.arcs();
            const auto components = view.components();
            const auto blocks = view.blocks();
            const auto block_vertices = view.block_vertices();
            const auto block_arcs = view.block_arcs();

            std::vector<std::uint32_t> incoming(
                as_size(header.split_vertex_count, "split vertex count"), 0u);
            std::vector<std::uint32_t> arc_sources(as_size(header.arc_count, "arc count"),
                                                   invalid_id);
            for (std::uint64_t source = 0; source != header.split_vertex_count; ++source)
            {
                const std::uint64_t begin = offsets.at(source);
                const std::uint64_t end = offsets.at(source + 1u);
                if (begin > end || end > header.arc_count ||
                    end - begin != degrees.at(source).global_out)
                {
                    fail("out CSR/degrees");
                }
                std::uint32_t previous = 0;
                bool has_previous = false;
                for (std::uint64_t arc_id = begin; arc_id != end; ++arc_id)
                {
                    const auto &arc = graph_arcs.at(arc_id);
                    if (arc.target >= header.split_vertex_count ||
                        arc.raw_edge >= header.raw_edge_count ||
                        (arc.flags & ~allowed_arc_flags) != 0 ||
                        arc.reserved != std::array<std::uint8_t, 3>{})
                    {
                        fail("arc record");
                    }
                    if (header.graph_profile == GraphProfile::oriented_directed &&
                        (arc.flags & reverse_complement_arc_flag) != 0)
                    {
                        fail("directed profile reverse arc");
                    }
                    if (has_previous && previous >= arc.target)
                    {
                        fail("duplicate/unsorted directed arc");
                    }
                    previous = arc.target;
                    has_previous = true;
                    if (incoming[arc.target] == invalid_id)
                        fail("incoming degree overflow");
                    ++incoming[arc.target];
                    arc_sources[static_cast<std::size_t>(arc_id)] =
                        static_cast<std::uint32_t>(source);
                }
            }
            for (std::uint64_t vertex = 0; vertex != header.split_vertex_count; ++vertex)
            {
                if (incoming[static_cast<std::size_t>(vertex)] != degrees.at(vertex).global_in)
                {
                    fail("global incoming degree");
                }
            }

            std::uint64_t previous_vertex = 0;
            std::uint64_t previous_arc = 0;
            std::uint64_t previous_block = 0;
            for (std::uint64_t component_id = 0; component_id != components.size; ++component_id)
            {
                const auto &component = components.at(component_id);
                if (component.vertex_begin != previous_vertex ||
                    component.arc_begin != previous_arc ||
                    component.block_begin != previous_block ||
                    component.vertex_begin > component.vertex_end ||
                    component.vertex_end > header.split_vertex_count ||
                    component.arc_begin > component.arc_end ||
                    component.arc_end > header.arc_count ||
                    component.block_begin > component.block_end ||
                    component.block_end > header.block_count ||
                    (component.vertex_begin & 1u) != 0 || (component.vertex_end & 1u) != 0 ||
                    component.arc_begin != offsets.at(component.vertex_begin) ||
                    component.arc_end != offsets.at(component.vertex_end))
                {
                    fail("component ranges");
                }
                for (std::uint64_t arc_id = component.arc_begin; arc_id != component.arc_end;
                     ++arc_id)
                {
                    const auto target = graph_arcs.at(arc_id).target;
                    if (target < component.vertex_begin || target >= component.vertex_end)
                    {
                        fail("cross-component arc");
                    }
                }
                previous_vertex = component.vertex_end;
                previous_arc = component.arc_end;
                previous_block = component.block_end;
            }
            if (previous_vertex != header.split_vertex_count || previous_arc != header.arc_count ||
                previous_block != header.block_count)
            {
                fail("component coverage");
            }

            std::vector<std::uint8_t> seen_arcs(as_size(header.arc_count, "arc count"), 0u);
            std::uint64_t previous_block_vertex = 0;
            std::uint64_t previous_block_arc = 0;
            for (std::uint64_t block_id = 0; block_id != blocks.size; ++block_id)
            {
                const auto &block = blocks.at(block_id);
                if (block.component >= components.size || block.spqr_block != block_id ||
                    block.vertex_begin != previous_block_vertex ||
                    block.arc_begin != previous_block_arc ||
                    block.vertex_begin >= block.vertex_end ||
                    block.vertex_end > block_vertices.size || block.arc_begin >= block.arc_end ||
                    block.arc_end > block_arcs.size)
                {
                    fail("block ranges");
                }
                const auto &component = components.at(block.component);
                if (block_id < component.block_begin || block_id >= component.block_end)
                {
                    fail("block component binding");
                }

                const std::uint64_t vertex_count = block.vertex_end - block.vertex_begin;
                std::vector<std::uint32_t> local_in(as_size(vertex_count, "block vertices"), 0u);
                std::vector<std::uint32_t> local_out(as_size(vertex_count, "block vertices"), 0u);
                std::vector<std::uint32_t> unique_vertices;
                unique_vertices.reserve(as_size(vertex_count, "block vertices"));
                for (std::uint64_t local = 0; local != vertex_count; ++local)
                {
                    const auto &vertex = block_vertices.at(block.vertex_begin + local);
                    if (vertex.split_vertex < component.vertex_begin ||
                        vertex.split_vertex >= component.vertex_end)
                    {
                        fail("block vertex component");
                    }
                    unique_vertices.push_back(vertex.split_vertex);
                }
                std::sort(unique_vertices.begin(), unique_vertices.end());
                if (std::adjacent_find(unique_vertices.begin(), unique_vertices.end()) !=
                    unique_vertices.end())
                {
                    fail("duplicate block vertex");
                }
                for (std::uint64_t input = block.arc_begin; input != block.arc_end; ++input)
                {
                    const auto &arc = block_arcs.at(input);
                    if (arc.source >= vertex_count || arc.target >= vertex_count ||
                        arc.arc >= header.arc_count || seen_arcs[arc.arc] != 0)
                    {
                        fail("block arc");
                    }
                    seen_arcs[arc.arc] = 1;
                    const auto split_source =
                        block_vertices.at(block.vertex_begin + arc.source).split_vertex;
                    const auto split_target =
                        block_vertices.at(block.vertex_begin + arc.target).split_vertex;
                    if (arc_sources[arc.arc] != split_source ||
                        graph_arcs.at(arc.arc).target != split_target)
                    {
                        fail("block arc endpoint binding");
                    }
                    if (local_out[arc.source] == invalid_id || local_in[arc.target] == invalid_id)
                    {
                        fail("block degree overflow");
                    }
                    ++local_out[arc.source];
                    ++local_in[arc.target];
                }
                for (std::uint64_t local = 0; local != vertex_count; ++local)
                {
                    const auto &vertex = block_vertices.at(block.vertex_begin + local);
                    if (vertex.local_in != local_in[static_cast<std::size_t>(local)] ||
                        vertex.local_out != local_out[static_cast<std::size_t>(local)] ||
                        (vertex.local_in == 0 && vertex.local_out == 0))
                    {
                        fail("block local degrees");
                    }
                }

                const auto tree = view.spqr_view().find_block(block.spqr_block);
                if (!tree.valid())
                    fail("missing embedded SPQR block");
                if (tree.empty())
                {
                    if (vertex_count >= 3u)
                        fail("missing nontrivial embedded SPQR tree");
                }
                else
                {
                    if (tree.input_edge_count() != block.arc_end - block.arc_begin)
                    {
                        fail("embedded SPQR input-edge binding");
                    }
                    const auto types = tree.node_types();
                    const auto skeleton_counts = tree.skeleton_node_counts();
                    const auto skeleton_offsets = tree.skeleton_offsets();
                    const auto skeleton_edges = tree.skeleton_edges();
                    const auto mapping_offsets = tree.mapping_offsets();
                    const auto mappings = tree.mappings();
                    for (std::uint64_t node = 0; node != types.size; ++node)
                    {
                        if (types.at(node) > 2u)
                            fail("embedded SPQR node type");
                        const std::uint64_t mapping_begin = mapping_offsets.at(node);
                        const std::uint64_t mapping_end = mapping_offsets.at(node + 1u);
                        if (mapping_end - mapping_begin != skeleton_counts.at(node))
                        {
                            fail("embedded SPQR mapping width");
                        }
                        for (std::uint64_t mapping = mapping_begin; mapping != mapping_end;
                             ++mapping)
                        {
                            if (mappings.at(mapping) >= vertex_count)
                            {
                                fail("embedded SPQR mapping");
                            }
                        }
                        const std::uint64_t skeleton_begin = skeleton_offsets.at(node);
                        const std::uint64_t skeleton_end = skeleton_offsets.at(node + 1u);
                        for (std::uint64_t edge_id = skeleton_begin; edge_id != skeleton_end;
                             ++edge_id)
                        {
                            const auto &edge = skeleton_edges.at(edge_id);
                            if (edge.real_edge == spqr_view::invalid_id)
                                continue;
                            const auto &directed = block_arcs.at(block.arc_begin + edge.real_edge);
                            const std::uint32_t source = mappings.at(mapping_begin + edge.source);
                            const std::uint32_t target = mappings.at(mapping_begin + edge.target);
                            if (!same_undirected_endpoints(source, target, directed.source,
                                                           directed.target))
                            {
                                fail("embedded SPQR real-edge incidence");
                            }
                        }
                    }
                }

                previous_block_vertex = block.vertex_end;
                previous_block_arc = block.arc_end;
            }
            if (previous_block_vertex != block_vertices.size ||
                previous_block_arc != block_arcs.size || block_arcs.size != header.arc_count)
            {
                fail("block coverage");
            }
            for (std::uint8_t seen : seen_arcs)
            {
                if (seen != 1u)
                    fail("arc block ownership");
            }
        }

    }

    void validate_split_graph_data(const SplitGraphData &data)
    {
        if (!is_little_endian())
            fail("requires a little-endian host");
        if (data.shard_index == invalid_u64)
            fail("missing shard binding");
        if (!supported_profile(data.graph_profile))
            fail("graph profile");
        if (data.raw_node_count > invalid_id / 2u)
            fail("raw node count");
        if (data.raw_edge_count > invalid_id)
            fail("raw edge count");

        const std::uint64_t split_vertices =
            checked_multiply(data.raw_node_count, 2u, "split vertex count");
        const std::uint64_t arcs = as_count(data.arcs.size(), "arc count");
        if (split_vertices > invalid_id || arcs > invalid_id)
            fail("u32 id width");
        if (data.vertex_degrees.size() != split_vertices ||
            data.out_offsets.size() != split_vertices + 1u || data.out_offsets.empty() ||
            data.out_offsets.front() != 0 || data.out_offsets.back() != arcs)
        {
            fail("graph column widths");
        }

        std::vector<std::uint32_t> incoming(as_size(split_vertices, "split vertices"), 0u);
        std::vector<std::uint32_t> arc_sources(as_size(arcs, "arcs"), invalid_id);
        for (std::uint64_t source = 0; source != split_vertices; ++source)
        {
            const std::uint64_t begin = data.out_offsets[static_cast<std::size_t>(source)];
            const std::uint64_t end = data.out_offsets[static_cast<std::size_t>(source + 1u)];
            if (begin > end || end > arcs ||
                end - begin != data.vertex_degrees[static_cast<std::size_t>(source)].global_out)
            {
                fail("out CSR/degrees");
            }
            std::uint32_t previous = 0;
            bool has_previous = false;
            for (std::uint64_t arc_id = begin; arc_id != end; ++arc_id)
            {
                const auto &arc = data.arcs[static_cast<std::size_t>(arc_id)];
                if (arc.target >= split_vertices || arc.raw_edge >= data.raw_edge_count ||
                    (arc.flags & ~allowed_arc_flags) != 0 ||
                    arc.reserved != std::array<std::uint8_t, 3>{})
                {
                    fail("arc record");
                }
                if (data.graph_profile == GraphProfile::oriented_directed &&
                    (arc.flags & reverse_complement_arc_flag) != 0)
                {
                    fail("directed profile reverse arc");
                }
                if (has_previous && previous >= arc.target)
                {
                    fail("duplicate/unsorted directed arc");
                }
                previous = arc.target;
                has_previous = true;
                if (incoming[arc.target] == invalid_id)
                    fail("incoming degree overflow");
                ++incoming[arc.target];
                arc_sources[static_cast<std::size_t>(arc_id)] = static_cast<std::uint32_t>(source);
            }
        }
        for (std::uint64_t vertex = 0; vertex != split_vertices; ++vertex)
        {
            if (incoming[static_cast<std::size_t>(vertex)] !=
                data.vertex_degrees[static_cast<std::size_t>(vertex)].global_in)
            {
                fail("global incoming degree");
            }
        }

        const std::uint64_t block_count = as_count(data.blocks.size(), "block count");
        std::uint64_t previous_vertex = 0;
        std::uint64_t previous_arc = 0;
        std::uint64_t previous_block = 0;
        for (const auto &component : data.components)
        {
            if (component.vertex_begin != previous_vertex || component.arc_begin != previous_arc ||
                component.block_begin != previous_block ||
                component.vertex_begin > component.vertex_end ||
                component.vertex_end > split_vertices || component.arc_begin > component.arc_end ||
                component.arc_end > arcs || component.block_begin > component.block_end ||
                component.block_end > block_count || (component.vertex_begin & 1u) != 0 ||
                (component.vertex_end & 1u) != 0 ||
                component.arc_begin !=
                    data.out_offsets[static_cast<std::size_t>(component.vertex_begin)] ||
                component.arc_end !=
                    data.out_offsets[static_cast<std::size_t>(component.vertex_end)])
            {
                fail("component ranges");
            }
            for (std::uint64_t arc_id = component.arc_begin; arc_id != component.arc_end; ++arc_id)
            {
                const auto target = data.arcs[static_cast<std::size_t>(arc_id)].target;
                if (target < component.vertex_begin || target >= component.vertex_end)
                {
                    fail("cross-component arc");
                }
            }
            previous_vertex = component.vertex_end;
            previous_arc = component.arc_end;
            previous_block = component.block_end;
        }
        if (previous_vertex != split_vertices || previous_arc != arcs ||
            previous_block != block_count)
        {
            fail("component coverage");
        }

        if (data.block_arcs.size() != arcs)
            fail("block arc coverage width");
        std::vector<std::uint8_t> seen_arcs(as_size(arcs, "arcs"), 0u);
        std::uint64_t previous_block_vertex = 0;
        std::uint64_t previous_block_arc = 0;
        for (std::uint64_t block_id = 0; block_id != block_count; ++block_id)
        {
            const auto &block = data.blocks[static_cast<std::size_t>(block_id)];
            if (block.component >= data.components.size() || block.spqr_block != block_id ||
                block.vertex_begin != previous_block_vertex ||
                block.arc_begin != previous_block_arc || block.vertex_begin >= block.vertex_end ||
                block.vertex_end > data.block_vertices.size() || block.arc_begin >= block.arc_end ||
                block.arc_end > data.block_arcs.size())
            {
                fail("block ranges");
            }
            const auto &component = data.components[block.component];
            if (block_id < component.block_begin || block_id >= component.block_end)
            {
                fail("block component binding");
            }
            const std::uint64_t vertex_count = block.vertex_end - block.vertex_begin;
            std::vector<std::uint32_t> local_in(as_size(vertex_count, "block vertices"), 0u);
            std::vector<std::uint32_t> local_out(as_size(vertex_count, "block vertices"), 0u);
            std::vector<std::uint32_t> unique_vertices;
            unique_vertices.reserve(as_size(vertex_count, "block vertices"));
            for (std::uint64_t local = 0; local != vertex_count; ++local)
            {
                const auto &vertex =
                    data.block_vertices[static_cast<std::size_t>(block.vertex_begin + local)];
                if (vertex.split_vertex < component.vertex_begin ||
                    vertex.split_vertex >= component.vertex_end)
                {
                    fail("block vertex component");
                }
                unique_vertices.push_back(vertex.split_vertex);
            }
            std::sort(unique_vertices.begin(), unique_vertices.end());
            if (std::adjacent_find(unique_vertices.begin(), unique_vertices.end()) !=
                unique_vertices.end())
            {
                fail("duplicate block vertex");
            }
            for (std::uint64_t input = block.arc_begin; input != block.arc_end; ++input)
            {
                const auto &arc = data.block_arcs[static_cast<std::size_t>(input)];
                if (arc.source >= vertex_count || arc.target >= vertex_count || arc.arc >= arcs ||
                    seen_arcs[arc.arc] != 0)
                {
                    fail("block arc");
                }
                seen_arcs[arc.arc] = 1;
                const auto split_source =
                    data.block_vertices[static_cast<std::size_t>(block.vertex_begin + arc.source)]
                        .split_vertex;
                const auto split_target =
                    data.block_vertices[static_cast<std::size_t>(block.vertex_begin + arc.target)]
                        .split_vertex;
                if (arc_sources[arc.arc] != split_source ||
                    data.arcs[arc.arc].target != split_target)
                {
                    fail("block arc endpoint binding");
                }
                if (local_out[arc.source] == invalid_id || local_in[arc.target] == invalid_id)
                {
                    fail("block degree overflow");
                }
                ++local_out[arc.source];
                ++local_in[arc.target];
            }
            for (std::uint64_t local = 0; local != vertex_count; ++local)
            {
                const auto &vertex =
                    data.block_vertices[static_cast<std::size_t>(block.vertex_begin + local)];
                if (vertex.local_in != local_in[static_cast<std::size_t>(local)] ||
                    vertex.local_out != local_out[static_cast<std::size_t>(local)] ||
                    (vertex.local_in == 0 && vertex.local_out == 0))
                {
                    fail("block local degrees");
                }
            }
            previous_block_vertex = block.vertex_end;
            previous_block_arc = block.arc_end;
        }
        if (previous_block_vertex != data.block_vertices.size() ||
            previous_block_arc != data.block_arcs.size())
        {
            fail("block coverage");
        }
        for (std::uint8_t seen : seen_arcs)
        {
            if (seen != 1u)
                fail("arc block ownership");
        }
    }

    ValidatedSplitViewData validate_split_view_data_once(const SplitViewData &data)
    {
        validate_split_graph_data(data.graph);
        const bool stored = !data.spqr_blocks.empty();
        const bool transient = !data.transient_compact_spqr_blocks.empty();
        if (data.graph.blocks.empty())
        {
            if (stored || transient)
            {
                fail("unexpected SPQR representation for empty block catalogue");
            }
            return ValidatedSplitViewData(data);
        }
        if (stored == transient)
        {
            fail("exactly one SPQR block representation is required");
        }
        if (stored)
        {
            if (data.spqr_blocks.size() != data.graph.blocks.size())
            {
                fail("SPQR block count");
            }
            spqr_view::validate_spqr_tree_blocks(data.graph.shard_index, data.spqr_blocks);
            for (std::uint64_t block = 0; block != data.spqr_blocks.size(); ++block)
            {
                require_tree_binding(data.graph, block,
                                     data.spqr_blocks[static_cast<std::size_t>(block)]);
            }
        }
        else
        {
            if (data.transient_compact_spqr_blocks.size() != data.graph.blocks.size())
            {
                fail("transient compact SPQR block count");
            }
            for (std::uint64_t block = 0; block != data.transient_compact_spqr_blocks.size();
                 ++block)
            {
                const auto &record = data.graph.blocks[static_cast<std::size_t>(block)];
                const auto &tree =
                    data.transient_compact_spqr_blocks[static_cast<std::size_t>(block)];
                const std::uint64_t vertex_count = record.vertex_end - record.vertex_begin;
                const std::uint64_t arc_count = record.arc_end - record.arc_begin;
                if (vertex_count < 3u)
                {
                    if (tree.valid())
                        fail("unexpected trivial compact SPQR tree");
                }
                else if (!tree.valid() || tree.block() != record.spqr_block ||
                         tree.input_edge_count() != arc_count)
                {
                    fail("transient compact SPQR block binding");
                }
            }
        }
        return ValidatedSplitViewData(data);
    }

    void validate_split_view_data(const SplitViewData &data)
    {
        (void)validate_split_view_data_once(data);
    }

    const SplitGraphData &persistent_graph_for_writer(const ValidatedSplitViewData &validated)
    {
        const SplitViewData &data = validated.data();
        if (!data.transient_compact_spqr_blocks.empty())
        {
            fail("transient compact SPQR plans cannot be serialized");
        }
        return data.graph;
    }

    SplitViewStreamWriter::SplitViewStreamWriter(std::ostream &out, const SplitGraphData &graph)
        : SplitViewStreamWriter(out, graph, false, SplitViewWriteMode::full_all_superbubbles)
    {
    }

    SplitViewStreamWriter::SplitViewStreamWriter(std::ostream &out,
                                                 const ValidatedSplitViewData &validated)
        : SplitViewStreamWriter(out, persistent_graph_for_writer(validated), true,
                                SplitViewWriteMode::full_all_superbubbles)
    {
    }

    SplitViewStreamWriter::SplitViewStreamWriter(std::ostream &out,
                                                 const ValidatedSplitViewData &validated,
                                                 SplitViewWriteMode mode)
        : SplitViewStreamWriter(out, persistent_graph_for_writer(validated), true, mode)
    {
    }

    SplitViewStreamWriter::SplitViewStreamWriter(std::ostream &out, const SplitGraphData &graph,
                                                 SplitViewWriteMode mode)
        : SplitViewStreamWriter(out, graph, false, mode)
    {
    }

    SplitViewStreamWriter::SplitViewStreamWriter(std::ostream &out, const SplitGraphData &graph,
                                                 bool graph_is_validated, SplitViewWriteMode mode)
        : out_(&out), graph_(&graph)
    {
        if (!graph_is_validated)
            validate_split_graph_data(graph);

        const std::uint64_t section_begin = output_offset(out);
        header_file_offset_ =
            align_up(checked_add(section_begin, sizeof(SplitViewPreambleDisk), "header begin"),
                     "header alignment");
        const std::uint64_t header_offset = header_file_offset_ - section_begin;
        if (header_offset > std::numeric_limits<std::uint32_t>::max())
        {
            fail("header offset");
        }

        SplitViewPreambleDisk preamble{};
        preamble.magic = magic;
        preamble.version = format_version;
        preamble.header_offset = static_cast<std::uint32_t>(header_offset);

        header_.magic = magic;
        header_.version = format_version;
        header_.header_bytes = sizeof(SplitViewHeaderDisk);
        header_.shard_index = graph.shard_index;
        header_.shard_offset = graph.shard_offset;
        header_.shard_size = graph.shard_size;
        header_.capabilities = mode == SplitViewWriteMode::tree_traversal_only
                                   ? tree_traversal_capabilities
                                   : all_superbubbles_capabilities;
        header_.semantic_version = semantic_version;
        header_.graph_profile = graph.graph_profile;
        header_.raw_node_count = graph.raw_node_count;
        header_.raw_edge_count = graph.raw_edge_count;
        header_.split_vertex_count = as_count(graph.vertex_degrees.size(), "split vertex count");
        header_.arc_count = as_count(graph.arcs.size(), "arc count");
        header_.component_count = graph.components.size();
        header_.block_count = graph.blocks.size();

        const auto columns = graph_columns(graph, mode);
        const bool compact_blocks = mode == SplitViewWriteMode::tree_traversal_only;
        std::uint64_t cursor = align_up(sizeof(SplitViewHeaderDisk), "header layout");
        for (const auto &column : columns)
        {
            cursor = align_up(cursor, "column alignment");
            header_.arrays[static_cast<std::size_t>(column.array)] = {cursor, column.count};
            cursor = checked_add(cursor,
                                 checked_multiply(column.count,
                                                  element_size(column.array, compact_blocks),
                                                  "column bytes"),
                                 "column end");
        }
        cursor = align_up(cursor, "embedded SPQRVIEW alignment");
        header_.arrays[static_cast<std::size_t>(SplitViewArray::embedded_spqr_view)] = {cursor, 0};
        spqr_payload_file_offset_ =
            checked_add(header_file_offset_, cursor, "embedded SPQRVIEW offset");

        write_bytes(out, &preamble, sizeof(preamble));
        write_zeroes(out, header_offset - sizeof(preamble));
        write_bytes(out, &header_, sizeof(header_));
        std::uint64_t written = sizeof(SplitViewHeaderDisk);
        for (const auto &column : columns)
        {
            const auto &ref = header_.arrays[static_cast<std::size_t>(column.array)];
            if (ref.offset < written)
                fail("column order");
            write_zeroes(out, ref.offset - written);
            const std::uint64_t bytes = checked_multiply(
                column.count, element_size(column.array, compact_blocks), "column write bytes");
            if (bytes != 0u)
                write_raw_column(out, column, compact_blocks);
            written = ref.offset + bytes;
        }
        if (cursor < written)
            fail("embedded SPQRVIEW order");
        write_zeroes(out, cursor - written);
        if (output_offset(out) != spqr_payload_file_offset_)
        {
            fail("embedded SPQRVIEW placement");
        }

        spqr_writer_ = std::make_unique<spqr_view::SpqrViewStreamWriter>(
            out, graph.shard_index, graph.shard_offset, graph.shard_size, graph.blocks.size());
    }

    SplitViewStreamWriter::~SplitViewStreamWriter() = default;

    void SplitViewStreamWriter::append(const spqr_view::SpqrTreeBlockData &tree)
    {
        if (finished_)
            fail("append after finish");
        if (appended_blocks_ >= graph_->blocks.size())
            fail("too many SPQR blocks");
        require_tree_binding(*graph_, appended_blocks_, tree);
        spqr_writer_->append(tree);
        ++appended_blocks_;
    }

    void SplitViewStreamWriter::append_validated(const ValidatedSplitViewData &validated)
    {
        if (finished_)
            fail("append after finish");
        if (appended_blocks_ >= graph_->blocks.size())
            fail("too many SPQR blocks");
        const SplitViewData &data = validated.data();
        if (&data.graph != graph_ || appended_blocks_ >= data.spqr_blocks.size())
        {
            fail("validated split writer token binding");
        }
        const auto &tree = data.spqr_blocks[static_cast<std::size_t>(appended_blocks_)];
        spqr_writer_->append_validated(tree);
        ++appended_blocks_;
    }

    void SplitViewStreamWriter::finish()
    {
        if (finished_)
            fail("stream already finished");
        if (appended_blocks_ != graph_->blocks.size())
            fail("SPQR block count");
        spqr_writer_->finish();
        const std::uint64_t end = output_offset(*out_);
        if (end < spqr_payload_file_offset_)
            fail("embedded SPQRVIEW size");
        auto &embedded =
            header_.arrays[static_cast<std::size_t>(SplitViewArray::embedded_spqr_view)];
        embedded.count = end - spqr_payload_file_offset_;
        header_.total_bytes = end - header_file_offset_;
        seek_output(*out_, header_file_offset_);
        write_bytes(*out_, &header_, sizeof(header_));
        seek_output(*out_, end);
        finished_ = true;
    }

    std::uint64_t SplitViewStreamWriter::spqr_header_file_offset() const
    {
        if (spqr_writer_ == nullptr)
            fail("SPQR writer is not bound");
        return spqr_writer_->header_file_offset();
    }

    SplitViewHeaderDisk SplitViewStreamWriter::bound_header(std::uint64_t shard_offset,
                                                            std::uint64_t shard_size) const
    {
        if (!finished_)
            fail("bind unfinished stream");
        SplitViewHeaderDisk bound = header_;
        bound.shard_offset = shard_offset;
        bound.shard_size = shard_size;
        return bound;
    }

    spqr_view::SpqrViewHeaderDisk
    SplitViewStreamWriter::bound_spqr_header(std::uint64_t shard_offset,
                                             std::uint64_t shard_size) const
    {
        if (!finished_)
            fail("bind unfinished stream");
        return spqr_writer_->bound_header(shard_offset, shard_size);
    }

    void write_split_view(std::ostream &out, const SplitViewData &data)
    {
        write_split_view_validated(out, validate_split_view_data_once(data));
    }

    void write_split_view_validated(std::ostream &out, const ValidatedSplitViewData &validated)
    {
        const SplitViewData &data = validated.data();
        SplitViewStreamWriter stream(out, validated);
        for (std::size_t block = 0; block != data.spqr_blocks.size(); ++block)
        {
            stream.append_validated(validated);
        }
        stream.finish();
    }

    void write_split_tree_view_validated(std::ostream &out, const ValidatedSplitViewData &validated)
    {
        const SplitViewData &data = validated.data();
        SplitViewStreamWriter stream(out, validated, SplitViewWriteMode::tree_traversal_only);
        for (std::size_t block = 0; block != data.spqr_blocks.size(); ++block)
        {
            stream.append_validated(validated);
        }
        stream.finish();
    }

    void write_split_tree_view_validated_bound(std::ostream &out,
                                               const ValidatedSplitViewData &validated,
                                               std::uint64_t shard_offset, std::uint64_t shard_size)
    {
        const SplitViewData &data = validated.data();
        if (data.graph.shard_offset != 0u || data.graph.shard_size != 0u)
        {
            fail("validated split tree view is already physically bound");
        }

        SplitViewStreamWriter stream(out, validated, SplitViewWriteMode::tree_traversal_only);
        for (std::size_t block = 0; block != data.spqr_blocks.size(); ++block)
        {
            stream.append_validated(validated);
        }
        stream.finish();

        const std::uint64_t end = output_offset(out);
        const SplitViewHeaderDisk bound_split_header =
            stream.bound_header(shard_offset, shard_size);
        const spqr_view::SpqrViewHeaderDisk bound_spqr_header =
            stream.bound_spqr_header(shard_offset, shard_size);

        seek_output(out, stream.header_file_offset());
        write_bytes(out, &bound_split_header, sizeof(bound_split_header));
        seek_output(out, stream.spqr_header_file_offset());
        write_bytes(out, &bound_spqr_header, sizeof(bound_spqr_header));
        seek_output(out, end);
    }

    SplitView SplitView::bind_owned(const SplitViewData &data)
    {
        return bind_owned(validate_split_view_data_once(data));
    }

    SplitView SplitView::bind_owned(const ValidatedSplitViewData &validated)
    {
        const SplitViewData &data = validated.data();
        SplitView result = bind_owned_graph_for_streaming(data.graph);
        result.owned_ = &data;
        result.require_all_superbubbles(data.graph.graph_profile);
        return result;
    }

    SplitView SplitView::bind_owned_graph_for_streaming(const SplitGraphData &graph)
    {
        SplitView result;
        result.owned_graph_ = &graph;
        auto &header = result.header_storage_;
        header.magic = magic;
        header.version = format_version;
        header.header_bytes = sizeof(SplitViewHeaderDisk);
        header.shard_index = graph.shard_index;
        header.shard_offset = graph.shard_offset;
        header.shard_size = graph.shard_size;
        header.capabilities = all_superbubbles_capabilities;
        header.semantic_version = semantic_version;
        header.graph_profile = graph.graph_profile;
        header.raw_node_count = graph.raw_node_count;
        header.raw_edge_count = graph.raw_edge_count;
        header.split_vertex_count = graph.vertex_degrees.size();
        header.arc_count = graph.arcs.size();
        header.component_count = graph.components.size();
        header.block_count = graph.blocks.size();
        return result;
    }

    SplitView SplitView::bind_shallow(const void *section_bytes, std::uint64_t section_size)
    {
        return bind_impl(section_bytes, section_size, false);
    }

    SplitView SplitView::bind_full_validate(const void *section_bytes, std::uint64_t section_size)
    {
        return bind_impl(section_bytes, section_size, true);
    }

    SplitView SplitView::bind_for_all_superbubbles(const void *section_bytes,
                                                   std::uint64_t section_size,
                                                   GraphProfile expected_profile,
                                                   bool full_validate)
    {
        SplitView result = bind_impl(section_bytes, section_size, full_validate);
        result.require_all_superbubbles(expected_profile);
        return result;
    }

    SplitView SplitView::bind_for_tree_traversal(const void *section_bytes,
                                                 std::uint64_t section_size,
                                                 GraphProfile expected_profile, bool full_validate)
    {
        SplitView result = bind_impl(section_bytes, section_size, full_validate);
        result.require_tree_traversal(expected_profile);
        return result;
    }

    SplitView SplitView::bind_impl(const void *section_bytes, std::uint64_t section_size,
                                   bool full_validate)
    {
        if (!is_little_endian())
            fail("requires a little-endian host");
        if (section_bytes == nullptr)
            fail("missing mapped bytes");
        if (section_size < sizeof(SplitViewPreambleDisk))
            fail("truncated preamble");
        const auto *base = static_cast<const std::uint8_t *>(section_bytes);
        const auto preamble =
            load_pod<SplitViewPreambleDisk>(base, section_size, 0, "truncated preamble");
        if (preamble.magic != magic || preamble.version != format_version)
        {
            fail("unsupported preamble");
        }
        if (preamble.header_offset < sizeof(SplitViewPreambleDisk) ||
            preamble.header_offset > section_size ||
            sizeof(SplitViewHeaderDisk) > section_size - preamble.header_offset)
        {
            fail("truncated header");
        }
        const auto *header_bytes = base + preamble.header_offset;
        if (reinterpret_cast<std::uintptr_t>(header_bytes) % alignof(SplitViewHeaderDisk) != 0)
        {
            fail("unaligned header");
        }
        const auto *header = reinterpret_cast<const SplitViewHeaderDisk *>(header_bytes);
        validate_header_contract(*header);
        if (header->total_bytes < sizeof(SplitViewHeaderDisk) ||
            header->total_bytes != section_size - preamble.header_offset)
        {
            fail("total size");
        }
        validate_physical_layout(*header);

        const std::uint64_t expected_split =
            checked_multiply(header->raw_node_count, 2u, "split vertex count");
        const auto count_of = [&](SplitViewArray array) -> std::uint64_t
        { return header->arrays[static_cast<std::size_t>(array)].count; };
        if (expected_split != header->split_vertex_count ||
            header->split_vertex_count > invalid_id || header->raw_edge_count > invalid_id ||
            header->arc_count > invalid_id ||
            count_of(SplitViewArray::components) != header->component_count ||
            count_of(SplitViewArray::blocks) != header->block_count)
        {
            fail("header/column counts");
        }
        if (has_all_superbubbles_capabilities(*header))
        {
            if (count_of(SplitViewArray::vertex_degrees) != header->split_vertex_count ||
                count_of(SplitViewArray::out_offsets) != header->split_vertex_count + 1u ||
                count_of(SplitViewArray::arcs) != header->arc_count ||
                count_of(SplitViewArray::block_arcs) != header->arc_count)
            {
                fail("all-superbubbles column counts");
            }
        }
        else if (has_tree_traversal_capabilities(*header))
        {
            const bool compact_arc_catalogue = block_arcs_are_authoritative(*header);
            if (count_of(SplitViewArray::vertex_degrees) != 0 ||
                count_of(SplitViewArray::out_offsets) != 0 ||
                count_of(SplitViewArray::arcs) !=
                    (compact_arc_catalogue ? 0u : header->arc_count) ||
                count_of(SplitViewArray::block_arcs) != header->arc_count)
            {
                fail("tree-traversal column counts");
            }
        }
        else
        {
            fail("unsupported capability set");
        }
        const auto &embedded_ref =
            header->arrays[static_cast<std::size_t>(SplitViewArray::embedded_spqr_view)];
        if (embedded_ref.count < sizeof(spqr_view::SpqrViewPreambleDisk))
        {
            fail("missing embedded SPQRVIEW");
        }
        spqr_view::SpqrView embedded =
            full_validate ? spqr_view::SpqrView::bind_full_validate(
                                header_bytes + embedded_ref.offset, embedded_ref.count)
                          : spqr_view::SpqrView::bind_shallow(header_bytes + embedded_ref.offset,
                                                              embedded_ref.count);
        const auto &embedded_header = embedded.header();
        if (embedded_header.version != spqr_view::format_version ||
            embedded_header.shard_index != header->shard_index ||
            embedded_header.shard_offset != header->shard_offset ||
            embedded_header.shard_size != header->shard_size ||
            embedded_header.tree_block_count != header->block_count ||
            embedded_header.flags != spqr_view::has_static_tree_flag)
        {
            fail("embedded SPQRVIEW binding/version");
        }

        const auto *block_records = reinterpret_cast<const SplitBlockRecord *>(
            header_bytes + header->arrays[static_cast<std::size_t>(SplitViewArray::blocks)].offset);
        for (std::uint64_t block = 0; block != header->block_count; ++block)
        {
            const auto &record = block_records[static_cast<std::size_t>(block)];
            const auto tree = embedded.block(block);
            if (record.spqr_block != block || tree.block() != record.spqr_block)
            {
                fail("embedded SPQRVIEW catalogue binding");
            }
        }

        SplitView result;
        result.header_bytes_ = header_bytes;
        result.header_ = header;
        result.spqr_ = embedded;
        if (full_validate)
        {
            if (has_all_superbubbles_capabilities(*header))
            {
                validate_mapped_payload(result);
            }
            else
            {
                validate_mapped_tree_payload(result);
            }
        }
        return result;
    }

    const SplitViewHeaderDisk &SplitView::header() const
    {
        if (owned_graph_ != nullptr)
            return header_storage_;
        if (header_ == nullptr)
            fail("view is not bound");
        return *header_;
    }

    MappedColumn<SplitVertexDegreeRecord> SplitView::vertex_degrees() const
    {
        return column<SplitVertexDegreeRecord>(SplitViewArray::vertex_degrees);
    }

    MappedColumn<std::uint64_t> SplitView::out_offsets() const
    {
        return column<std::uint64_t>(SplitViewArray::out_offsets);
    }

    MappedColumn<SplitArcRecord> SplitView::arcs() const
    {
        return column<SplitArcRecord>(SplitViewArray::arcs);
    }

    MappedColumn<SplitComponentRecord> SplitView::components() const
    {
        return column<SplitComponentRecord>(SplitViewArray::components);
    }

    MappedColumn<SplitBlockRecord> SplitView::blocks() const
    {
        return column<SplitBlockRecord>(SplitViewArray::blocks);
    }

    SplitBlockVertexColumn SplitView::block_vertices() const
    {
        if (owned_graph_ != nullptr)
        {
            return {owned_graph_->block_vertices.empty() ? nullptr
                                                         : owned_graph_->block_vertices.data(),
                    nullptr, static_cast<std::uint64_t>(owned_graph_->block_vertices.size())};
        }
        const auto &checked = header();
        const auto &ref = checked.arrays[static_cast<std::size_t>(SplitViewArray::block_vertices)];
        if (ref.count == 0u)
            return {};
        if (compact_block_records(checked))
        {
            return {nullptr,
                    reinterpret_cast<const CompactSplitBlockVertexRecordDisk *>(header_bytes_ +
                                                                                ref.offset),
                    ref.count};
        }
        return {reinterpret_cast<const SplitBlockVertexRecord *>(header_bytes_ + ref.offset),
                nullptr, ref.count};
    }

    SplitBlockArcColumn SplitView::block_arcs() const
    {
        if (owned_graph_ != nullptr)
        {
            return {owned_graph_->block_arcs.empty() ? nullptr : owned_graph_->block_arcs.data(),
                    nullptr, static_cast<std::uint64_t>(owned_graph_->block_arcs.size()), 0u};
        }
        const auto &checked = header();
        const auto &ref = checked.arrays[static_cast<std::size_t>(SplitViewArray::block_arcs)];
        if (ref.count == 0u)
            return {};
        if (compact_block_records(checked))
        {
            return {nullptr,
                    reinterpret_cast<const CompactSplitBlockArcRecordDisk *>(header_bytes_ +
                                                                             ref.offset),
                    ref.count, 0u};
        }
        return {reinterpret_cast<const SplitBlockArcRecord *>(header_bytes_ + ref.offset), nullptr,
                ref.count, 0u};
    }

    RawProjection SplitView::projection(std::uint32_t split_vertex) const
    {
        if (split_vertex >= header().split_vertex_count)
        {
            throw std::out_of_range("DIRSPQR split projection");
        }
        return project_split_vertex(split_vertex);
    }

    MappedColumn<SplitArcRecord> SplitView::outgoing(std::uint32_t split_vertex) const
    {
        if (split_vertex >= header().split_vertex_count)
        {
            throw std::out_of_range("DIRSPQR outgoing vertex");
        }
        const auto offsets = out_offsets();
        if (offsets.empty())
        {
            fail("outgoing() requires full DIRSPQR CSR, not tree-only DIRSPQR");
        }
        return arcs().subspan(offsets.at(split_vertex), offsets.at(split_vertex + 1u));
    }

    std::uint32_t SplitView::arc_source(std::uint32_t arc) const
    {
        if (arc >= header().arc_count)
            throw std::out_of_range("DIRSPQR arc source");
        const auto offsets = out_offsets();
        if (offsets.empty())
        {
            fail("arc_source() requires full DIRSPQR CSR, not tree-only DIRSPQR");
        }
        const auto *found = std::upper_bound(offsets.data, offsets.data + offsets.size,
                                             static_cast<std::uint64_t>(arc));
        if (found == offsets.data || found == offsets.data + offsets.size)
        {
            fail("arc source lookup");
        }
        return static_cast<std::uint32_t>((found - offsets.data) - 1);
    }

    SplitBlockView SplitView::block(std::uint64_t index) const
    {
        blocks().at(index);
        return {this, index};
    }

    const spqr_view::SpqrView &SplitView::spqr_view() const
    {
        if (!valid() || !spqr_.valid())
            fail("embedded SPQRVIEW is not bound");
        return spqr_;
    }

    void SplitView::require_all_superbubbles(GraphProfile expected_profile) const
    {
        const auto &checked = header();
        if (!supported_profile(expected_profile) || checked.graph_profile != expected_profile)
        {
            fail("all route graph profile mismatch");
        }
        if (!has_all_superbubbles_capabilities(checked))
        {
            fail("missing all-superbubbles capability");
        }
        if (owned_ != nullptr)
        {
            const std::uint64_t block_count = owned_->spqr_blocks.empty()
                                                  ? owned_->transient_compact_spqr_blocks.size()
                                                  : owned_->spqr_blocks.size();
            if (block_count != checked.block_count)
            {
                fail("owned SPQR block count");
            }
        }
        else if (owned_graph_ == nullptr &&
                 spqr_view().header().version != spqr_view::format_version)
        {
            fail("all route requires embedded SPQRVIEW v2");
        }
    }

    void SplitView::require_tree_traversal(GraphProfile expected_profile) const
    {
        const auto &checked = header();
        if (!supported_profile(expected_profile) || checked.graph_profile != expected_profile)
        {
            fail("tree traversal graph profile mismatch");
        }
        if (!has_tree_traversal_capabilities(checked))
        {
            fail("missing tree-traversal capability");
        }
        if (owned_ != nullptr)
        {
            const std::uint64_t block_count = owned_->spqr_blocks.empty()
                                                  ? owned_->transient_compact_spqr_blocks.size()
                                                  : owned_->spqr_blocks.size();
            if (block_count != checked.block_count)
            {
                fail("owned SPQR block count");
            }
        }
        else if (owned_graph_ == nullptr &&
                 spqr_view().header().version != spqr_view::format_version)
        {
            fail("tree traversal requires embedded SPQRVIEW v2");
        }
    }

    const SplitBlockRecord &SplitBlockView::record() const
    {
        if (owner_ == nullptr)
            fail("block view is not bound");
        return owner_->blocks().at(index_);
    }

    SplitBlockVertexColumn SplitBlockView::vertices() const
    {
        const auto &checked = record();
        return owner_->block_vertices().subspan(checked.vertex_begin, checked.vertex_end);
    }

    SplitBlockArcColumn SplitBlockView::arcs() const
    {
        const auto &checked = record();
        return owner_->block_arcs().subspan(checked.arc_begin, checked.arc_end);
    }

    spqr_view::SpqrBlockView SplitBlockView::spqr_block() const
    {
        const auto &checked = record();
        const auto result = owner_->spqr_view().find_block(checked.spqr_block);
        if (!result.valid())
            fail("embedded SPQR block is missing");
        return result;
    }

    const spqr_view::SpqrTreeBlockData *SplitBlockView::owned_spqr_block() const noexcept
    {
        if (owner_ == nullptr || owner_->owned_ == nullptr ||
            index_ >= owner_->owned_->spqr_blocks.size())
        {
            return nullptr;
        }
        return &owner_->owned_->spqr_blocks[static_cast<std::size_t>(index_)];
    }

    const spqr_view::CompactSpqrTree *SplitBlockView::owned_compact_spqr_block() const noexcept
    {
        if (owner_ == nullptr || owner_->owned_ == nullptr ||
            index_ >= owner_->owned_->transient_compact_spqr_blocks.size())
        {
            return nullptr;
        }
        return &owner_->owned_->transient_compact_spqr_blocks[static_cast<std::size_t>(index_)];
    }

    const MappedOuterV4Index::MappedSection *find_dir_spqr_section(const MappedOuterV4Index &index,
                                                                   std::uint64_t shard_index)
    {
        return index.find_indexed_section_for_shard(
            dir_spqr_section_type, shard_index,
            [](const MappedOuterV4Index::MappedSection &section,
               MappedOuterV4Index::ByteSpan payload, std::uint64_t &section_shard)
            {
                (void)section;
                const SplitView view = SplitView::bind_shallow(payload.data, payload.size);
                section_shard = view.header().shard_index;
                return true;
            });
    }

    SplitView bind_dir_spqr_for_shard(const MappedOuterV4Index &index, std::uint64_t shard_index,
                                      GraphProfile expected_profile, bool full_validate)
    {
        const auto &shard = index.shard(shard_index);
        const MappedOuterV4Index::MappedSection *section =
            find_dir_spqr_section(index, shard_index);
        if (section == nullptr)
            fail("missing DIRSPQR section for shard");
        const auto payload = index.section_payload(*section);
        SplitView view = SplitView::bind_for_all_superbubbles(payload.data, payload.size,
                                                              expected_profile, full_validate);
        const auto &header = view.header();
        const auto &descriptor = shard.descriptor;
        if (header.shard_index != shard_index || header.shard_offset != descriptor.offset ||
            header.shard_size != descriptor.size ||
            header.raw_node_count != descriptor.counts.nodes ||
            header.raw_edge_count != descriptor.counts.edges)
        {
            fail("outer shard binding/count mismatch");
        }
        return view;
    }

    SplitView bind_dir_spqr_tree_for_shard(const MappedOuterV4Index &index,
                                           std::uint64_t shard_index, GraphProfile expected_profile,
                                           bool full_validate)
    {
        const auto &shard = index.shard(shard_index);
        const MappedOuterV4Index::MappedSection *section =
            find_dir_spqr_section(index, shard_index);
        if (section == nullptr)
            fail("missing DIRSPQR section for shard");
        const auto payload = index.section_payload(*section);
        SplitView view = SplitView::bind_for_tree_traversal(payload.data, payload.size,
                                                            expected_profile, full_validate);
        const auto &header = view.header();
        const auto &descriptor = shard.descriptor;
        if (header.shard_index != shard_index || header.shard_offset != descriptor.offset ||
            header.shard_size != descriptor.size ||
            header.raw_node_count != descriptor.counts.nodes ||
            header.raw_edge_count != descriptor.counts.edges)
        {
            fail("outer shard binding/count mismatch");
        }
        return view;
    }

    SplitView bind_dir_spqr_for_shard(const MappedOuterV4Index &index, std::uint64_t shard_index,
                                      const topology_view::MappedTopologyView &topology,
                                      GraphProfile expected_profile, bool full_validate)
    {
        if (!topology.valid())
            fail("TOPOLOGY binding is missing");
        SplitView view =
            bind_dir_spqr_for_shard(index, shard_index, expected_profile, full_validate);
        const auto &shard = index.shard(shard_index).descriptor;
        const auto &topology_header = topology.header();
        const auto &topology_counts = topology.counts();
        const auto &header = view.header();
        if (topology_header.shard_index != shard_index ||
            topology_counts.nodes != shard.counts.nodes ||
            topology_counts.edges != shard.counts.edges ||
            header.raw_node_count != topology_header.node_count ||
            header.raw_edge_count != topology_header.edge_count ||
            (topology.physical_binding() &&
             (topology_header.shard_offset != shard.offset ||
              topology_header.shard_size != shard.size || topology.shard().offset != shard.offset ||
              topology.shard().size != shard.size)))
        {
            fail("TOPOLOGY shard projection/count mismatch");
        }
        return view;
    }

    SplitView bind_dir_spqr_tree_for_shard(const MappedOuterV4Index &index,
                                           std::uint64_t shard_index,
                                           const topology_view::MappedTopologyView &topology,
                                           GraphProfile expected_profile, bool full_validate)
    {
        if (!topology.valid())
            fail("TOPOLOGY binding is missing");
        SplitView view =
            bind_dir_spqr_tree_for_shard(index, shard_index, expected_profile, full_validate);
        const auto &shard = index.shard(shard_index).descriptor;
        const auto &topology_header = topology.header();
        const auto &topology_counts = topology.counts();
        const auto &header = view.header();
        if (topology_header.shard_index != shard_index ||
            topology_counts.nodes != shard.counts.nodes ||
            topology_counts.edges != shard.counts.edges ||
            header.raw_node_count != topology_header.node_count ||
            header.raw_edge_count != topology_header.edge_count ||
            (topology.physical_binding() &&
             (topology_header.shard_offset != shard.offset ||
              topology_header.shard_size != shard.size || topology.shard().offset != shard.offset ||
              topology.shard().size != shard.size)))
        {
            fail("TOPOLOGY shard projection/count mismatch");
        }
        return view;
    }

}

// Reads an SPQR tree straight from a mapped file without copying it.
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <stdexcept>
#include <string>

namespace spqr_partition_index::spqr_view
{
    namespace
    {

        [[noreturn]] void borrowed_fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid borrowed SPQRVIEW tree: ") + detail);
        }

        template <class T> BorrowedSpqrSpan<T> as_span(MappedColumn<T> column) noexcept
        {
            return {column.data, column.size};
        }

        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord> as_span(IndexedSpqrEdgeColumn column) noexcept
        {
            return {column.data, column.size, column.packed};
        }

        template <class T> BorrowedSpqrSpan<T> as_span(const std::vector<T> &values) noexcept
        {
            return {values.empty() ? nullptr : values.data(),
                    static_cast<std::uint64_t>(values.size())};
        }

        template <class T>
        void require_prefix(const BorrowedSpqrSpan<T> &offsets, std::uint64_t expected_size,
                            std::uint64_t payload_size, const char *detail)
        {
            if (offsets.size() != expected_size || offsets.empty() || offsets.at(0) != 0 ||
                offsets.at(expected_size - 1u) != payload_size)
            {
                borrowed_fail(detail);
            }
        }

        template <class T>
        BorrowedSpqrSpan<T> checked_slice(const BorrowedSpqrSpan<T> &values,
                                          std::uint64_t begin_index, std::uint64_t end_index,
                                          const char *detail)
        {
            if (begin_index > end_index || end_index > values.size())
                borrowed_fail(detail);
            return values.subspan(begin_index, end_index);
        }

    }

    BorrowedSpqrTree BorrowedSpqrTree::bind(const SpqrBlockView &block)
    {
        if (!block.valid() || block.empty())
            borrowed_fail("requires a non-empty block");
#ifdef __linux__
        // Optional prefetch of the first 2 MiB of each used tree column, never the whole file
        if (std::getenv("BF_SPQRI_PREFETCH_PREFIX") != nullptr && block.tree_node_count() >= 65536u)
        {
            const auto page = static_cast<std::uintptr_t>(::sysconf(_SC_PAGESIZE));
            if (page != 0u && page != static_cast<std::uintptr_t>(-1))
            {
                const auto advise = [&](const void *data, std::uint64_t bytes)
                {
                    if (!data || !bytes)
                        return;
                    const auto address = reinterpret_cast<std::uintptr_t>(data);
                    const auto base = address - address % page;
                    const auto length =
                        std::min<std::uint64_t>(bytes, 2u * 1024u * 1024u) + address - base;
                    // Just a hint. Results do not depend on it
                    (void)::madvise(reinterpret_cast<void *>(base),
                                    static_cast<std::size_t>(length), MADV_WILLNEED);
                };
                const auto narrow = [&](const auto column)
                { advise(column.data, column.size * sizeof(*column.data)); };
                narrow(block.node_types());
                narrow(block.node_parents());
                narrow(block.traversal_preorder());
                narrow(block.traversal_postorder());
                narrow(block.parent_edge());
                narrow(block.parent_twin_edge());
                narrow(block.child_offsets());
                narrow(block.children());
                narrow(block.skeleton_offsets());
                narrow(block.skeleton_node_counts());
                narrow(block.mapping_offsets());
                narrow(block.mappings());
                narrow(block.skeleton_csr_ranges());
                narrow(block.skeleton_csr_offsets());
                narrow(block.skeleton_csr_incidences());
                narrow(block.edge_to_tree_node());
                narrow(block.s_membership_offsets());
                narrow(block.s_membership_nodes());
                const auto edges = block.skeleton_edges();
                advise(edges.packed ? static_cast<const void *>(edges.packed) : edges.data,
                       edges.size * (edges.packed ? sizeof(*edges.packed) : sizeof(*edges.data)));
            }
        }
#endif
        const std::uint64_t tree_nodes = block.tree_node_count();
        if (tree_nodes > std::numeric_limits<std::uint32_t>::max())
        {
            borrowed_fail("tree node count");
        }

        BorrowedSpqrTree result;
        result.block_ = block;
        result.implicit_sp_csr_ = block.has_implicit_sp_csr();
        result.block_id_ = block.block();
        result.root_ = block.root();
        result.tree_node_count_ = static_cast<std::uint32_t>(tree_nodes);
        result.input_edge_count_ = block.input_edge_count();
        result.node_types_ = as_span(block.node_types());
        result.node_parents_ = as_span(block.node_parents());
        result.skeleton_node_counts_ = as_span(block.skeleton_node_counts());
        result.child_offsets_ = as_span(block.child_offsets());
        result.children_ = as_span(block.children());
        result.skeleton_offsets_ = as_span(block.skeleton_offsets());
        result.skeleton_edges_ = as_span(block.skeleton_edges());
        result.mapping_offsets_ = as_span(block.mapping_offsets());
        result.mappings_ = as_span(block.mappings());
        result.skeleton_csr_ranges_ = as_span(block.skeleton_csr_ranges());
        result.skeleton_csr_offsets_ = as_span(block.skeleton_csr_offsets());
        result.skeleton_csr_incidences_ = as_span(block.skeleton_csr_incidences());
        result.edge_to_tree_node_ = as_span(block.edge_to_tree_node());
        result.traversal_preorder_ = as_span(block.traversal_preorder());
        result.traversal_postorder_ = as_span(block.traversal_postorder());
        result.transient_parent_edge_ = as_span(block.parent_edge());
        result.transient_parent_twin_edge_ = as_span(block.parent_twin_edge());
        result.s_membership_offsets_ = as_span(block.s_membership_offsets());
        result.s_membership_nodes_ = as_span(block.s_membership_nodes());
        result.microtree_slots_ = as_span(block.microtree_slots());
        result.microtree_roots_ = as_span(block.microtree_roots());
        result.microtree_preorder_ = as_span(block.microtree_preorder());
        result.microtree_postorder_ = as_span(block.microtree_postorder());
        result.validate_binding();
        return result;
    }

    BorrowedSpqrTree BorrowedSpqrTree::bind_owned(const SpqrTreeBlockData &block)
    {
        if (block.node_types.size() > std::numeric_limits<std::uint32_t>::max())
        {
            borrowed_fail("tree node count");
        }

        BorrowedSpqrTree result;
        result.block_id_ = block.block;
        result.implicit_sp_csr_ = block.implicit_sp_csr;
        result.root_ = block.root;
        result.tree_node_count_ = static_cast<std::uint32_t>(block.node_types.size());
        result.input_edge_count_ = block.input_edge_count;
        result.node_types_ = as_span(block.node_types);
        result.node_parents_ = as_span(block.node_parents);
        result.skeleton_node_counts_ = as_span(block.skeleton_node_counts);
        result.child_offsets_ = as_span(block.child_offsets);
        result.children_ = as_span(block.children);
        result.skeleton_offsets_ = as_span(block.skeleton_offsets);
        result.skeleton_edges_ = as_span(block.skeleton_edges);
        result.mapping_offsets_ = as_span(block.mapping_offsets);
        result.mappings_ = as_span(block.mappings);
        result.skeleton_csr_ranges_ = as_span(block.skeleton_csr_ranges);
        result.skeleton_csr_offsets_ = as_span(block.skeleton_csr_offsets);
        result.skeleton_csr_incidences_ = as_span(block.skeleton_csr_incidences);
        result.edge_to_tree_node_ = as_span(block.edge_to_tree_node);
        result.traversal_preorder_ = as_span(block.traversal_preorder);
        result.traversal_postorder_ = as_span(block.traversal_postorder);
        result.transient_parent_edge_ = as_span(block.transient_parent_edge);
        result.transient_parent_twin_edge_ = as_span(block.transient_parent_twin_edge);
        result.s_membership_offsets_ = as_span(block.s_membership_offsets);
        result.s_membership_nodes_ = as_span(block.s_membership_nodes);
        result.microtree_slots_ = as_span(block.microtree_slots);
        result.microtree_roots_ = as_span(block.microtree_roots);
        result.microtree_preorder_ = as_span(block.microtree_preorder);
        result.microtree_postorder_ = as_span(block.microtree_postorder);
        result.validate_binding();
        return result;
    }

    BorrowedSpqrTree BorrowedSpqrTree::bind_compact(const CompactSpqrTree &tree)
    {
        if (!tree.valid())
            borrowed_fail("requires a valid compact tree");
        tree.prepare_readers();
        const auto columns = tree.traversal_columns();
        if (columns.node_count == 0u || columns.root >= columns.node_count ||
            columns.parents == nullptr || columns.child_offsets == nullptr ||
            columns.child_offsets_len != columns.node_count + 1u ||
            (columns.children_len != 0u && columns.children == nullptr))
        {
            borrowed_fail("compact traversal columns");
        }

        BorrowedSpqrTree result;
        result.compact_tree_ = &tree;
        result.block_id_ = tree.block();
        result.root_ = tree.root();
        result.tree_node_count_ = tree.tree_node_count();
        result.input_edge_count_ = tree.input_edge_count();
        result.node_parents_ = {columns.parents, columns.node_count};
        result.child_offsets_ = {columns.child_offsets, columns.child_offsets_len};
        result.children_ = {columns.children, columns.children_len};
        result.transient_parent_edge_ = tree.parent_edges();
        result.transient_parent_twin_edge_ = tree.parent_twin_edges();
        result.real_edge_s_memberships_ = tree.real_edge_s_memberships();
        if (result.node_parents_.at(result.root_) != invalid_id ||
            result.child_offsets_.at(0u) != 0u ||
            result.child_offsets_.at(result.tree_node_count_) != result.children_.size())
        {
            borrowed_fail("compact traversal root/prefix");
        }
        return result;
    }

    BorrowedSpqrTree BorrowedSpqrTree::private_reader() const
    {
        if (!compact_tree_ || shared_sequential_reader_)
            return *this;
        auto owner = std::make_shared<CompactSpqrTree>(compact_tree_->make_reader());
        auto result = bind_compact(*owner);
        result.compact_reader_owner_ = std::move(owner);
        return result;
    }

    BorrowedSpqrTree BorrowedSpqrTree::shared_sequential_reader() const
    {
        auto result = *this;
        result.shared_sequential_reader_ = true;
        return result;
    }

    void BorrowedSpqrTree::validate_binding()
    {
        if (!microtree_slots_.empty())
        {
            if (microtree_slots_.size() != tree_node_count_ ||
                microtree_roots_.size() != tree_node_count_ || microtree_preorder_.empty() ||
                microtree_preorder_.size() >= tree_node_count_ ||
                microtree_postorder_.size() != microtree_preorder_.size())
                borrowed_fail("microtree binding shape");
        }
        else if (!microtree_roots_.empty() || !microtree_preorder_.empty() ||
                 !microtree_postorder_.empty())
        {
            borrowed_fail("microtree binding partial columns");
        }
        const std::uint64_t tree_nodes = tree_node_count_;
        if (block_id_ == invalid_id || tree_nodes == 0 || root_ == invalid_id ||
            root_ >= tree_nodes)
        {
            borrowed_fail("tree identity");
        }

        const std::uint64_t prefix_count = tree_nodes + 1u;
        if (node_types_.size() != tree_nodes || node_parents_.size() != tree_nodes ||
            skeleton_node_counts_.size() != tree_nodes ||
            edge_to_tree_node_.size() != input_edge_count_)
        {
            borrowed_fail("tree column width");
        }
        require_prefix(child_offsets_, prefix_count, children_.size(), "child offsets");
        require_prefix(skeleton_offsets_, prefix_count, skeleton_edges_.size(), "skeleton offsets");
        require_prefix(mapping_offsets_, prefix_count, mappings_.size(), "mapping offsets");
        require_prefix(skeleton_csr_ranges_, prefix_count, skeleton_csr_offsets_.size(),
                       "skeleton CSR ranges");
        if ((!implicit_sp_csr_ || !skeleton_csr_offsets_.empty()) &&
            (skeleton_csr_offsets_.empty() || skeleton_csr_offsets_.at(0) != 0 ||
             skeleton_csr_offsets_.at(skeleton_csr_offsets_.size() - 1u) !=
                 skeleton_csr_incidences_.size()))
        {
            borrowed_fail("skeleton CSR offsets");
        }
        if (skeleton_csr_offsets_.empty() && !skeleton_csr_incidences_.empty())
            borrowed_fail("skeleton CSR incidences without offsets");
        if (node_parents_.at(root_) != invalid_id)
        {
            borrowed_fail("tree root parent");
        }
        if (!s_membership_offsets_.empty())
        {
            if (s_membership_offsets_.at(0u) != 0u ||
                s_membership_offsets_.at(s_membership_offsets_.size() - 1u) !=
                    s_membership_nodes_.size())
                borrowed_fail("S membership prefix");
        }
        else if (!s_membership_nodes_.empty())
        {
            borrowed_fail("S memberships without prefix");
        }
        if ((!transient_parent_edge_.empty() || !transient_parent_twin_edge_.empty()) &&
            (transient_parent_edge_.size() != tree_nodes ||
             transient_parent_twin_edge_.size() != tree_nodes ||
             transient_parent_edge_.at(root_) != invalid_id ||
             transient_parent_twin_edge_.at(root_) != invalid_id))
        {
            borrowed_fail("transient parent-edge width/root");
        }
    }

    bool BorrowedSpqrTree::valid() const noexcept
    {
        return block_id_ != invalid_id && tree_node_count_ != 0;
    }

    std::uint32_t BorrowedSpqrTree::block() const noexcept
    {
        return block_id_;
    }

    void BorrowedSpqrTree::require_tree_node(std::uint32_t tree_node) const
    {
        if (!valid() || tree_node >= tree_node_count_)
            borrowed_fail("tree node index");
    }

    std::uint8_t BorrowedSpqrTree::node_type(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        return compact_tree_ != nullptr ? compact_tree_->node_type(tree_node)
                                        : node_types_.at(tree_node);
    }

    std::uint32_t BorrowedSpqrTree::raw_parent(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        const std::uint32_t parent = node_parents_.at(tree_node);
        if (parent != invalid_id && parent >= tree_node_count_)
            borrowed_fail("tree parent");
        return parent;
    }

    std::uint32_t BorrowedSpqrTree::dp_parent(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        if (tree_node == root_)
            return root_;
        const std::uint32_t parent = raw_parent(tree_node);
        if (parent == invalid_id)
            borrowed_fail("non-root parent");
        return parent;
    }

    BorrowedSpqrSpan<std::uint32_t> BorrowedSpqrTree::children(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        return checked_slice(children_, child_offsets_.at(tree_node),
                             child_offsets_.at(static_cast<std::uint64_t>(tree_node) + 1u),
                             "child range");
    }

    std::uint32_t BorrowedSpqrTree::transient_parent_edge(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        if (!has_transient_parent_edges())
            borrowed_fail("transient parent edges unavailable");
        return transient_parent_edge_.at(tree_node);
    }

    std::uint32_t BorrowedSpqrTree::transient_parent_twin_edge(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        if (!has_transient_parent_edges())
            borrowed_fail("transient parent edges unavailable");
        return transient_parent_twin_edge_.at(tree_node);
    }

    BorrowedSpqrSpan<std::uint32_t>
    BorrowedSpqrTree::s_memberships(std::uint32_t block_vertex) const
    {
        if (!has_s_memberships())
            borrowed_fail("S memberships unavailable");
        if (static_cast<std::uint64_t>(block_vertex) + 1u >= s_membership_offsets_.size())
            return {};
        return checked_slice(
            s_membership_nodes_, s_membership_offsets_.at(block_vertex),
            s_membership_offsets_.at(static_cast<std::uint64_t>(block_vertex) + 1u),
            "S membership range");
    }

    BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>
    BorrowedSpqrTree::skeleton_edges_for(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        return checked_slice(skeleton_edges_, skeleton_offsets_.at(tree_node),
                             skeleton_offsets_.at(static_cast<std::uint64_t>(tree_node) + 1u),
                             "skeleton edge range");
    }

    BorrowedSpqrSpan<std::uint32_t> BorrowedSpqrTree::mapping_for(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        return checked_slice(mappings_, mapping_offsets_.at(tree_node),
                             mapping_offsets_.at(static_cast<std::uint64_t>(tree_node) + 1u),
                             "mapping range");
    }

    bool BorrowedSpqrTree::leaf_triangle(std::uint32_t tree_node,
                                         std::array<std::uint32_t, 7> &recipe) const
    {
        require_tree_node(tree_node);
        return compact_tree_ && compact_tree_->leaf_triangle(tree_node, recipe);
    }

    std::array<std::uint32_t, 2> BorrowedSpqrTree::parallel_poles(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        if (node_type(tree_node) != 1u)
            borrowed_fail("parallel poles require P node");
        if (compact_tree_)
            return compact_tree_->parallel_poles(tree_node);
        const auto mapping = mapping_for(tree_node);
        if (mapping.size() != 2u)
            borrowed_fail("parallel mapping requires two poles");
        // Keep the same pole order as trees built in memory or read from the index
        return {{mapping.at(0u), mapping.at(1u)}};
    }

    BorrowedSpqrSkeleton BorrowedSpqrTree::skeleton(std::uint32_t tree_node) const
    {
        require_tree_node(tree_node);
        if (compact_tree_ != nullptr)
        {
            return compact_tree_->borrowed_skeleton(tree_node);
        }

        const std::uint32_t node_count = skeleton_node_counts_.at(tree_node);
        const auto mapping = mapping_for(tree_node);
        if (mapping.size() != node_count)
            borrowed_fail("mapping node count");

        const std::uint64_t csr_begin = skeleton_csr_ranges_.at(tree_node);
        const std::uint64_t csr_end =
            skeleton_csr_ranges_.at(static_cast<std::uint64_t>(tree_node) + 1u);
        if (implicit_sp_csr_ && node_type(tree_node) <= 1u)
        {
            const auto kind = node_type(tree_node);
            const auto edges = skeleton_edges_for(tree_node);
            if (csr_end != csr_begin || (kind == 0u ? node_count < 2u || edges.size() != node_count
                                                    : node_count != 2u || edges.size() == 0u))
                borrowed_fail("implicit SP skeleton shape");
            BorrowedSpqrSkeleton result{
                tree_node, node_count,        edges,           mapping,         {},
                {},        skeleton_offsets_, skeleton_edges_, tree_node_count_};
            result.implicit_kind_ = kind + 1u;
            return result;
        }
        if (csr_end < csr_begin ||
            csr_end - csr_begin != static_cast<std::uint64_t>(node_count) + 1u)
        {
            borrowed_fail("skeleton CSR node range");
        }

        return {
            tree_node,
            node_count,
            skeleton_edges_for(tree_node),
            mapping,
            checked_slice(skeleton_csr_offsets_, csr_begin, csr_end, "skeleton CSR offset range"),
            skeleton_csr_incidences_,
            skeleton_offsets_,
            skeleton_edges_,
            tree_node_count_};
    }

    BorrowedSpqrTree::TreeArc BorrowedSpqrTree::arc_between(std::uint32_t first,
                                                            std::uint32_t second) const
    {
        require_tree_node(first);
        require_tree_node(second);

        if (raw_parent(first) == second)
            return {second, first};
        if (raw_parent(second) == first)
            return {first, second};
        return {};
    }

    BorrowedSpqrTree::TreeArc
    BorrowedSpqrTree::arc_for_virtual(std::uint32_t tree_node,
                                      std::uint32_t local_skeleton_edge) const
    {
        const BorrowedSpqrSkeleton::VirtualTwin twin =
            skeleton(tree_node).virtual_twin(local_skeleton_edge);
        const TreeArc arc = arc_between(tree_node, twin.tree_node);
        if (!arc.valid())
            borrowed_fail("virtual twin tree arc");
        return arc;
    }

    std::uint32_t BorrowedSpqrTree::edge_owner(std::uint64_t input_edge) const
    {
        if (!valid() || input_edge >= input_edge_count_)
            borrowed_fail("input edge index");
        if (compact_tree_ != nullptr)
        {
            return compact_tree_->edge_owner(static_cast<std::uint32_t>(input_edge));
        }
        const std::uint32_t owner = edge_to_tree_node_.at(input_edge);
        if (owner != invalid_id && owner >= tree_node_count_)
            borrowed_fail("input edge owner");
        return owner;
    }

    std::uint32_t BorrowedSpqrSkeleton::original(std::uint32_t local_node) const
    {
        if (!valid() || local_node >= node_count_)
            borrowed_fail("skeleton node index");
        return mapping().at(local_node);
    }

    void BorrowedSpqrSkeleton::fail_unbound()
    {
        borrowed_fail("unbound skeleton");
    }

    BorrowedSpqrSkeleton::VirtualTwin BorrowedSpqrSkeleton::twin(std::uint32_t local_edge) const
    {
        const SpqrSkeletonEdgeRecord &current = edge(local_edge);
        if (current.real_edge != invalid_id)
            borrowed_fail("real edge has no virtual twin");
        if (current.twin_tree_node == invalid_id || current.twin_tree_node >= tree_node_count_ ||
            current.twin_edge_index == invalid_id)
        {
            borrowed_fail("virtual twin");
        }

        if (twin_reciprocity_prevalidated_)
        {
            return {current.twin_tree_node, current.twin_edge_index};
        }

        const std::uint64_t twin_begin = skeleton_offsets_.at(current.twin_tree_node);
        const std::uint64_t twin_end =
            skeleton_offsets_.at(static_cast<std::uint64_t>(current.twin_tree_node) + 1u);
        if (twin_end < twin_begin || current.twin_edge_index >= twin_end - twin_begin)
        {
            borrowed_fail("virtual twin edge index");
        }

        const SpqrSkeletonEdgeRecord &reciprocal =
            all_skeleton_edges_.at(twin_begin + current.twin_edge_index);
        if (reciprocal.real_edge != invalid_id || reciprocal.twin_tree_node != tree_node_ ||
            reciprocal.twin_edge_index != local_edge)
        {
            borrowed_fail("virtual twin reciprocity");
        }

        return {current.twin_tree_node, current.twin_edge_index};
    }

    SpqrIncidenceView BorrowedSpqrSkeleton::incidences(std::uint32_t local_node) const
    {
        if (!valid() || local_node >= node_count_)
            borrowed_fail("skeleton node index");
        if (implicit_kind_ == 5u)
            return local_.native_csr->incidences(local_node);
        if (implicit_kind_ == 2u || small_parallel())
            return SpqrIncidenceView::parallel(edge_count());
        if (has_cyclic_order())
        {
            const auto prev = local_node == 0u ? node_count_ - 1u : local_node - 1u;
            // Same as the sorted CSR, including the start edge at vertex 0
            return SpqrIncidenceView::cycle(std::min(prev, local_node), std::max(prev, local_node));
        }
        return checked_slice(local_.csr.incidences, local_.csr.offsets.at(local_node),
                             local_.csr.offsets.at(static_cast<std::uint64_t>(local_node) + 1u),
                             "skeleton CSR incidence range");
    }

    void NativeRigidCsr::build() const
    {
        if (!reader_ || !nodes_ || std::uint64_t(edges_) * 2u > UINT32_MAX)
            borrowed_fail("native rigid CSR exceeds u32");
        const auto edges = BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>::native_rigid(reader_, edges_);
        std::vector<std::uint32_t> offsets(std::size_t(nodes_) + 1u, 0u);
        for (std::uint32_t i = 0; i < edges_; ++i)
        {
            const auto edge = edges.at(i);
            if (edge.source >= nodes_ || edge.target >= nodes_)
                borrowed_fail("native rigid endpoint outside mapping");
            ++offsets[std::size_t(edge.source) + 1u];
            ++offsets[std::size_t(edge.target) + 1u];
        }
        for (std::size_t i = 1; i < offsets.size(); ++i)
            offsets[i] += offsets[i - 1u];
        std::vector<std::uint32_t> incidences(offsets.back());
        std::vector<std::uint32_t> cursor(offsets.begin(), offsets.end() - 1u);
        for (std::uint32_t i = 0; i < edges_; ++i)
        {
            const auto edge = edges.at(i);
            incidences[cursor[edge.source]++] = i;
            incidences[cursor[edge.target]++] = i;
        }
        offsets_.swap(offsets);
        incidences_.swap(incidences);
        if (edges_ >= (1u << 20u))
            bfcore::profile_query_memory("native_rigid_csr_materialized_on_demand", nodes_, edges_);
    }

    SpqrIncidenceView NativeRigidCsr::incidences(std::uint32_t local_node) const
    {
        if (local_node >= nodes_)
            borrowed_fail("native rigid CSR vertex index");
        std::call_once(once_, [this] { build(); });
        return BorrowedSpqrSpan<std::uint32_t>(incidences_.data() + offsets_[local_node],
                                               offsets_[std::size_t(local_node) + 1u] -
                                                   offsets_[local_node]);
    }

    // Reads an SPQR tree stored in a small form, with series parallel parts packed,
    // and rebuilds one skeleton at a time.
    namespace
    {

        [[noreturn]] void compact_fail(const char *message)
        {
            throw std::runtime_error(message);
        }

        void require_pointer(const void *pointer, std::uint32_t length, const char *message)
        {
            if (length != 0u && pointer == nullptr)
                compact_fail(message);
        }

    }

    std::uint32_t CompactSpqrSkeleton::original(std::uint32_t local_node) const
    {
        return mapping().at(local_node);
    }

    const SpCompressLogicalSkeletonEdge &CompactSpqrSkeleton::edge(std::uint32_t local_edge) const
    {
        return edges().at(local_edge);
    }

    bool CompactSpqrSkeleton::is_virtual(std::uint32_t local_edge) const
    {
        return edge(local_edge).neighbor_tree_node != invalid_id;
    }

    std::uint32_t CompactSpqrSkeleton::real_edge(std::uint32_t local_edge) const
    {
        return edge(local_edge).real_edge;
    }

    CompactSpqrSkeleton::VirtualTwin CompactSpqrSkeleton::twin(std::uint32_t local_edge) const
    {
        const auto &value = edge(local_edge);
        if (value.neighbor_tree_node == invalid_id)
            return {};
        if (value.neighbor_edge_index == invalid_id)
        {
            compact_fail("compact SPQR virtual twin edge index missing");
        }
        return {value.neighbor_tree_node, value.neighbor_edge_index};
    }

    void CompactSpqrTree::PlanDeleter::operator()(SpCompressLogicalPlan *plan) const noexcept
    {
        if (plan != nullptr)
            sp_compress_logical_plan_free(plan);
    }

    void CompactSpqrTree::ReaderDeleter::operator()(SpCompressLogicalReader *reader) const noexcept
    {
        if (reader != nullptr)
            sp_compress_logical_reader_free_ffi(reader);
    }

    void CompactSpqrTree::BorrowedStorage::NativeRigidDeleter::operator()(
        SpCompressNativeRigidReader *reader) const noexcept
    {
        if (reader)
            sp_compress_native_rigid_reader_free_ffi(reader);
    }

    std::vector<std::uint32_t> CompactSpqrTree::native_macro_p_owners() const
    {
        const auto n = native_macro_view_.tree.macros_len;
        if (!valid() || n > std::numeric_limits<std::uint32_t>::max())
            compact_fail("native macro owner domain");
        std::vector<std::uint32_t> result(n);
        if (!sp_compress_logical_macro_p_owners_ffi(plan_.get(), result.data(), result.size()))
            compact_fail("native macro P ownership");
        return result;
    }

    CompactSpqrTree CompactSpqrTree::bind_snapshot(std::uint32_t block_id,
                                                   std::uint32_t input_edge_count,
                                                   const SpCompressSnapshotView &snapshot)
    {
        CompactSpqrTree result;
        result.core_cache_ = std::make_shared<SharedCoreCache>();
        result.block_id_ = block_id;
        result.input_edge_count_ = input_edge_count;
        result.plan_ =
            PlanPtr(sp_compress_logical_plan_from_snapshot_ffi(&snapshot), PlanDeleter{});
        if (!result.plan_)
        {
            compact_fail("cannot construct compact SPQR plan from reduction snapshot");
        }
        result.view_ = sp_compress_logical_plan_get_view(result.plan_.get());
        result.validate_binding();
        return result;
    }

    CompactSpqrTree CompactSpqrTree::bind_handle(std::uint32_t block_id,
                                                 std::uint32_t input_edge_count,
                                                 SpCompressHandle *handle)
    {
        CompactSpqrTree result;
        result.core_cache_ = std::make_shared<SharedCoreCache>();
        result.block_id_ = block_id;
        result.input_edge_count_ = input_edge_count;
        result.plan_ =
            PlanPtr(sp_compress_handle_into_packed_wide_logical_plan_ffi(handle), PlanDeleter{});
        if (!result.plan_)
        {
            compact_fail("cannot construct compact SPQR plan from reduction handle");
        }
        result.view_ = sp_compress_logical_plan_get_view(result.plan_.get());
        if (!sp_compress_logical_plan_native_macro_view_ffi(result.plan_.get(),
                                                            &result.native_macro_view_))
            compact_fail("cannot bind native macro columns");
        if (result.native_macro_view_.packed == 2 && input_edge_count >= 10000u &&
            std::getenv("BF_PROFILE_QUERY_MEMORY"))
        {
            const auto &tree = result.native_macro_view_.tree;
            const auto before =
                32u * tree.macros_len + 8u * tree.children_len + 16u * tree.core_edges_len;
            const auto tags =
                4u * ((tree.children_len + 31u) / 32u + (tree.core_edges_len + 31u) / 32u);
            const auto after =
                20u * tree.macros_len + 4u * tree.children_len + 12u * tree.core_edges_len + tags;
            std::fprintf(
                stderr,
                "[query-memory-column] name=wide_macro_storage encoding=2 macros=%llu children=%llu core_edges=%llu before_bytes=%llu after_bytes=%llu\n",
                static_cast<unsigned long long>(tree.macros_len),
                static_cast<unsigned long long>(tree.children_len),
                static_cast<unsigned long long>(tree.core_edges_len),
                static_cast<unsigned long long>(before), static_cast<unsigned long long>(after));
        }
        result.validate_binding();
        return result;
    }

    CompactSpqrTree CompactSpqrTree::bind_plan(std::uint32_t block_id,
                                               std::uint32_t input_edge_count,
                                               SpCompressLogicalPlan *plan)
    {
        CompactSpqrTree result;
        result.core_cache_ = std::make_shared<SharedCoreCache>();
        result.block_id_ = block_id;
        result.input_edge_count_ = input_edge_count;
        result.plan_ = PlanPtr(plan, PlanDeleter{});
        if (!result.plan_)
        {
            compact_fail("cannot bind transient compact SPQR logical plan");
        }
        result.view_ = sp_compress_logical_plan_get_view(result.plan_.get());
        if (!sp_compress_logical_plan_native_macro_view_ffi(result.plan_.get(),
                                                            &result.native_macro_view_))
            compact_fail("cannot bind native macro columns");
        result.validate_binding();
        return result;
    }

    CompactSpqrTree CompactSpqrTree::bind_owned(std::uint32_t block_id,
                                                const SpqrTreeBlockData &block)
    {
        return bind_owned(block_id, block, SpReductionInputCatalogView{});
    }

    CompactSpqrTree CompactSpqrTree::bind_owned(std::uint32_t block_id,
                                                const SpqrTreeBlockData &block,
                                                const SpReductionInputCatalogView &input_catalog)
    {
        MappedSpReductionSnapshot bound;
        std::string error;
        if (!bind_owned_sp_reduction_snapshot(block, input_catalog, bound, &error, false))
        {
            throw std::runtime_error("cannot bind owned SP-reduction snapshot: " + error);
        }
        return bind_snapshot(block_id, block.input_edge_count, bound.snapshot);
    }

    CompactSpqrTree CompactSpqrTree::bind_mapped(const SpqrBlockView &block)
    {
        return bind_mapped(block, SpReductionInputCatalogView{});
    }

    CompactSpqrTree CompactSpqrTree::bind_mapped(const SpqrBlockView &block,
                                                 const SpReductionInputCatalogView &input_catalog)
    {
        MappedSpReductionSnapshot bound;
        std::string error;
        if (!bind_mapped_sp_reduction_snapshot(block, input_catalog, bound, &error, false))
        {
            throw std::runtime_error("cannot bind mapped SP-reduction snapshot: " + error);
        }
        const std::uint64_t input_edge_count = block.input_edge_count();
        if (input_edge_count >
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
        {
            compact_fail("compact SPQR input-edge count exceeds u32");
        }
        return bind_snapshot(block.block(), static_cast<std::uint32_t>(input_edge_count),
                             bound.snapshot);
    }

    bool CompactSpqrTree::valid() const noexcept
    {
        return plan_ != nullptr && block_id_ != invalid_id && input_edge_count_ != 0u &&
               view_.root != invalid_id && view_.node_count != 0u;
    }

    void CompactSpqrTree::validate_binding() const
    {
        if (block_id_ == invalid_id || plan_ == nullptr || view_.root == invalid_id ||
            view_.node_count == 0u || view_.root >= view_.node_count || input_edge_count_ == 0u)
        {
            compact_fail("invalid compact SPQR logical plan");
        }
        if (view_.node_types_len != view_.node_count ||
            view_.node_parents_len != view_.node_count ||
            static_cast<std::uint64_t>(view_.child_offsets_len) !=
                static_cast<std::uint64_t>(view_.node_count) + 1u)
        {
            compact_fail("invalid compact SPQR traversal column widths");
        }
        require_pointer(view_.node_types_ptr, view_.node_types_len,
                        "missing compact SPQR node types");
        require_pointer(view_.node_parents_ptr, view_.node_parents_len,
                        "missing compact SPQR parents");
        require_pointer(view_.child_offsets_ptr, view_.child_offsets_len,
                        "missing compact SPQR child offsets");
        require_pointer(view_.children_ptr, view_.children_len, "missing compact SPQR children");
        if (static_cast<std::uint64_t>(view_.children_len) + 1u != view_.node_count)
        {
            compact_fail("compact SPQR logical plan is not a tree");
        }
        if (view_.node_parents_ptr[view_.root] != invalid_id || view_.child_offsets_ptr[0] != 0u ||
            view_.child_offsets_ptr[view_.node_count] != view_.children_len)
        {
            compact_fail("compact SPQR root or child prefix is invalid");
        }

        std::vector<std::uint8_t> seen_child(view_.node_count, 0u);
        for (std::uint32_t node = 0; node != view_.node_count; ++node)
        {
            if (view_.node_types_ptr[node] > 2u)
            {
                compact_fail("compact SPQR node type is invalid");
            }
            const std::uint32_t parent = view_.node_parents_ptr[node];
            if (node != view_.root &&
                (parent == invalid_id || parent >= view_.node_count || parent == node))
            {
                compact_fail("compact SPQR parent is invalid");
            }
            const std::uint32_t begin = view_.child_offsets_ptr[node];
            const std::uint32_t end = view_.child_offsets_ptr[node + 1u];
            if (begin > end || end > view_.children_len)
            {
                compact_fail("compact SPQR child range is invalid");
            }
            for (std::uint32_t at = begin; at != end; ++at)
            {
                const std::uint32_t child = view_.children_ptr[at];
                if (child >= view_.node_count || child == view_.root || child == node ||
                    view_.node_parents_ptr[child] != node || seen_child[child] != 0u)
                {
                    compact_fail("compact SPQR child binding is invalid");
                }
                seen_child[child] = 1u;
            }
        }
        for (std::uint32_t node = 0; node != view_.node_count; ++node)
        {
            if ((node == view_.root && seen_child[node] != 0u) ||
                (node != view_.root && seen_child[node] != 1u))
            {
                compact_fail("compact SPQR child coverage is invalid");
            }
        }

        std::vector<std::uint8_t> reachable(view_.node_count, 0u);
        std::vector<std::uint32_t> stack{view_.root};
        std::uint32_t reached = 0u;
        while (!stack.empty())
        {
            const std::uint32_t node = stack.back();
            stack.pop_back();
            if (reachable[node] != 0u)
            {
                compact_fail("compact SPQR traversal contains a cycle");
            }
            reachable[node] = 1u;
            ++reached;
            const std::uint32_t begin = view_.child_offsets_ptr[node];
            const std::uint32_t end = view_.child_offsets_ptr[node + 1u];
            for (std::uint32_t at = begin; at != end; ++at)
            {
                stack.push_back(view_.children_ptr[at]);
            }
        }
        if (reached != view_.node_count)
        {
            compact_fail("compact SPQR traversal is disconnected");
        }
    }

    std::uint8_t CompactSpqrTree::node_type(std::uint32_t tree_node) const
    {
        if (tree_node >= view_.node_count)
        {
            throw std::out_of_range("compact SPQR tree-node index");
        }
        return view_.node_types_ptr[tree_node];
    }

    haplobubble::spqr_topology::SpqrTraversalColumns CompactSpqrTree::traversal_columns() const
    {
        // Checked once at bind, and readers share it, so no O(T) rescan per worker
        if (!valid())
            compact_fail("unbound compact traversal");
        return {block_id_,
                view_.root,
                view_.node_count,
                view_.node_parents_ptr,
                view_.child_offsets_ptr,
                view_.child_offsets_len,
                view_.children_ptr,
                view_.children_len};
    }

    CompactSpqrSkeleton CompactSpqrTree::skeleton(std::uint32_t tree_node) const
    {
        if (tree_node >= view_.node_count)
        {
            throw std::out_of_range("compact SPQR tree-node index");
        }
        if (cached_skeleton_node_ != tree_node)
        {
            cached_skeleton_ =
                reader_ ? sp_compress_logical_reader_materialize_skeleton_ffi(
                              plan_.get(), reader_.get(), tree_node)
                        : sp_compress_logical_plan_materialize_skeleton_ffi(plan_.get(), tree_node);
            cached_skeleton_node_ = tree_node;
        }
        const SpCompressLogicalSkeletonView skeleton = cached_skeleton_;
        if (skeleton.node_count == 0u || skeleton.mapping_len != skeleton.node_count ||
            (skeleton.mapping_len != 0u && skeleton.mapping_ptr == nullptr) ||
            (skeleton.edges_len != 0u && skeleton.edges_ptr == nullptr))
        {
            cached_skeleton_node_ = invalid_id;
            compact_fail("cannot materialize compact SPQR skeleton");
        }
        return {tree_node, skeleton};
    }

    void CompactSpqrTree::prepare_readers() const
    {
        if (reader_)
            return;
        if (!valid() || !sp_compress_logical_plan_prepare_readers_ffi(plan_.get()))
        {
            compact_fail("cannot prepare immutable compact SPQR readers");
        }
        reader_.reset(sp_compress_logical_reader_create_ffi());
        if (!reader_)
            compact_fail("cannot allocate compact SPQR reader");
        // Reads here use their own scratch. The shared tree data never changes once built
        cached_skeleton_node_ = invalid_id;
        cached_skeleton_ = {};
    }

    std::uint64_t CompactSpqrTree::release_core_owner_index_for_consuming_query()
    {
        if (!valid() || reader_ || plan_.use_count() != 1 || cached_skeleton_node_ != invalid_id ||
            native_macro_view_.packed == 1 || !native_macro_view_.core_spqr)
            return 0;
        const auto nodes = native_macro_view_.tree.core_nodes_len;
        const auto edges = native_macro_view_.tree.core_edges_len;
        if (edges >= (1u << 20u))
            bfcore::profile_query_memory("native_core_owner_index_before_release", nodes, edges);
        const auto bytes = sp_compress_logical_plan_release_core_owner_index_ffi(plan_.get());
        // Rust rebuilt the compressed tree, so refresh every pointer taken from it
        view_ = sp_compress_logical_plan_get_view(plan_.get());
        if (!sp_compress_logical_plan_native_macro_view_ffi(plan_.get(), &native_macro_view_))
            compact_fail("cannot refresh consuming-query native macro columns");
        if (bytes && edges >= (1u << 20u))
            bfcore::profile_query_memory("native_core_owner_index_released", nodes,
                                         bytes / sizeof(std::uint32_t));
        return bytes;
    }

    std::uint64_t
    CompactSpqrTree::borrow_input_endpoints_for_consuming_query(const std::uint32_t *rows,
                                                                std::uint64_t pairs)
    {
        if (!valid() || reader_ || plan_.use_count() != 1 || cached_skeleton_node_ != invalid_id ||
            rows == nullptr || pairs != input_edge_count_)
            return 0;
        const auto bytes =
            sp_compress_logical_plan_borrow_input_endpoints_ffi(plan_.get(), rows, pairs);
        if (!bytes)
            return 0;
        // The Rust code changed the tree data, so refresh every pointer into it
        view_ = sp_compress_logical_plan_get_view(plan_.get());
        if (!sp_compress_logical_plan_native_macro_view_ffi(plan_.get(), &native_macro_view_))
            compact_fail("cannot refresh borrowed-endpoint native macro columns");
        if (native_macro_view_.tree.input_endpoints_ptr != rows ||
            native_macro_view_.tree.input_endpoints_len != 2u * pairs)
            compact_fail("borrowed plan endpoints not exported");
        return bytes;
    }

    std::uint64_t CompactSpqrTree::retained_heap_bytes() const
    {
        std::uint64_t bytes = sizeof(CompactSpqrTree);
        if (plan_)
            bytes += sp_compress_logical_plan_heap_bytes(plan_.get());
        if (core_cache_)
            bytes += sizeof(SharedCoreCache);
        return bytes;
    }

    CompactSpqrTree CompactSpqrTree::make_reader() const
    {
        if (!valid() || !reader_)
        {
            compact_fail("compact SPQR readers require exclusive preparation");
        }
        CompactSpqrTree result;
        result.block_id_ = block_id_;
        result.input_edge_count_ = input_edge_count_;
        result.plan_ = plan_;
        result.native_macro_view_ = native_macro_view_;
        result.view_ = view_;
        result.core_cache_ = core_cache_;
        result.reader_.reset(sp_compress_logical_reader_create_ffi());
        if (!result.reader_)
            compact_fail("cannot allocate compact SPQR reader");
        // The source tree was already checked, so no O(T) check or setup per thread
        return result;
    }

    bool CompactSpqrTree::leaf_triangle(std::uint32_t tree_node,
                                        std::array<std::uint32_t, 7> &recipe) const
    {
        if (tree_node >= view_.node_count)
            throw std::out_of_range("compact SPQR tree-node index");
        return reader_ &&
               sp_compress_logical_leaf_triangle_ffi(plan_.get(), tree_node, recipe.data());
    }

    std::array<std::uint32_t, 2> CompactSpqrTree::parallel_poles(std::uint32_t tree_node) const
    {
        std::array<std::uint32_t, 2> poles{};
        if (!sp_compress_logical_parallel_poles_ffi(plan_.get(), tree_node, poles.data()))
            compact_fail("compact parallel poles unavailable");
        return poles;
    }

    BorrowedSpqrSkeleton CompactSpqrTree::borrowed_skeleton(std::uint32_t tree_node) const
    {
        if (tree_node >= view_.node_count)
        {
            throw std::out_of_range("compact SPQR tree-node index");
        }
        if (node_type(tree_node) == 0u && reader_)
        {
            BorrowedSpqrSkeleton result;
            result.local_ = BorrowedSpqrSkeleton::LocalStorage(true);
            const bool cached = cached_triangle_node_ == tree_node;
            if (cached || sp_compress_logical_leaf_triangle_ffi(plan_.get(), tree_node,
                                                                result.local_.triangle))
            {
                result.tree_node_ = tree_node;
                result.node_count_ = 3u;
                result.tree_node_count_ = view_.node_count;
                result.twin_reciprocity_prevalidated_ = true;
                result.implicit_kind_ = 3u;
                if (cached)
                {
                    std::copy(cached_triangle_.begin(), cached_triangle_.end(),
                              result.local_.triangle);
                }
                else
                {
                    const auto neighbor = result.local_.triangle[5];
                    result.local_.triangle[7] =
                        view_.node_parents_ptr[tree_node] == neighbor ? tree_node : neighbor;
                    std::copy_n(result.local_.triangle, 8u, cached_triangle_.begin());
                    cached_triangle_node_ = tree_node;
                }
                return result;
            }
        }
        if (node_type(tree_node) == 1u && reader_ &&
            view_.child_offsets_ptr[tree_node + 1u] - view_.child_offsets_ptr[tree_node] +
                    std::uint32_t(view_.node_parents_ptr[tree_node] != invalid_id) <=
                3u)
        {
            BorrowedSpqrSkeleton result;
            result.local_ = BorrowedSpqrSkeleton::LocalStorage(true);
            const auto parent = sp_compress_logical_parallel_three_ffi(plan_.get(), tree_node,
                                                                       result.local_.triangle);
            if (parent != 0u)
            {
                result.tree_node_ = tree_node;
                result.node_count_ = 2u;
                result.tree_node_count_ = view_.node_count;
                result.twin_reciprocity_prevalidated_ = true;
                result.implicit_kind_ = 4u | ((parent - 1u) << 3u);
                return result;
            }
        }
        if (!core_cache_)
            compact_fail("compact SPQR core cache is not bound");
        if (core_cache_->large_series_nodes[0].load(std::memory_order_relaxed) == tree_node ||
            core_cache_->large_series_nodes[1].load(std::memory_order_relaxed) == tree_node)
        {
            std::lock_guard<std::mutex> lock(core_cache_->mutex);
            for (const auto &slot : core_cache_->large_series)
                if (slot && slot->node == tree_node)
                    return storage_view(slot);
        }
        if (node_type(tree_node) == 2u)
        {
            std::lock_guard<std::mutex> lock(core_cache_->mutex);
            auto &storage = core_cache_->cores[tree_node];
            if (!storage)
            {
                auto next = std::make_shared<BorrowedStorage>();
                fill_borrowed_storage(tree_node, *next);
                storage = std::move(next);
            }
            return storage_view(storage);
        }
        for (const auto &slot : borrowed_slots_)
            if (slot && slot->node == tree_node)
                return storage_view(slot);
        // Reuse only free slots, because an old skeleton may still be in use.
        // At most two stay loaded
        for (auto &slot : borrowed_slots_)
        {
            if (!slot || slot.use_count() == 1)
            {
                if (!slot)
                    slot = std::make_shared<BorrowedStorage>();
                fill_borrowed_storage(tree_node, *slot);
                retain_large_series(slot);
                return storage_view(slot);
            }
        }
        auto next = std::make_shared<BorrowedStorage>();
        fill_borrowed_storage(tree_node, *next);
        retain_large_series(next);
        borrowed_slots_[0] = std::move(next);
        return storage_view(borrowed_slots_[0]);
    }

    std::optional<BorrowedSpqrSkeleton>
    CompactSpqrTree::borrow_prepared_rigid_csr_after_join(std::uint32_t tree_node) const
    {
        if (tree_node >= view_.node_count)
            throw std::out_of_range("prepared rigid CSR tree-node index");
        if (!core_cache_ || node_type(tree_node) != 2u)
            return std::nullopt;
        std::lock_guard<std::mutex> lock(core_cache_->mutex);
        const auto found = core_cache_->cores.find(tree_node);
        if (found == core_cache_->cores.end() || !found->second || found->second->node != tree_node)
            return std::nullopt;
        const auto &storage = found->second;
        if (storage->native_reader)
        {
            if (!storage->native_csr || !storage->native_csr->materialized_after_join())
                return std::nullopt;
        }
        else if (storage->offsets.size() != storage->mapping.size() + 1u ||
                 storage->incidences.size() != 2ull * storage->edges.size())
        {
            return std::nullopt;
        }
        // The returned view keeps scratch_owner_ alive. The caller must keep the parent tree alive
        return storage_view(storage);
    }

    void CompactSpqrTree::retain_large_series(const std::shared_ptr<BorrowedStorage> &storage) const
    {
        if (storage->mapping.size() < 4096u || node_type(storage->node) != 0u)
            return;
        if (!core_cache_)
            compact_fail("compact SPQR core cache is not bound");
        std::lock_guard<std::mutex> lock(core_cache_->mutex);
        for (const auto &slot : core_cache_->large_series)
            if (slot && slot->node == storage->node)
                return;
        // Keep the two largest cycles, so a small one cannot push out a huge one
        const auto weight = [&](std::size_t i) {
            return core_cache_->large_series[i] ? core_cache_->large_series[i]->mapping.size() : 0u;
        };
        const auto index = weight(0u) <= weight(1u) ? 0u : 1u;
        if (weight(index) >= storage->mapping.size())
            return;
        core_cache_->large_series[index] = storage;
        core_cache_->large_series_nodes[index].store(storage->node, std::memory_order_relaxed);
    }

    BorrowedSpqrSpan<std::uint32_t> CompactSpqrTree::parent_edges() const
    {
        if (!reader_)
            return {};
        std::uint32_t count = 0;
        const auto *values = sp_compress_logical_plan_parent_edges_ffi(plan_.get(), false, &count);
        if (!values || count != view_.node_count)
            compact_fail("compact parent-edge columns unavailable");
        return {values, count};
    }

    BorrowedSpqrSpan<std::uint32_t> CompactSpqrTree::parent_twin_edges() const
    {
        if (!reader_)
            return {};
        std::uint32_t count = 0;
        const auto *values = sp_compress_logical_plan_parent_edges_ffi(plan_.get(), true, &count);
        if (!values || count != view_.node_count)
            compact_fail("compact parent-twin columns unavailable");
        return {values, count};
    }

    BorrowedSpqrSpan<std::uint8_t> CompactSpqrTree::real_edge_s_memberships() const
    {
        if (!reader_)
            return {};
        std::uint32_t count = 0;
        const auto *values = sp_compress_logical_real_edge_s_memberships_ffi(plan_.get(), &count);
        if (!values || count != input_edge_count_)
            compact_fail("compact input-edge S membership unavailable");
        return {values, count};
    }

    void CompactSpqrTree::fill_borrowed_storage(std::uint32_t tree_node,
                                                BorrowedStorage &storage) const
    {
        storage.node = invalid_id;
        storage.implicit_kind = 0u;
        auto &borrowed_mapping_ = storage.mapping;
        auto &borrowed_edges_ = storage.edges;
        auto &borrowed_degree_ = storage.cursor;
        auto &borrowed_csr_offsets_ = storage.offsets;
        auto &borrowed_csr_incidences_ = storage.incidences;
        if (reader_ && node_type(tree_node) == 2u)
        {
            decltype(storage.native_reader) native(
                sp_compress_native_rigid_reader_create_ffi(plan_.get(), tree_node));
            if (native)
            {
                const auto view = sp_compress_native_rigid_reader_view_ffi(native.get());
                if (!view.node_count || !view.mapping_ptr || !view.edge_count)
                    compact_fail("invalid native rigid view");
                storage.native_plan = plan_;
                storage.native_reader = std::move(native);
                storage.native_view = view;
                storage.native_csr = std::make_unique<NativeRigidCsr>(
                    storage.native_reader.get(), view.node_count, view.edge_count);
                storage.node = tree_node;
                if (view.edge_count >= (1u << 20u))
                    bfcore::profile_query_memory("native_rigid_view_ready_without_csr",
                                                 view.node_count, view.edge_count);
                return;
            }
        }
        {
            const CompactSpqrSkeleton source = [&]
            {
                if (reader_ && node_type(tree_node) == 0u)
                {
                    // Read the stored cycle directly, so no graph needs to be built or sorted
                    cached_skeleton_node_ = invalid_id;
                    cached_skeleton_ = {};
                    const auto cycle = sp_compress_logical_reader_series_cycle_ffi(
                        plan_.get(), reader_.get(), tree_node);
                    if (cycle.node_count != 0u)
                        return CompactSpqrSkeleton(tree_node, cycle);
                }
                return skeleton(tree_node);
            }();
            const auto mapping = source.mapping();
            const bool large = node_type(tree_node) == 2u && source.edge_count() >= (1u << 20u);
            if (large)
                bfcore::profile_query_memory("skeleton_copy_begin", source.node_count(),
                                             source.edge_count());
            borrowed_mapping_.assign(mapping.begin(), mapping.end());
            borrowed_edges_.clear();
            borrowed_edges_.reserve(source.edge_count());

            for (std::uint32_t local_edge = 0u; local_edge != source.edge_count(); ++local_edge)
            {
                const auto &edge = source.edge(local_edge);
                if (edge.source >= source.node_count() || edge.target >= source.node_count())
                {
                    compact_fail("compact SPQR skeleton endpoint is invalid");
                }
                const bool is_virtual = edge.neighbor_tree_node != invalid_id;
                const bool is_real = edge.real_edge != invalid_id;
                if (is_virtual == is_real)
                {
                    compact_fail("compact SPQR skeleton edge kind is invalid");
                }

                std::uint32_t virtual_id = invalid_id;
                if (is_virtual)
                {
                    if (edge.neighbor_tree_node >= view_.node_count ||
                        edge.neighbor_edge_index == invalid_id)
                    {
                        compact_fail("compact SPQR virtual edge metadata is invalid");
                    }
                    if (view_.node_parents_ptr[tree_node] == edge.neighbor_tree_node)
                    {
                        virtual_id = tree_node;
                    }
                    else if (view_.node_parents_ptr[edge.neighbor_tree_node] == tree_node)
                    {
                        virtual_id = edge.neighbor_tree_node;
                    }
                    else
                    {
                        compact_fail("compact SPQR virtual edge is not a tree adjacency");
                    }
                }
                else if (edge.real_edge >= input_edge_count_)
                {
                    compact_fail("compact SPQR real edge is outside input range");
                }

                borrowed_edges_.push_back({edge.source, edge.target, edge.real_edge, virtual_id,
                                           edge.neighbor_tree_node, edge.neighbor_edge_index});
            }

            // The cache now holds all rows. Free the big reader scratch to avoid two copies
            if (reader_ && large)
            {
                bfcore::profile_query_memory("skeleton_copy_complete", source.node_count(),
                                             source.edge_count());
                ReaderPtr empty(sp_compress_logical_reader_create_ffi());
                if (!empty)
                    compact_fail("cannot replace compact SPQR reader scratch");
                reader_.swap(empty);
                cached_skeleton_node_ = invalid_id;
                cached_skeleton_ = {};
            }
            if (large)
                bfcore::profile_query_memory("reader_scratch_released", source.node_count(),
                                             source.edge_count());

            // Triangles renumber vertices only, and edge ids and twins stay the same
            if (node_type(tree_node) == 0u && borrowed_mapping_.size() == 3u &&
                borrowed_edges_.size() == 3u)
            {
                const auto first = borrowed_edges_[0];
                const auto second = borrowed_edges_[1];
                const auto last = borrowed_edges_[2];
                const auto middle = first.source == second.source || first.source == second.target
                                        ? first.source
                                        : first.target;
                const auto left = first.source == middle ? first.target : first.source;
                const auto right = second.source == middle ? second.target : second.source;
                if (left != middle && right != middle && left != right &&
                    (second.source == middle || second.target == middle) &&
                    ((last.source == left && last.target == right) ||
                     (last.source == right && last.target == left)))
                {
                    const std::array<std::uint32_t, 3> mapping{borrowed_mapping_[left],
                                                               borrowed_mapping_[middle],
                                                               borrowed_mapping_[right]};
                    std::copy(mapping.begin(), mapping.end(), borrowed_mapping_.begin());
                    borrowed_edges_[0].source = 0u;
                    borrowed_edges_[0].target = 1u;
                    borrowed_edges_[1].source = 1u;
                    borrowed_edges_[1].target = 2u;
                    borrowed_edges_[2].source = 0u;
                    borrowed_edges_[2].target = 2u;
                }
            }

            // Treat as a cycle only if the edge order is already standard, and never reorder edges
            bool implicit_p = node_type(tree_node) == 1u && source.node_count() == 2u;
            bool implicit_s = node_type(tree_node) == 0u && source.node_count() >= 3u &&
                              source.edge_count() == source.node_count();
            for (std::uint32_t i = 0; i < borrowed_edges_.size(); ++i)
            {
                const auto &edge = borrowed_edges_[i];
                implicit_p &= edge.source == 0u && edge.target == 1u;
                const auto next = (i + 1u) % source.node_count();
                implicit_s &= edge.source == std::min(i, next) && edge.target == std::max(i, next);
            }
            if (implicit_p || implicit_s)
            {
                storage.implicit_kind = implicit_p ? 2u : 1u;
                borrowed_csr_offsets_.clear();
                borrowed_csr_incidences_.clear();
                storage.node = tree_node;
                return;
            }
            borrowed_degree_.assign(source.node_count(), 0u);
            for (const auto &edge : borrowed_edges_)
            {
                if (borrowed_degree_[edge.source] == std::numeric_limits<std::uint32_t>::max() ||
                    borrowed_degree_[edge.target] == std::numeric_limits<std::uint32_t>::max())
                {
                    compact_fail("compact SPQR skeleton incidence count overflow");
                }
                ++borrowed_degree_[edge.source];
                ++borrowed_degree_[edge.target];
            }

            borrowed_csr_offsets_.assign(static_cast<std::size_t>(source.node_count()) + 1u, 0u);
            std::uint64_t total = 0u;
            for (std::uint32_t node = 0u; node != source.node_count(); ++node)
            {
                total += borrowed_degree_[node];
                if (total > std::numeric_limits<std::uint32_t>::max())
                {
                    compact_fail("compact SPQR skeleton CSR exceeds u32");
                }
                borrowed_csr_offsets_[static_cast<std::size_t>(node) + 1u] =
                    static_cast<std::uint32_t>(total);
            }
            borrowed_csr_incidences_.assign(static_cast<std::size_t>(total), invalid_id);
            borrowed_degree_.assign(borrowed_csr_offsets_.begin(),
                                    borrowed_csr_offsets_.end() - 1u);
            for (std::uint32_t local_edge = 0u; local_edge != borrowed_edges_.size(); ++local_edge)
            {
                const auto &edge = borrowed_edges_[local_edge];
                borrowed_csr_incidences_[borrowed_degree_[edge.source]++] = local_edge;
                borrowed_csr_incidences_[borrowed_degree_[edge.target]++] = local_edge;
            }
            // R skeletons are cached once, so free the buffer used to build them
            if (node_type(tree_node) == 2u)
                std::vector<std::uint32_t>().swap(borrowed_degree_);
            if (large)
                bfcore::profile_query_memory("skeleton_csr_complete_cursor_released",
                                             source.node_count(), source.edge_count());
            storage.node = tree_node;
        }
    }

    BorrowedSpqrSkeleton
    CompactSpqrTree::storage_view(const std::shared_ptr<BorrowedStorage> &storage) const
    {
        if (storage->native_reader)
        {
            const auto &view = storage->native_view;
            BorrowedSpqrSkeleton result(storage->node, view.node_count,
                                        BorrowedSpqrSpan<SpqrSkeletonEdgeRecord>::native_rigid(
                                            storage->native_reader.get(), view.edge_count),
                                        {view.mapping_ptr, view.node_count},
                                        {storage->offsets.data(), storage->offsets.size()},
                                        {storage->incidences.data(), storage->incidences.size()},
                                        {}, {}, view_.node_count, true);
            result.local_.native_csr = storage->native_csr.get();
            result.implicit_kind_ = 5u;
            result.scratch_owner_ = storage;
            return result;
        }
        const auto &borrowed_mapping_ = storage->mapping;
        const auto &borrowed_edges_ = storage->edges;
        const auto &borrowed_csr_offsets_ = storage->offsets;
        const auto &borrowed_csr_incidences_ = storage->incidences;
        auto result = BorrowedSpqrSkeleton(
            storage->node, static_cast<std::uint32_t>(borrowed_mapping_.size()),
            {borrowed_edges_.empty() ? nullptr : borrowed_edges_.data(),
             static_cast<std::uint64_t>(borrowed_edges_.size())},
            {borrowed_mapping_.empty() ? nullptr : borrowed_mapping_.data(),
             static_cast<std::uint64_t>(borrowed_mapping_.size())},
            {borrowed_csr_offsets_.empty() ? nullptr : borrowed_csr_offsets_.data(),
             static_cast<std::uint64_t>(borrowed_csr_offsets_.size())},
            {borrowed_csr_incidences_.empty() ? nullptr : borrowed_csr_incidences_.data(),
             static_cast<std::uint64_t>(borrowed_csr_incidences_.size())},
            {}, {}, view_.node_count, true);
        result.implicit_kind_ = storage->implicit_kind;
        result.scratch_owner_ = storage;
        return result;
    }

    std::uint32_t CompactSpqrTree::edge_owner(std::uint32_t input_edge) const
    {
        if (input_edge >= input_edge_count_)
        {
            throw std::out_of_range("compact SPQR input-edge index");
        }
        if (edge_owners_.size() != input_edge_count_)
        {
            edge_owners_.assign(input_edge_count_, invalid_id);
            for (std::uint32_t tree_node = 0u; tree_node != view_.node_count; ++tree_node)
            {
                const CompactSpqrSkeleton current = skeleton(tree_node);
                for (std::uint32_t local_edge = 0u; local_edge != current.edge_count();
                     ++local_edge)
                {
                    if (current.is_virtual(local_edge))
                        continue;
                    const std::uint32_t edge = current.real_edge(local_edge);
                    if (edge >= input_edge_count_ || edge_owners_[edge] != invalid_id)
                    {
                        compact_fail("compact SPQR real-edge ownership is invalid");
                    }
                    edge_owners_[edge] = tree_node;
                }
            }
            for (const std::uint32_t owner : edge_owners_)
            {
                if (owner == invalid_id)
                {
                    compact_fail("compact SPQR real-edge ownership is incomplete");
                }
            }
        }
        return edge_owners_[input_edge];
    }

    void CompactSpqrTree::validate_virtual_twins() const
    {
        validate_binding();

        struct TreeAdjacency
        {
            std::uint32_t child_edge = invalid_id;
            std::uint32_t parent_edge = invalid_id;
            std::uint32_t child_claimed_parent_edge = invalid_id;
            std::uint32_t parent_claimed_child_edge = invalid_id;
            std::uint32_t child_source = invalid_id;
            std::uint32_t child_target = invalid_id;
            std::uint32_t parent_source = invalid_id;
            std::uint32_t parent_target = invalid_id;
        };

        std::vector<TreeAdjacency> adjacency(view_.node_count);
        std::vector<std::uint32_t> skeleton_edge_counts(view_.node_count, 0u);
        std::vector<std::uint8_t> seen_real_edges(input_edge_count_, 0u);
        std::uint64_t virtual_incidences = 0u;

        const auto store_endpoints =
            [](TreeAdjacency &target, bool child_side, std::uint32_t source, std::uint32_t sink)
        {
            if (child_side)
            {
                target.child_source = source;
                target.child_target = sink;
            }
            else
            {
                target.parent_source = source;
                target.parent_target = sink;
            }
        };

        // Each skeleton reuses one scratch buffer. Copy what is needed before the next one
        for (std::uint32_t tree_node = 0; tree_node != view_.node_count; ++tree_node)
        {
            const auto current = skeleton(tree_node);
            skeleton_edge_counts[tree_node] = current.edge_count();

            for (std::uint32_t edge_index = 0; edge_index != current.edge_count(); ++edge_index)
            {
                const auto edge = current.edge(edge_index);
                if (edge.source >= current.node_count() || edge.target >= current.node_count())
                {
                    compact_fail("compact SPQR skeleton endpoint is invalid");
                }
                const bool is_virtual = edge.neighbor_tree_node != invalid_id;
                const bool is_real = edge.real_edge != invalid_id;
                if (is_virtual == is_real)
                {
                    compact_fail("compact SPQR edge kind is invalid");
                }
                if (is_real)
                {
                    if (edge.real_edge >= input_edge_count_ ||
                        edge.neighbor_edge_index != invalid_id ||
                        seen_real_edges[edge.real_edge] != 0u)
                    {
                        compact_fail("compact SPQR real-edge ownership is invalid");
                    }
                    seen_real_edges[edge.real_edge] = 1u;
                    continue;
                }

                ++virtual_incidences;
                const auto twin = current.twin(edge_index);
                if (!twin.valid() || twin.tree_node >= view_.node_count)
                {
                    compact_fail("compact SPQR virtual twin target is invalid");
                }
                const std::uint32_t source = current.original(edge.source);
                const std::uint32_t target = current.original(edge.target);
                if (view_.node_parents_ptr[tree_node] == twin.tree_node)
                {
                    auto &record = adjacency[tree_node];
                    if (record.child_edge != invalid_id)
                    {
                        compact_fail("compact SPQR child has multiple parent incidences");
                    }
                    record.child_edge = edge_index;
                    record.child_claimed_parent_edge = twin.edge_index;
                    store_endpoints(record, true, source, target);
                }
                else if (view_.node_parents_ptr[twin.tree_node] == tree_node)
                {
                    auto &record = adjacency[twin.tree_node];
                    if (record.parent_edge != invalid_id)
                    {
                        compact_fail("compact SPQR parent has duplicate child incidence");
                    }
                    record.parent_edge = edge_index;
                    record.parent_claimed_child_edge = twin.edge_index;
                    store_endpoints(record, false, source, target);
                }
                else
                {
                    compact_fail("compact SPQR virtual edge is not a tree adjacency");
                }
            }
        }

        for (std::uint8_t seen : seen_real_edges)
        {
            if (seen != 1u)
                compact_fail("compact SPQR real-edge coverage is incomplete");
        }
        const std::uint64_t expected_virtual_incidences =
            2u * static_cast<std::uint64_t>(view_.node_count - 1u);
        if (virtual_incidences != expected_virtual_incidences)
        {
            compact_fail("compact SPQR virtual-incidence count is invalid");
        }

        const auto same_undirected_endpoints =
            [](std::uint32_t first_source, std::uint32_t first_target, std::uint32_t second_source,
               std::uint32_t second_target) noexcept
        {
            return (first_source == second_source && first_target == second_target) ||
                   (first_source == second_target && first_target == second_source);
        };
        for (std::uint32_t child = 0; child != view_.node_count; ++child)
        {
            if (child == view_.root)
                continue;
            const std::uint32_t parent = view_.node_parents_ptr[child];
            const auto &record = adjacency[child];
            if (parent >= view_.node_count || record.child_edge == invalid_id ||
                record.parent_edge == invalid_id ||
                record.child_claimed_parent_edge != record.parent_edge ||
                record.parent_claimed_child_edge != record.child_edge ||
                record.child_claimed_parent_edge >= skeleton_edge_counts[parent] ||
                record.parent_claimed_child_edge >= skeleton_edge_counts[child] ||
                !same_undirected_endpoints(record.child_source, record.child_target,
                                           record.parent_source, record.parent_target))
            {
                compact_fail("compact SPQR virtual twin is not reciprocal");
            }
        }
    }

    // Gives the tree code access to the saved SP compression data of one part of the index,
    // mapped or loaded in memory.
    namespace
    {

        static_assert(sizeof(SpReductionNodeRecord) == sizeof(SpCompressNode),
                      "SPQRVIEW SP-reduction node layout must match SpCompressNode");
        static_assert(alignof(SpReductionNodeRecord) == alignof(SpCompressNode),
                      "SPQRVIEW SP-reduction node alignment must match SpCompressNode");
        static_assert(sizeof(SpReductionCoreEdgeRecord) == sizeof(SpCompressCoreEdge),
                      "SPQRVIEW SP-reduction core edge layout must match SpCompressCoreEdge");
        static_assert(alignof(SpReductionCoreEdgeRecord) == alignof(SpCompressCoreEdge),
                      "SPQRVIEW SP-reduction core edge alignment must match SpCompressCoreEdge");
        static_assert(sizeof(SpqrSkeletonEdgeRecord) == sizeof(SkeletonEdge),
                      "SPQRVIEW skeleton-edge layout must match SkeletonEdge");
        static_assert(alignof(SpqrSkeletonEdgeRecord) == alignof(SkeletonEdge),
                      "SPQRVIEW skeleton-edge alignment must match SkeletonEdge");
        static_assert(sizeof(PackedSpReductionNodeRecord) == sizeof(SpCompressPackedNode));
        static_assert(alignof(PackedSpReductionNodeRecord) == alignof(SpCompressPackedNode));
        static_assert(sizeof(PackedSpReductionNode16Record) == sizeof(SpCompressPackedNode16));
        static_assert(alignof(PackedSpReductionNode16Record) == alignof(SpCompressPackedNode16));
        static_assert(sizeof(PackedSpReductionCoreEdgeRecord) == sizeof(SpCompressPackedCoreEdge));
        static_assert(alignof(PackedSpReductionCoreEdgeRecord) ==
                      alignof(SpCompressPackedCoreEdge));
        static_assert(sizeof(PackedSpqrSkeletonEdgeRecord) == sizeof(SpCompressPackedSkeletonEdge));
        static_assert(alignof(PackedSpqrSkeletonEdgeRecord) ==
                      alignof(SpCompressPackedSkeletonEdge));
        static_assert(sizeof(PackedSpqrSkeletonEdge16Record) ==
                      sizeof(SpCompressPackedSkeletonEdge16));
        static_assert(alignof(PackedSpqrSkeletonEdge16Record) ==
                      alignof(SpCompressPackedSkeletonEdge16));

        bool reduction_fail(std::string *error, const char *detail)
        {
            if (error)
                *error = detail;
            return false;
        }

        std::uint32_t require_u32(std::uint64_t value, std::string *error, const char *detail,
                                  bool &ok)
        {
            if (value > std::numeric_limits<std::uint32_t>::max())
            {
                reduction_fail(error, detail);
                ok = false;
                return 0;
            }
            return static_cast<std::uint32_t>(value);
        }

        template <class T>
        bool require_column(const MappedColumn<T> &column, std::uint64_t expected,
                            std::string *error, const char *detail)
        {
            if (column.size != expected)
                return reduction_fail(error, detail);
            if (expected != 0 && column.data == nullptr)
                return reduction_fail(error, detail);
            return true;
        }

        template <class T>
        bool require_nonnull_if_present(const MappedColumn<T> &column, std::string *error,
                                        const char *detail)
        {
            if (column.size != 0 && column.data == nullptr)
                return reduction_fail(error, detail);
            return true;
        }

        bool reduction_require_prefix(const MappedColumn<std::uint32_t> &offsets,
                                      std::uint64_t expected_len, std::uint64_t payload_len,
                                      std::string *error, const char *detail, bool deep = true)
        {
            if (!require_column(offsets, expected_len, error, detail))
                return false;
            if (expected_len == 0)
                return reduction_fail(error, detail);
            if (offsets.data[0] != 0 || offsets.data[expected_len - 1u] != payload_len)
            {
                return reduction_fail(error, detail);
            }
            if (!deep)
                return true;
            for (std::uint64_t i = 1; i < expected_len; ++i)
            {
                if (offsets.data[i - 1u] > offsets.data[i] || offsets.data[i] > payload_len)
                {
                    return reduction_fail(error, detail);
                }
            }
            return true;
        }

        bool child_ref_ok(std::uint64_t child, std::uint64_t edge_count,
                          std::uint64_t macro_count) noexcept
        {
            const std::uint64_t payload = child & SP_COMPRESS_PAYLOAD_MASK;
            return (child & SP_COMPRESS_TAG_BIT) != 0 ? payload < macro_count
                                                      : payload < edge_count;
        }

        SpCompressStats convert_stats(const SpReductionStatsRecord &in) noexcept
        {
            SpCompressStats out{};
            out.input_nodes = in.input_nodes;
            out.input_edges = in.input_edges;
            out.core_nodes = in.core_nodes;
            out.core_edges_count = in.core_edges_count;
            out.macro_count = in.macro_count;
            out.macro_series = in.macro_series;
            out.macro_parallel = in.macro_parallel;
            out.series_reductions = in.series_reductions;
            out.parallel_reductions = in.parallel_reductions;
            out.iterations = in.iterations;
            out.fully_sp_reducible = in.fully_sp_reducible;
            return out;
        }

    }

    bool has_mapped_sp_reduction_snapshot(const SpqrBlockView &block)
    {
        return block.valid() && block.has_sp_reduction_snapshot();
    }

    bool bind_mapped_sp_reduction_snapshot(const SpqrBlockView &block,
                                           const SpReductionInputCatalogView &input_catalog,
                                           MappedSpReductionSnapshot &out, std::string *error,
                                           bool materialize_wide_tree)
    {
        out = MappedSpReductionSnapshot{};
        if (!block.valid())
            return reduction_fail(error, "block is not bound");
        if (!block.has_sp_reduction_snapshot())
        {
            return reduction_fail(error, "SP-reduction snapshot is absent");
        }

        const bool packed = block.uses_packed_sp_reduction_u31();
        const bool packed16 = block.uses_packed_sp_reduction_node_kind_bit();
        const auto nodes = block.sp_reduction_nodes();
        const auto children = block.sp_reduction_children();
        const auto core_edges = block.sp_reduction_core_edges();
        const auto packed_nodes = block.packed_sp_reduction_nodes();
        const auto packed_nodes16 = block.packed_sp_reduction_nodes16();
        const auto packed_children = block.packed_sp_reduction_children();
        const auto packed_core_edges = block.packed_sp_reduction_core_edges();
        const std::uint64_t node_count =
            packed ? (packed16 ? packed_nodes16.size : packed_nodes.size) : nodes.size;
        const std::uint64_t child_count = packed ? packed_children.size : children.size;
        const std::uint64_t core_edge_count = packed ? packed_core_edges.size : core_edges.size;
        const auto core_nodes = block.sp_reduction_core_nodes();
        auto input_endpoints = block.sp_reduction_input_endpoints();
        auto input_edge_ids = block.sp_reduction_input_edge_ids();
        bool implicit_dense_edge_ids = false;
        if (block.uses_external_input_endpoints())
        {
            input_endpoints = {input_catalog.endpoints, input_catalog.endpoints_len};
        }
        if (block.uses_external_input_edge_ids())
        {
            input_edge_ids = {input_catalog.edge_ids, input_catalog.edge_ids_len};
            implicit_dense_edge_ids = input_catalog.implicit_dense_edge_ids;
        }
        const auto core_node_inv = block.sp_reduction_core_node_inv();
        const auto stats_column = block.sp_reduction_stats();
        const auto core_header = block.sp_reduction_core_tree_header();

        if ((!packed &&
             (!require_nonnull_if_present(nodes, error, "SP-reduction nodes pointer") ||
              !require_nonnull_if_present(children, error, "SP-reduction children pointer") ||
              !require_nonnull_if_present(core_edges, error, "SP-reduction core edge pointer"))) ||
            (packed &&
             (!(packed16 ? require_nonnull_if_present(packed_nodes16, error,
                                                      "packed16 SP-reduction nodes pointer")
                         : require_nonnull_if_present(packed_nodes, error,
                                                      "packed SP-reduction nodes pointer")) ||
              !require_nonnull_if_present(packed_children, error,
                                          "packed SP-reduction children pointer") ||
              !require_nonnull_if_present(packed_core_edges, error,
                                          "packed SP-reduction core edge pointer"))) ||
            !require_nonnull_if_present(core_nodes, error, "SP-reduction core node pointer") ||
            !require_nonnull_if_present(input_endpoints, error, "SP-reduction endpoint pointer") ||
            (!implicit_dense_edge_ids &&
             !require_nonnull_if_present(input_edge_ids, error,
                                         "SP-reduction input edge-id pointer")) ||
            !require_nonnull_if_present(core_node_inv, error,
                                        "SP-reduction core inverse pointer") ||
            !require_column(stats_column, 1, error, "SP-reduction stats count"))
        {
            return false;
        }

        if (input_edge_ids.size != block.input_edge_count())
        {
            return reduction_fail(error, "SP-reduction input edge-id count disagrees with block");
        }
        if (input_endpoints.size != 2u * block.input_edge_count())
        {
            return reduction_fail(error, "SP-reduction endpoint count disagrees with block");
        }

        const SpReductionStatsRecord &stats = stats_column.data[0];
        const bool trust_snapshot = std::getenv("BF_TRUST_MAPPED_SP_REDUCTION_SNAPSHOT") != nullptr;
        if (stats.input_edges != block.input_edge_count())
        {
            return reduction_fail(error,
                                  "SP-reduction stats input edge count disagrees with block");
        }
        if (stats.macro_count != node_count || stats.core_nodes != core_nodes.size ||
            stats.core_edges_count != core_edge_count)
        {
            return reduction_fail(error, "SP-reduction stats disagree with snapshot column widths");
        }
        if (stats.fully_sp_reducible != 0 && stats.fully_sp_reducible != 1)
        {
            return reduction_fail(error, "SP-reduction fully-reducible flag is invalid");
        }

        if (!trust_snapshot)
        {
            for (std::uint64_t i = 0; i < node_count; ++i)
            {
                const auto kind = packed16
                                      ? ((packed_nodes16.data[i].kind_left & 0x80000000u) != 0u
                                             ? SP_COMPRESS_KIND_PARALLEL
                                             : SP_COMPRESS_KIND_SERIES)
                                      : (packed ? packed_nodes.data[i].kind : nodes.data[i].kind);
                const std::uint64_t offset =
                    packed ? (packed16 ? packed_nodes16.data[i].children_offset
                                       : packed_nodes.data[i].children_offset)
                           : nodes.data[i].children_offset;
                const std::uint64_t count = packed
                                                ? (packed16 ? packed_nodes16.data[i].children_count
                                                            : packed_nodes.data[i].children_count)
                                                : nodes.data[i].children_count;
                if (kind != SP_COMPRESS_KIND_SERIES && kind != SP_COMPRESS_KIND_PARALLEL)
                {
                    return reduction_fail(error, "SP-reduction node kind is invalid");
                }
                if (offset > child_count || count > child_count - offset)
                {
                    return reduction_fail(error, "SP-reduction node child range is invalid");
                }
            }
            const auto decode_packed_child = [](std::uint32_t child)
            {
                return (child & 0x80000000u) != 0u
                           ? SP_COMPRESS_TAG_BIT | static_cast<std::uint64_t>(child & 0x7fffffffu)
                           : static_cast<std::uint64_t>(child);
            };
            for (std::uint64_t i = 0; i < child_count; ++i)
            {
                const std::uint64_t child =
                    packed ? decode_packed_child(packed_children.data[i]) : children.data[i];
                if (!child_ref_ok(child, block.input_edge_count(), node_count))
                {
                    return reduction_fail(error, "SP-reduction child reference is invalid");
                }
            }
            for (std::uint64_t i = 0; i < core_edge_count; ++i)
            {
                const std::uint64_t child =
                    packed ? decode_packed_child(packed_core_edges.data[i].child)
                           : core_edges.data[i].child;
                if (!child_ref_ok(child, block.input_edge_count(), node_count))
                {
                    return reduction_fail(error,
                                          "SP-reduction core edge child reference is invalid");
                }
            }
            if (implicit_dense_edge_ids)
            {
                if (input_edge_ids.data != nullptr ||
                    (input_edge_ids.size != 0u &&
                     input_catalog.edge_id_begin >
                         static_cast<std::uint64_t>(invalid_id) - input_edge_ids.size))
                {
                    return reduction_fail(error,
                                          "SP-reduction implicit dense edge-id range is invalid");
                }
            }
            else
            {
                for (std::uint64_t i = 0; i < input_edge_ids.size; ++i)
                {
                    if (input_edge_ids.data[i] == invalid_id)
                    {
                        return reduction_fail(error, "SP-reduction input edge id is invalid");
                    }
                }
            }
        }

        bool ok = true;
        if (packed && materialize_wide_tree)
        {
            out.decoded_nodes.reserve(static_cast<std::size_t>(node_count));
            for (std::uint64_t i = 0; i < node_count; ++i)
            {
                if (packed16)
                {
                    const auto &in = packed_nodes16.data[i];
                    const std::uint8_t kind = (in.kind_left & 0x80000000u) != 0u
                                                  ? SP_COMPRESS_KIND_PARALLEL
                                                  : SP_COMPRESS_KIND_SERIES;
                    out.decoded_nodes.push_back({kind,
                                                 {0, 0, 0},
                                                 in.kind_left & 0x7fffffffu,
                                                 in.right,
                                                 in.children_offset,
                                                 in.children_count});
                }
                else
                {
                    const auto &in = packed_nodes.data[i];
                    out.decoded_nodes.push_back({in.kind,
                                                 {0, 0, 0},
                                                 in.left,
                                                 in.right,
                                                 in.children_offset,
                                                 in.children_count});
                }
            }
            out.decoded_children.reserve(static_cast<std::size_t>(child_count));
            for (std::uint64_t i = 0; i < child_count; ++i)
            {
                const auto child = packed_children.data[i];
                out.decoded_children.push_back(
                    (child & 0x80000000u) != 0u
                        ? SP_COMPRESS_TAG_BIT | static_cast<std::uint64_t>(child & 0x7fffffffu)
                        : static_cast<std::uint64_t>(child));
            }
            out.decoded_core_edges.reserve(static_cast<std::size_t>(core_edge_count));
            for (std::uint64_t i = 0; i < core_edge_count; ++i)
            {
                const auto &in = packed_core_edges.data[i];
                const auto child =
                    (in.child & 0x80000000u) != 0u
                        ? SP_COMPRESS_TAG_BIT | static_cast<std::uint64_t>(in.child & 0x7fffffffu)
                        : static_cast<std::uint64_t>(in.child);
                out.decoded_core_edges.push_back({in.source, in.target, child});
            }
            out.tree.macros_ptr = out.decoded_nodes.data();
            out.tree.children_ptr = out.decoded_children.data();
            out.tree.core_edges_ptr = out.decoded_core_edges.data();
        }
        else if (!packed)
        {
            out.tree.macros_ptr = reinterpret_cast<const SpCompressNode *>(nodes.data);
            out.tree.children_ptr = reinterpret_cast<const SpCompressChildRef *>(children.data);
            out.tree.core_edges_ptr = reinterpret_cast<const SpCompressCoreEdge *>(core_edges.data);
        }
        out.tree.macros_len = node_count;
        out.tree.children_len = child_count;
        out.tree.core_edges_len = core_edge_count;
        out.tree.core_nodes_ptr = core_nodes.data;
        out.tree.core_nodes_len = core_nodes.size;
        out.tree.input_endpoints_ptr = input_endpoints.data;
        out.tree.input_endpoints_len = input_endpoints.size;
        out.tree.stats = convert_stats(stats);

        out.core_node_inv = core_node_inv.data;
        out.core_node_inv_len = require_u32(core_node_inv.size, error,
                                            "SP-reduction core inverse count exceeds u32", ok);
        if (!ok)
            return false;

        if (core_header.size > 1)
        {
            return reduction_fail(error, "SP-reduction core tree has multiple headers");
        }
        if (core_header.size == 1)
        {
            if (core_header.data == nullptr)
            {
                return reduction_fail(error, "SP-reduction core tree header pointer");
            }
            const auto core_types = block.sp_reduction_core_tree_node_types();
            const auto core_parents = block.sp_reduction_core_tree_node_parents();
            const auto core_child_offsets = block.sp_reduction_core_tree_child_offsets();
            const auto core_children = block.sp_reduction_core_tree_children();
            const auto core_skel_offsets = block.sp_reduction_core_tree_skeleton_offsets();
            const bool packed_core_skeletons = block.uses_packed_core_spqr_edges_u31();
            const bool packed_core_skeletons16 = block.uses_packed_core_spqr_edges_u22_26();
            const auto core_skel_edges = block.sp_reduction_core_tree_skeleton_edges();
            const auto packed_core_skel_edges =
                block.packed_sp_reduction_core_tree_skeleton_edges();
            const auto packed16_core_skel_edges =
                block.packed16_sp_reduction_core_tree_skeleton_edges();
            const std::uint64_t core_skel_edge_count =
                packed_core_skeletons ? (packed_core_skeletons16 ? packed16_core_skel_edges.size
                                                                 : packed_core_skel_edges.size)
                                      : core_skel_edges.size;
            const auto core_map_offsets = block.sp_reduction_core_tree_mapping_offsets();
            const auto core_mapping = block.sp_reduction_core_tree_mappings();
            const auto core_skel_node_counts = block.sp_reduction_core_tree_skeleton_node_counts();

            const std::uint32_t n = core_header.data[0].node_count;
            if (n == 0)
                return reduction_fail(error, "SP-reduction core tree is empty");
            if (core_header.data[0].root >= n)
            {
                return reduction_fail(error, "SP-reduction core tree root is invalid");
            }
            if (!require_column(core_types, n, error, "SP-reduction core node types") ||
                !require_column(core_parents, n, error, "SP-reduction core parents") ||
                !require_column(core_skel_node_counts, n, error,
                                "SP-reduction core skeleton node counts") ||
                !reduction_require_prefix(core_child_offsets, static_cast<std::uint64_t>(n) + 1u,
                                          core_children.size, error,
                                          "SP-reduction core child offsets", !trust_snapshot) ||
                !reduction_require_prefix(core_skel_offsets, static_cast<std::uint64_t>(n) + 1u,
                                          core_skel_edge_count, error,
                                          "SP-reduction core skeleton offsets", !trust_snapshot) ||
                !reduction_require_prefix(core_map_offsets, static_cast<std::uint64_t>(n) + 1u,
                                          core_mapping.size, error,
                                          "SP-reduction core mapping offsets", !trust_snapshot))
            {
                return false;
            }

            out.core_spqr.root = core_header.data[0].root;
            out.core_spqr.node_count = n;
            out.core_spqr.node_types_ptr = core_types.data;
            out.core_spqr.node_parents_ptr = core_parents.data;
            out.core_spqr.children_offsets_ptr = core_child_offsets.data;
            out.core_spqr.children_offsets_len = n + 1u;
            out.core_spqr.children_ptr = core_children.data;
            out.core_spqr.children_len = require_u32(
                core_children.size, error, "SP-reduction core child count exceeds u32", ok);
            out.core_spqr.skeleton_offsets_ptr = core_skel_offsets.data;
            out.core_spqr.skeleton_offsets_len = n + 1u;
            out.core_spqr.packed_skeleton_edges_ptr =
                packed_core_skeletons
                    ? (packed_core_skeletons16
                           ? nullptr
                           : reinterpret_cast<const SpCompressPackedSkeletonEdge *>(
                                 packed_core_skel_edges.data))
                    : nullptr;
            out.core_spqr.packed_skeleton_edges_u31 = packed_core_skeletons ? 1u : 0u;
            out.core_spqr.packed_skeleton_edges16_ptr =
                packed_core_skeletons16 ? reinterpret_cast<const SpCompressPackedSkeletonEdge16 *>(
                                              packed16_core_skel_edges.data)
                                        : nullptr;
            out.core_spqr.packed_skeleton_edges_u22_26 = packed_core_skeletons16 ? 1u : 0u;
            if (packed_core_skeletons && materialize_wide_tree)
            {
                out.decoded_core_skeleton_edges.resize(
                    static_cast<std::size_t>(core_skel_edge_count));
                for (std::uint32_t owner = 0; owner != n; ++owner)
                {
                    const std::uint32_t begin = core_skel_offsets.data[owner];
                    const std::uint32_t end = core_skel_offsets.data[owner + 1u];
                    for (std::uint32_t i = begin; i != end; ++i)
                    {
                        SkeletonEdge edge{};
                        std::uint32_t payload = 0, virtual_id = invalid_id;
                        std::uint32_t aux = invalid_id;
                        if (packed_core_skeletons16)
                        {
                            const auto &in = packed16_core_skel_edges.data[i];
                            if (!in.reserved_zero())
                                return reduction_fail(error,
                                                      "packed16 SP-reduction core reserved bits");
                            edge.src = in.source();
                            edge.dst = in.target();
                            payload = in.payload();
                            virtual_id = in.virtual_id();
                            aux = in.aux();
                        }
                        else
                        {
                            const auto &in = packed_core_skel_edges.data[i];
                            edge.src = in.source;
                            edge.dst = in.target;
                            payload = in.payload;
                            virtual_id = in.virtual_id;
                            aux = in.aux;
                        }
                        if ((payload & 0x80000000u) == 0u)
                        {
                            if (virtual_id != invalid_id || aux != invalid_id)
                            {
                                return reduction_fail(
                                    error, "packed SP-reduction core real-edge auxiliary value");
                            }
                            edge.real_edge = payload;
                            edge.virtual_id = invalid_id;
                            edge.twin_tree_node = invalid_id;
                            edge.twin_edge_idx = invalid_id;
                        }
                        else
                        {
                            edge.real_edge = invalid_id;
                            edge.virtual_id = virtual_id;
                            edge.twin_tree_node = payload & 0x7fffffffu;
                            edge.twin_edge_idx = aux;
                            if (edge.virtual_id == invalid_id || edge.twin_tree_node >= n)
                            {
                                return reduction_fail(
                                    error, "packed SP-reduction core twin node is invalid");
                            }
                            if (core_parents.data[owner] != edge.twin_tree_node &&
                                core_parents.data[edge.twin_tree_node] != owner)
                            {
                                return reduction_fail(
                                    error,
                                    "packed SP-reduction core virtual edge is not a tree arc");
                            }
                        }
                        out.decoded_core_skeleton_edges[i] = edge;
                    }
                }
                out.core_spqr.skeleton_edges_ptr = out.decoded_core_skeleton_edges.data();
            }
            else if (!packed_core_skeletons)
            {
                out.core_spqr.skeleton_edges_ptr =
                    reinterpret_cast<const SkeletonEdge *>(core_skel_edges.data);
            }
            out.core_spqr.skeleton_edges_len =
                require_u32(core_skel_edge_count, error,
                            "SP-reduction core skeleton edge count exceeds u32", ok);
            out.core_spqr.node_mapping_offsets_ptr = core_map_offsets.data;
            out.core_spqr.node_mapping_offsets_len = n + 1u;
            out.core_spqr.node_mapping_ptr = core_mapping.data;
            out.core_spqr.node_mapping_len = require_u32(
                core_mapping.size, error, "SP-reduction core mapping count exceeds u32", ok);
            out.core_spqr.skeleton_num_nodes_ptr = core_skel_node_counts.data;
            out.core_spqr.skeleton_num_nodes_len = n;
            if (!ok)
                return false;
            out.has_core_spqr = true;
        }

        if (stats.fully_sp_reducible == 0 && stats.core_edges_count != 0 && !out.has_core_spqr)
        {
            return reduction_fail(error, "SP-reduction residual core tree is missing");
        }
        // A map from input nodes to core nodes (what is left after series parallel reduction) is optional.
        // Without it, the stored core_nodes list is used directly

        out.snapshot.macros_ptr = out.tree.macros_ptr;
        out.snapshot.macros_len = out.tree.macros_len;
        out.snapshot.children_ptr = out.tree.children_ptr;
        out.snapshot.children_len = out.tree.children_len;
        out.snapshot.core_edges_ptr = out.tree.core_edges_ptr;
        out.snapshot.core_edges_len = out.tree.core_edges_len;
        out.snapshot.core_nodes_ptr = out.tree.core_nodes_ptr;
        out.snapshot.core_nodes_len = out.tree.core_nodes_len;
        out.snapshot.input_endpoints_ptr = out.tree.input_endpoints_ptr;
        out.snapshot.input_endpoints_len = out.tree.input_endpoints_len;
        out.snapshot.stats = out.tree.stats;
        out.snapshot.core_spqr = out.has_core_spqr ? &out.core_spqr : nullptr;
        out.snapshot.core_node_inv_ptr = out.core_node_inv;
        out.snapshot.core_node_inv_len = out.core_node_inv_len;
        out.snapshot.packed_macros_ptr =
            packed ? reinterpret_cast<const SpCompressPackedNode *>(packed_nodes.data) : nullptr;
        out.snapshot.packed_macros16_ptr =
            packed16 ? reinterpret_cast<const SpCompressPackedNode16 *>(packed_nodes16.data)
                     : nullptr;
        out.snapshot.packed_children_ptr =
            packed ? reinterpret_cast<const SpCompressPackedChildRef *>(packed_children.data)
                   : nullptr;
        out.snapshot.packed_core_edges_ptr =
            packed ? reinterpret_cast<const SpCompressPackedCoreEdge *>(packed_core_edges.data)
                   : nullptr;
        out.snapshot.packed_sp_reduction_u31 = packed ? 1u : 0u;
        out.snapshot.packed_sp_reduction_node_kind_bit = packed16 ? 1u : 0u;

        return true;
    }

    bool bind_mapped_sp_reduction_snapshot(const SpqrBlockView &block,
                                           MappedSpReductionSnapshot &out, std::string *error)
    {
        return bind_mapped_sp_reduction_snapshot(block, SpReductionInputCatalogView{}, out, error);
    }

    bool bind_owned_sp_reduction_snapshot(const SpqrTreeBlockData &block,
                                          const SpReductionInputCatalogView &input_catalog,
                                          MappedSpReductionSnapshot &out, std::string *error,
                                          bool materialize_wide_tree)
    {
        out = MappedSpReductionSnapshot{};
        if (block.sp_reduction_stats.size() != 1u)
        {
            return reduction_fail(error, "SP-reduction stats count");
        }
        const auto &stats = block.sp_reduction_stats.front();
        const std::uint32_t *input_endpoints = block.sp_reduction_input_endpoints.data();
        std::uint64_t input_endpoints_len = block.sp_reduction_input_endpoints.size();
        const std::uint32_t *input_edge_ids = block.sp_reduction_input_edge_ids.data();
        std::uint64_t input_edge_ids_len = block.sp_reduction_input_edge_ids.size();
        bool implicit_dense_edge_ids = false;
        if (block.external_input_endpoints)
        {
            input_endpoints = input_catalog.endpoints;
            input_endpoints_len = input_catalog.endpoints_len;
        }
        if (block.external_input_edge_ids)
        {
            input_edge_ids = input_catalog.edge_ids;
            input_edge_ids_len = input_catalog.edge_ids_len;
            implicit_dense_edge_ids = input_catalog.implicit_dense_edge_ids;
        }
        const bool packed = block.packed_sp_reduction_u31;
        const bool packed16 = block.packed_sp_reduction_node_kind_bit;
        const std::uint64_t node_count = packed
                                             ? (packed16 ? block.packed_sp_reduction_nodes16.size()
                                                         : block.packed_sp_reduction_nodes.size())
                                             : block.sp_reduction_nodes.size();
        const std::uint64_t child_count =
            packed ? block.packed_sp_reduction_children.size() : block.sp_reduction_children.size();
        const std::uint64_t core_edge_count = packed ? block.packed_sp_reduction_core_edges.size()
                                                     : block.sp_reduction_core_edges.size();
        if ((packed && (!block.sp_reduction_nodes.empty() || !block.sp_reduction_children.empty() ||
                        !block.sp_reduction_core_edges.empty())) ||
            (packed16 && !block.packed_sp_reduction_nodes.empty()) ||
            (!packed16 && !block.packed_sp_reduction_nodes16.empty()) ||
            (!packed && (!block.packed_sp_reduction_nodes.empty() ||
                         !block.packed_sp_reduction_children.empty() ||
                         !block.packed_sp_reduction_core_edges.empty())))
        {
            return reduction_fail(error, "owned SP-reduction mixes packed and wide columns");
        }
        if (stats.input_edges != block.input_edge_count || stats.macro_count != node_count ||
            stats.core_nodes != block.sp_reduction_core_nodes.size() ||
            stats.core_edges_count != core_edge_count ||
            input_endpoints_len != 2u * block.input_edge_count ||
            input_edge_ids_len != block.input_edge_count ||
            (input_endpoints_len != 0u && input_endpoints == nullptr) ||
            (!implicit_dense_edge_ids && input_edge_ids_len != 0u && input_edge_ids == nullptr) ||
            (stats.fully_sp_reducible != 0u && stats.fully_sp_reducible != 1u))
        {
            return reduction_fail(error, "owned SP-reduction column widths");
        }
        if (implicit_dense_edge_ids &&
            (input_edge_ids != nullptr ||
             (input_edge_ids_len != 0u &&
              input_catalog.edge_id_begin >
                  static_cast<std::uint64_t>(invalid_id) - input_edge_ids_len)))
        {
            return reduction_fail(error,
                                  "owned SP-reduction implicit dense edge-id range is invalid");
        }

        const auto decode_packed_child = [](std::uint32_t child) noexcept
        {
            return (child & 0x80000000u) != 0u
                       ? SP_COMPRESS_TAG_BIT | static_cast<std::uint64_t>(child & 0x7fffffffu)
                       : static_cast<std::uint64_t>(child);
        };
        if (packed && materialize_wide_tree)
        {
            out.decoded_nodes.reserve(static_cast<std::size_t>(node_count));
            for (std::uint64_t i = 0; i < node_count; ++i)
            {
                if (packed16)
                {
                    const auto &in = block.packed_sp_reduction_nodes16[i];
                    if (in.children_offset > child_count ||
                        in.children_count > child_count - in.children_offset)
                    {
                        return reduction_fail(error, "owned packed16 SP-reduction child range");
                    }
                    const std::uint8_t kind = (in.kind_left & 0x80000000u) != 0u
                                                  ? SP_COMPRESS_KIND_PARALLEL
                                                  : SP_COMPRESS_KIND_SERIES;
                    out.decoded_nodes.push_back({kind,
                                                 {0, 0, 0},
                                                 in.kind_left & 0x7fffffffu,
                                                 in.right,
                                                 in.children_offset,
                                                 in.children_count});
                }
                else
                {
                    const auto &in = block.packed_sp_reduction_nodes[i];
                    if (in.kind != SP_COMPRESS_KIND_SERIES && in.kind != SP_COMPRESS_KIND_PARALLEL)
                    {
                        return reduction_fail(error, "owned packed SP-reduction node kind");
                    }
                    if (in.children_offset > child_count ||
                        in.children_count > child_count - in.children_offset)
                    {
                        return reduction_fail(error, "owned packed SP-reduction child range");
                    }
                    out.decoded_nodes.push_back({in.kind,
                                                 {0, 0, 0},
                                                 in.left,
                                                 in.right,
                                                 in.children_offset,
                                                 in.children_count});
                }
            }
            out.decoded_children.reserve(static_cast<std::size_t>(child_count));
            for (const auto child32 : block.packed_sp_reduction_children)
            {
                const std::uint64_t child = decode_packed_child(child32);
                if (!child_ref_ok(child, block.input_edge_count, node_count))
                {
                    return reduction_fail(error, "owned packed SP-reduction child reference");
                }
                out.decoded_children.push_back(child);
            }
            out.decoded_core_edges.reserve(static_cast<std::size_t>(core_edge_count));
            for (const auto &in : block.packed_sp_reduction_core_edges)
            {
                const std::uint64_t child = decode_packed_child(in.child);
                if (!child_ref_ok(child, block.input_edge_count, node_count))
                {
                    return reduction_fail(error, "owned packed SP-reduction core child reference");
                }
                out.decoded_core_edges.push_back({in.source, in.target, child});
            }
            out.tree.macros_ptr = out.decoded_nodes.data();
            out.tree.children_ptr = out.decoded_children.data();
            out.tree.core_edges_ptr = out.decoded_core_edges.data();
        }
        else if (!packed)
        {
            out.tree.macros_ptr =
                reinterpret_cast<const SpCompressNode *>(block.sp_reduction_nodes.data());
            out.tree.children_ptr =
                reinterpret_cast<const SpCompressChildRef *>(block.sp_reduction_children.data());
            out.tree.core_edges_ptr =
                reinterpret_cast<const SpCompressCoreEdge *>(block.sp_reduction_core_edges.data());
        }
        out.tree.macros_len = node_count;
        out.tree.children_len = child_count;
        out.tree.core_edges_len = core_edge_count;
        out.tree.core_nodes_ptr = block.sp_reduction_core_nodes.data();
        out.tree.core_nodes_len = block.sp_reduction_core_nodes.size();
        out.tree.input_endpoints_ptr = input_endpoints;
        out.tree.input_endpoints_len = input_endpoints_len;
        out.tree.stats = convert_stats(stats);

        if (block.sp_reduction_core_node_inv.size() > std::numeric_limits<std::uint32_t>::max())
        {
            return reduction_fail(error, "owned SP-reduction core inverse exceeds u32");
        }
        out.core_node_inv = block.sp_reduction_core_node_inv.data();
        out.core_node_inv_len = static_cast<std::uint32_t>(block.sp_reduction_core_node_inv.size());

        if (block.sp_reduction_core_tree_header.size() > 1u)
        {
            return reduction_fail(error, "owned SP-reduction core tree header count");
        }
        if (!block.sp_reduction_core_tree_header.empty())
        {
            const auto &header = block.sp_reduction_core_tree_header.front();
            const std::uint32_t n = header.node_count;
            if (n == 0u || header.root >= n ||
                block.sp_reduction_core_tree_node_types.size() != n ||
                block.sp_reduction_core_tree_node_parents.size() != n ||
                block.sp_reduction_core_tree_child_offsets.size() !=
                    static_cast<std::size_t>(n) + 1u ||
                block.sp_reduction_core_tree_skeleton_offsets.size() !=
                    static_cast<std::size_t>(n) + 1u ||
                block.sp_reduction_core_tree_mapping_offsets.size() !=
                    static_cast<std::size_t>(n) + 1u ||
                block.sp_reduction_core_tree_skeleton_node_counts.size() != n ||
                block.sp_reduction_core_tree_children.size() >
                    std::numeric_limits<std::uint32_t>::max() ||
                (block.packed_core_spqr_edges_u31
                     ? (block.packed_core_spqr_edges_u22_26
                            ? block.packed16_sp_reduction_core_tree_skeleton_edges.size()
                            : block.packed_sp_reduction_core_tree_skeleton_edges.size())
                     : block.sp_reduction_core_tree_skeleton_edges.size()) >
                    std::numeric_limits<std::uint32_t>::max() ||
                block.sp_reduction_core_tree_mappings.size() >
                    std::numeric_limits<std::uint32_t>::max())
            {
                return reduction_fail(error, "owned SP-reduction core tree columns");
            }
            out.core_spqr.root = header.root;
            out.core_spqr.node_count = n;
            out.core_spqr.node_types_ptr = block.sp_reduction_core_tree_node_types.data();
            out.core_spqr.node_parents_ptr = block.sp_reduction_core_tree_node_parents.data();
            out.core_spqr.children_offsets_ptr = block.sp_reduction_core_tree_child_offsets.data();
            out.core_spqr.children_offsets_len = n + 1u;
            out.core_spqr.children_ptr = block.sp_reduction_core_tree_children.data();
            out.core_spqr.children_len =
                static_cast<std::uint32_t>(block.sp_reduction_core_tree_children.size());
            out.core_spqr.skeleton_offsets_ptr =
                block.sp_reduction_core_tree_skeleton_offsets.data();
            out.core_spqr.skeleton_offsets_len = n + 1u;
            const std::size_t core_skeleton_edge_count =
                block.packed_core_spqr_edges_u31
                    ? (block.packed_core_spqr_edges_u22_26
                           ? block.packed16_sp_reduction_core_tree_skeleton_edges.size()
                           : block.packed_sp_reduction_core_tree_skeleton_edges.size())
                    : block.sp_reduction_core_tree_skeleton_edges.size();
            out.core_spqr.packed_skeleton_edges_ptr =
                block.packed_core_spqr_edges_u31
                    ? (block.packed_core_spqr_edges_u22_26
                           ? nullptr
                           : reinterpret_cast<const SpCompressPackedSkeletonEdge *>(
                                 block.packed_sp_reduction_core_tree_skeleton_edges.data()))
                    : nullptr;
            out.core_spqr.packed_skeleton_edges_u31 = block.packed_core_spqr_edges_u31 ? 1u : 0u;
            out.core_spqr.packed_skeleton_edges16_ptr =
                block.packed_core_spqr_edges_u22_26
                    ? reinterpret_cast<const SpCompressPackedSkeletonEdge16 *>(
                          block.packed16_sp_reduction_core_tree_skeleton_edges.data())
                    : nullptr;
            out.core_spqr.packed_skeleton_edges_u22_26 =
                block.packed_core_spqr_edges_u22_26 ? 1u : 0u;
            if (block.packed_core_spqr_edges_u31 && materialize_wide_tree)
            {
                out.decoded_core_skeleton_edges.resize(core_skeleton_edge_count);
                for (std::uint32_t owner = 0; owner != n; ++owner)
                {
                    const std::uint32_t begin =
                        block.sp_reduction_core_tree_skeleton_offsets[owner];
                    const std::uint32_t end =
                        block.sp_reduction_core_tree_skeleton_offsets[owner + 1u];
                    for (std::uint32_t i = begin; i != end; ++i)
                    {
                        SkeletonEdge edge{};
                        std::uint32_t payload = 0, virtual_id = invalid_id;
                        std::uint32_t aux = invalid_id;
                        if (block.packed_core_spqr_edges_u22_26)
                        {
                            const auto &in =
                                block.packed16_sp_reduction_core_tree_skeleton_edges[i];
                            if (!in.reserved_zero())
                                return reduction_fail(error, "owned packed16 core reserved bits");
                            edge.src = in.source();
                            edge.dst = in.target();
                            payload = in.payload();
                            virtual_id = in.virtual_id();
                            aux = in.aux();
                        }
                        else
                        {
                            const auto &in = block.packed_sp_reduction_core_tree_skeleton_edges[i];
                            edge.src = in.source;
                            edge.dst = in.target;
                            payload = in.payload;
                            virtual_id = in.virtual_id;
                            aux = in.aux;
                        }
                        if ((payload & 0x80000000u) == 0u)
                        {
                            if (virtual_id != invalid_id || aux != invalid_id)
                            {
                                return reduction_fail(
                                    error, "owned packed core real-edge auxiliary value");
                            }
                            edge.real_edge = payload;
                            edge.virtual_id = invalid_id;
                            edge.twin_tree_node = invalid_id;
                            edge.twin_edge_idx = invalid_id;
                        }
                        else
                        {
                            edge.real_edge = invalid_id;
                            edge.virtual_id = virtual_id;
                            edge.twin_tree_node = payload & 0x7fffffffu;
                            edge.twin_edge_idx = aux;
                            if (edge.virtual_id == invalid_id || edge.twin_tree_node >= n)
                            {
                                return reduction_fail(error,
                                                      "owned packed core twin node is invalid");
                            }
                            const auto &parents = block.sp_reduction_core_tree_node_parents;
                            if (parents[owner] != edge.twin_tree_node &&
                                parents[edge.twin_tree_node] != owner)
                            {
                                return reduction_fail(
                                    error, "owned packed core virtual edge is not a tree arc");
                            }
                        }
                        out.decoded_core_skeleton_edges[i] = edge;
                    }
                }
                out.core_spqr.skeleton_edges_ptr = out.decoded_core_skeleton_edges.data();
            }
            else if (!block.packed_core_spqr_edges_u31)
            {
                out.core_spqr.skeleton_edges_ptr = reinterpret_cast<const SkeletonEdge *>(
                    block.sp_reduction_core_tree_skeleton_edges.data());
            }
            out.core_spqr.skeleton_edges_len = static_cast<std::uint32_t>(core_skeleton_edge_count);
            out.core_spqr.node_mapping_offsets_ptr =
                block.sp_reduction_core_tree_mapping_offsets.data();
            out.core_spqr.node_mapping_offsets_len = n + 1u;
            out.core_spqr.node_mapping_ptr = block.sp_reduction_core_tree_mappings.data();
            out.core_spqr.node_mapping_len =
                static_cast<std::uint32_t>(block.sp_reduction_core_tree_mappings.size());
            out.core_spqr.skeleton_num_nodes_ptr =
                block.sp_reduction_core_tree_skeleton_node_counts.data();
            out.core_spqr.skeleton_num_nodes_len = n;
            out.has_core_spqr = true;
        }
        if (stats.fully_sp_reducible == 0u && stats.core_edges_count != 0u && !out.has_core_spqr)
        {
            return reduction_fail(error, "owned SP-reduction core tree missing");
        }

        out.snapshot.macros_ptr = out.tree.macros_ptr;
        out.snapshot.macros_len = out.tree.macros_len;
        out.snapshot.children_ptr = out.tree.children_ptr;
        out.snapshot.children_len = out.tree.children_len;
        out.snapshot.core_edges_ptr = out.tree.core_edges_ptr;
        out.snapshot.core_edges_len = out.tree.core_edges_len;
        out.snapshot.core_nodes_ptr = out.tree.core_nodes_ptr;
        out.snapshot.core_nodes_len = out.tree.core_nodes_len;
        out.snapshot.input_endpoints_ptr = out.tree.input_endpoints_ptr;
        out.snapshot.input_endpoints_len = out.tree.input_endpoints_len;
        out.snapshot.stats = out.tree.stats;
        out.snapshot.core_spqr = out.has_core_spqr ? &out.core_spqr : nullptr;
        out.snapshot.core_node_inv_ptr = out.core_node_inv;
        out.snapshot.core_node_inv_len = out.core_node_inv_len;
        out.snapshot.packed_macros_ptr = packed ? reinterpret_cast<const SpCompressPackedNode *>(
                                                      block.packed_sp_reduction_nodes.data())
                                                : nullptr;
        out.snapshot.packed_macros16_ptr = packed16
                                               ? reinterpret_cast<const SpCompressPackedNode16 *>(
                                                     block.packed_sp_reduction_nodes16.data())
                                               : nullptr;
        out.snapshot.packed_children_ptr = packed
                                               ? reinterpret_cast<const SpCompressPackedChildRef *>(
                                                     block.packed_sp_reduction_children.data())
                                               : nullptr;
        out.snapshot.packed_core_edges_ptr =
            packed ? reinterpret_cast<const SpCompressPackedCoreEdge *>(
                         block.packed_sp_reduction_core_edges.data())
                   : nullptr;
        out.snapshot.packed_sp_reduction_u31 = packed ? 1u : 0u;
        out.snapshot.packed_sp_reduction_node_kind_bit = packed16 ? 1u : 0u;
        return true;
    }

    bool bind_owned_sp_reduction_snapshot(const SpqrTreeBlockData &block,
                                          MappedSpReductionSnapshot &out, std::string *error)
    {
        return bind_owned_sp_reduction_snapshot(block, SpReductionInputCatalogView{}, out, error);
    }

}

// Opens a partition index file with mmap and gives views of its sections.
namespace spqr_partition_index
{
    namespace
    {

        constexpr std::array<char, 8> file_magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'P', 'I'};
        constexpr std::array<char, 8> directory_magic = {'B', 'F', 'S', 'P', 'D', 'I', 'R', 'X'};
        constexpr std::uint32_t outer_v4 = format_version;
        constexpr std::uint32_t header_size = 72;
        constexpr std::uint32_t directory_header_size = 40;
        constexpr std::uint32_t shard_header_size = 16;
        constexpr std::uint32_t shard_entry_size = 48;
        constexpr std::uint32_t section_entry_size = 24;

        static_assert(outer_v4 == 4, "MappedOuterV4Index is tied to outer-v4 partition files");

        std::runtime_error error(const std::string &path, std::string_view what)
        {
            return std::runtime_error(std::string(what) + ": " + path);
        }

        std::runtime_error system_error(const std::string &path, std::string_view what)
        {
            return std::runtime_error(std::string(what) + ": " + path + ": " +
                                      std::strerror(errno));
        }

        bool is_little_endian() noexcept
        {
            const std::uint16_t value = 1;
            return *reinterpret_cast<const std::uint8_t *>(&value) == 1;
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const std::string &path,
                                  std::string_view what)
        {
            if (left > std::numeric_limits<std::uint64_t>::max() - right)
            {
                throw error(path, what);
            }
            return left + right;
        }

        std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const std::string &path,
                                  std::string_view what)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                throw error(path, what);
            }
            return left * right;
        }

        std::size_t as_size(std::uint64_t value, const std::string &path, std::string_view what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                throw error(path, what);
            }
            return static_cast<std::size_t>(value);
        }

        void require_span(std::uint64_t whole_size, std::uint64_t offset, std::uint64_t size,
                          const std::string &path, std::string_view what)
        {
            if (offset > whole_size || size > whole_size - offset)
            {
                throw error(path, what);
            }
        }

        std::uint32_t read_u32_at(const std::uint8_t *data, std::uint64_t whole_size,
                                  std::uint64_t offset, const std::string &path,
                                  std::string_view what)
        {
            require_span(whole_size, offset, sizeof(std::uint32_t), path, what);
            const std::uint8_t *bytes = data + static_cast<std::size_t>(offset);
            return static_cast<std::uint32_t>(bytes[0]) |
                   (static_cast<std::uint32_t>(bytes[1]) << 8u) |
                   (static_cast<std::uint32_t>(bytes[2]) << 16u) |
                   (static_cast<std::uint32_t>(bytes[3]) << 24u);
        }

        std::uint64_t read_u64_at(const std::uint8_t *data, std::uint64_t whole_size,
                                  std::uint64_t offset, const std::string &path,
                                  std::string_view what)
        {
            require_span(whole_size, offset, sizeof(std::uint64_t), path, what);
            const std::uint8_t *bytes = data + static_cast<std::size_t>(offset);
            std::uint64_t value = 0;
            for (std::size_t i = 0; i != sizeof(std::uint64_t); ++i)
            {
                value |= static_cast<std::uint64_t>(bytes[i]) << (i * 8u);
            }
            return value;
        }

        ShardCounts read_counts_at(const std::uint8_t *data, std::uint64_t whole_size,
                                   std::uint64_t offset, const std::string &path,
                                   std::string_view what)
        {
            ShardCounts counts;
            counts.nodes = read_u64_at(data, whole_size, offset, path, what);
            counts.edges = read_u64_at(data, whole_size, offset + 8u, path, what);
            counts.components = read_u64_at(data, whole_size, offset + 16u, path, what);
            counts.blocks = read_u64_at(data, whole_size, offset + 24u, path, what);
            return counts;
        }

        bool magic_equals(const std::uint8_t *data, std::uint64_t whole_size, std::uint64_t offset,
                          const std::array<char, 8> &magic, const std::string &path,
                          std::string_view what)
        {
            require_span(whole_size, offset, magic.size(), path, what);
            return std::memcmp(data + static_cast<std::size_t>(offset), magic.data(),
                               magic.size()) == 0;
        }

        std::uint64_t shard_total_size(std::uint64_t mapping_count, std::uint64_t payload_size,
                                       const std::string &path)
        {
            const std::uint64_t mapping_size =
                checked_mul(mapping_count, sizeof(std::uint64_t), path,
                            "partition index mapping size overflow");
            return checked_add(checked_add(shard_header_size, mapping_size, path,
                                           "partition index shard size overflow"),
                               payload_size, path, "partition index shard size overflow");
        }

        struct PayloadRange
        {
            std::uint64_t offset = 0;
            std::uint64_t size = 0;
        };

        std::runtime_error mapped_views_error(const std::string &path, std::string_view what)
        {
            return std::runtime_error(std::string("invalid mapped partition views: ") +
                                      std::string(what) + ": " + path);
        }

        template <class T>
        T load_pod(MappedOuterV4Index::ByteSpan payload, std::uint64_t offset,
                   const std::string &path, std::string_view what)
        {
            require_span(payload.size, offset, sizeof(T), path, what);
            T value{};
            std::memcpy(&value, payload.data + as_size(offset, path, what), sizeof(value));
            return value;
        }

        void require_aligned(const void *pointer, std::size_t alignment, const std::string &path,
                             std::string_view what)
        {
            if (reinterpret_cast<std::uintptr_t>(pointer) % alignment != 0)
            {
                throw mapped_views_error(path, what);
            }
        }

        bool read_spqr_view_shard_index(const std::string &path,
                                        const MappedOuterV4Index::MappedSection &,
                                        MappedOuterV4Index::ByteSpan payload,
                                        std::uint64_t &shard_index)
        {
            using namespace spqr_view;
            const auto preamble =
                load_pod<SpqrViewPreambleDisk>(payload, 0, path, "SPQRVIEW preamble bounds");
            if (preamble.magic != magic || preamble.version != spqr_view::format_version)
            {
                throw mapped_views_error(path, "SPQRVIEW preamble");
            }
            if (preamble.header_offset < sizeof(SpqrViewPreambleDisk) ||
                preamble.header_offset > payload.size ||
                payload.size - preamble.header_offset < sizeof(SpqrViewHeaderDisk))
            {
                throw mapped_views_error(path, "SPQRVIEW header bounds");
            }
            const std::uint8_t *header_bytes =
                payload.data + as_size(preamble.header_offset, path, "SPQRVIEW header offset");
            require_aligned(header_bytes, alignof(SpqrViewHeaderDisk), path,
                            "SPQRVIEW header alignment");
            const auto header = load_pod<SpqrViewHeaderDisk>(payload, preamble.header_offset, path,
                                                             "SPQRVIEW header bounds");
            if (header.magic != magic || header.version != spqr_view::format_version ||
                header.header_bytes != sizeof(SpqrViewHeaderDisk))
            {
                throw mapped_views_error(path, "SPQRVIEW header");
            }
            if (checked_add(preamble.header_offset, header.total_bytes, path,
                            "SPQRVIEW total size overflow") != payload.size)
            {
                throw mapped_views_error(path, "SPQRVIEW total size");
            }
            shard_index = header.shard_index;
            return true;
        }

        bool read_topology_view_shard_index(const std::string &path,
                                            const MappedOuterV4Index::MappedSection &,
                                            MappedOuterV4Index::ByteSpan payload,
                                            std::uint64_t &shard_index)
        {
            using namespace topology_view;
            struct TopologyViewHeaderPrefix
            {
                std::array<char, 8> magic{};
                std::uint32_t version = 0;
                std::uint32_t header_bytes = 0;
                std::uint64_t total_bytes = 0;
                std::uint64_t shard_index = 0;
            };
            const auto preamble =
                load_pod<TopologyViewPreambleDisk>(payload, 0, path, "TOPOLOGY preamble bounds");
            const bool supported_version = preamble.version == topology_view::format_version ||
                                           preamble.version == topology_view::format_version_v3 ||
                                           preamble.version == topology_view::format_version_v1;
            if (preamble.magic != magic || !supported_version)
            {
                throw mapped_views_error(path, "TOPOLOGY preamble");
            }
            if (preamble.header_offset < sizeof(TopologyViewPreambleDisk) ||
                preamble.header_offset > payload.size ||
                payload.size - preamble.header_offset < sizeof(TopologyViewHeaderPrefix))
            {
                throw mapped_views_error(path, "TOPOLOGY header bounds");
            }
            const std::uint8_t *header_bytes =
                payload.data + as_size(preamble.header_offset, path, "TOPOLOGY header offset");
            require_aligned(header_bytes, alignof(TopologyViewHeaderDisk), path,
                            "TOPOLOGY header alignment");
            const auto header = load_pod<TopologyViewHeaderPrefix>(
                payload, preamble.header_offset, path, "TOPOLOGY header prefix bounds");
            if (header.magic != magic || header.version != preamble.version ||
                header.total_bytes != payload.size ||
                header.header_bytes > payload.size - preamble.header_offset ||
                header.header_bytes < sizeof(TopologyViewHeaderPrefix))
            {
                throw mapped_views_error(path, "TOPOLOGY header");
            }
            if ((preamble.version == topology_view::format_version ||
                 preamble.version == topology_view::format_version_v3) &&
                header.header_bytes != sizeof(TopologyViewHeaderDisk))
            {
                throw mapped_views_error(path, "TOPOLOGY header");
            }
            shard_index = header.shard_index;
            return true;
        }

        spqr_view::SpqrView bind_spqr_view_for_shard(
            const MappedOuterV4Index &index, const MappedOuterV4Index::MappedSection &section,
            const MappedOuterV4Index::MappedShard &shard, std::uint64_t expected_shard_index)
        {
            const auto payload = index.section_payload(section);
            std::uint64_t observed_shard_index = 0;
            read_spqr_view_shard_index(index.path(), section, payload, observed_shard_index);
            if (observed_shard_index != expected_shard_index)
            {
                throw mapped_views_error(index.path(), "SPQRVIEW shard index mismatch");
            }
            spqr_view::SpqrView view =
                spqr_view::SpqrView::bind_shallow(payload.data, payload.size);
            const auto &header = view.header();
            if (header.shard_offset != shard.descriptor.offset ||
                header.shard_size != shard.descriptor.size ||
                header.tree_block_count != shard.descriptor.counts.blocks ||
                (header.flags & ~spqr_view::has_static_tree_flag) != 0)
            {
                throw mapped_views_error(index.path(), "SPQRVIEW shard binding");
            }
            return view;
        }

    }

    std::uint8_t MappedOuterV4Index::ByteSpan::at(std::uint64_t index) const
    {
        if (data == nullptr || index >= size)
        {
            throw std::out_of_range("mapped outer-v4 byte span index");
        }
        return data[static_cast<std::size_t>(index)];
    }

    std::uint64_t MappedOuterV4Index::U64Span::at(std::uint64_t index) const
    {
        if (bytes == nullptr || index >= size)
        {
            throw std::out_of_range("mapped outer-v4 u64 span index");
        }
        if (index > std::numeric_limits<std::uint64_t>::max() / sizeof(std::uint64_t))
        {
            throw std::out_of_range("mapped outer-v4 u64 span byte offset");
        }
        std::uint64_t value = 0;
        std::memcpy(&value, bytes + static_cast<std::size_t>(index * sizeof(std::uint64_t)),
                    sizeof(value));
        return value;
    }

    struct MappedOuterV4Index::SectionLookupCache
    {
        struct Entry
        {
            SectionType type;
            std::vector<std::size_t> ordinals;
        };
        std::mutex mutex;
        std::vector<Entry> entries;
    };

    MappedOuterV4Index::MappedOuterV4Index(const std::string &path)
        : section_lookup_cache_(std::make_shared<SectionLookupCache>()), path_(path)
    {
        if (!is_little_endian())
        {
            throw error(path_, "partition mmap reader requires a little-endian host");
        }

        int flags = O_RDONLY;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        fd_ = ::open(path_.c_str(), flags);
        if (fd_ == -1)
            throw system_error(path_, "cannot open partition index for mmap");

        try
        {
            const int current_fd_flags = ::fcntl(fd_, F_GETFD);
            if (current_fd_flags == -1 ||
                ::fcntl(fd_, F_SETFD, current_fd_flags | FD_CLOEXEC) == -1)
            {
                throw system_error(path_, "cannot set close-on-exec on partition index");
            }

            struct stat st;
            if (::fstat(fd_, &st) != 0)
            {
                throw system_error(path_, "cannot stat partition index for mmap");
            }
            if (!S_ISREG(st.st_mode))
            {
                throw error(path_, "partition index is not a regular file");
            }
            if (st.st_size < 0)
            {
                throw error(path_, "partition index has invalid size");
            }
            file_size_ = static_cast<std::uint64_t>(st.st_size);
            mapping_size_ = as_size(file_size_, path_, "partition index is too large to map");
            if (mapping_size_ == 0)
                throw error(path_, "partition index is empty");

            void *mapped = ::mmap(nullptr, mapping_size_, PROT_READ, MAP_SHARED, fd_, 0);
            if (mapped == MAP_FAILED)
            {
                throw system_error(path_, "cannot mmap partition index");
            }
            data_ = static_cast<const std::uint8_t *>(mapped);
            parse_outer_v4();
        }
        catch (...)
        {
            close();
            throw;
        }
    }

    MappedOuterV4Index::~MappedOuterV4Index()
    {
        close();
    }

    MappedOuterV4Index::MappedOuterV4Index(MappedOuterV4Index &&other) noexcept
    {
        *this = std::move(other);
    }

    MappedOuterV4Index &MappedOuterV4Index::operator=(MappedOuterV4Index &&other) noexcept
    {
        if (this == &other)
            return *this;
        close();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        data_ = other.data_;
        mapping_size_ = other.mapping_size_;
        file_size_ = other.file_size_;
        directory_offset_ = other.directory_offset_;
        global_counts_ = other.global_counts_;
        shards_ = std::move(other.shards_);
        sections_ = std::move(other.sections_);
        section_lookup_cache_ = std::move(other.section_lookup_cache_);

        other.fd_ = -1;
        other.data_ = nullptr;
        other.mapping_size_ = 0;
        other.file_size_ = 0;
        other.directory_offset_ = 0;
        other.global_counts_ = {};
        return *this;
    }

    void MappedOuterV4Index::close() noexcept
    {
        if (data_ != nullptr)
        {
            ::munmap(const_cast<std::uint8_t *>(data_), mapping_size_);
            data_ = nullptr;
        }
        mapping_size_ = 0;
        file_size_ = 0;
        directory_offset_ = 0;
        global_counts_ = {};
        shards_.clear();
        sections_.clear();
        section_lookup_cache_.reset();
        if (fd_ != -1)
        {
            ::close(fd_);
            fd_ = -1;
        }
    }

    std::uint64_t MappedOuterV4Index::shard_count() const noexcept
    {
        return static_cast<std::uint64_t>(shards_.size());
    }

    std::uint64_t MappedOuterV4Index::section_count() const noexcept
    {
        return static_cast<std::uint64_t>(sections_.size());
    }

    const MappedOuterV4Index::MappedShard &
    MappedOuterV4Index::shard(std::uint64_t shard_index) const
    {
        if (shard_index >= shards_.size())
        {
            throw error(path_, "partition index shard is outside table");
        }
        return shards_[static_cast<std::size_t>(shard_index)];
    }

    const MappedOuterV4Index::MappedSection &
    MappedOuterV4Index::section(std::uint64_t section_index) const
    {
        if (section_index >= sections_.size())
        {
            throw error(path_, "partition index section is outside directory");
        }
        return sections_[static_cast<std::size_t>(section_index)];
    }

    MappedOuterV4Index::U64Span MappedOuterV4Index::shard_mapping(std::uint64_t shard_index) const
    {
        return shard_mapping(shard(shard_index));
    }

    MappedOuterV4Index::U64Span MappedOuterV4Index::shard_mapping(const MappedShard &shard) const
    {
        require_open();
        if (shard.mapping_count == 0)
            return {};
        span_at(shard.mapping_offset, checked_mul(shard.mapping_count, sizeof(std::uint64_t), path_,
                                                  "partition index mapping size overflow"));
        return {data_ + static_cast<std::size_t>(shard.mapping_offset), shard.mapping_count};
    }

    MappedOuterV4Index::ByteSpan MappedOuterV4Index::shard_payload(std::uint64_t shard_index) const
    {
        return shard_payload(shard(shard_index));
    }

    MappedOuterV4Index::ByteSpan MappedOuterV4Index::shard_payload(const MappedShard &shard) const
    {
        return span_at(shard.payload_offset, shard.payload_size);
    }

    MappedOuterV4Index::ByteSpan
    MappedOuterV4Index::section_payload(std::uint64_t section_index) const
    {
        return section_payload(section(section_index));
    }

    MappedOuterV4Index::ByteSpan
    MappedOuterV4Index::section_payload(const MappedSection &section) const
    {
        return span_at(section.descriptor.offset, section.descriptor.size);
    }

    const MappedOuterV4Index::MappedSection *
    MappedOuterV4Index::find_unique_section(const SectionType &type) const
    {
        const MappedSection *found = nullptr;
        for (const MappedSection &section : sections_)
        {
            if (section.descriptor.type != type)
                continue;
            if (found != nullptr)
            {
                throw error(path_, "partition index has duplicate section type");
            }
            found = &section;
        }
        return found;
    }

    const MappedOuterV4Index::MappedSection *MappedOuterV4Index::find_indexed_section_for_shard(
        const SectionType &type, std::uint64_t shard_index,
        const SectionShardIndexCallback &read_shard_index) const
    {
        require_open();
        if (!read_shard_index)
            throw std::invalid_argument("mapped outer-v4 section shard-index callback is empty");
        if (shard_index >= shards_.size())
            throw error(path_, "requested section shard index is outside shard table");
        // the cache lives as long as the mapping, and close and reopen clears it
        std::lock_guard<std::mutex> lock(section_lookup_cache_->mutex);
        constexpr auto absent = std::numeric_limits<std::size_t>::max();
        for (const auto &entry : section_lookup_cache_->entries)
        {
            if (entry.type != type)
                continue;
            const auto ordinal = entry.ordinals[shard_index];
            return ordinal == absent ? nullptr : &sections_[ordinal];
        }
        SectionLookupCache::Entry entry{type, std::vector<std::size_t>(shards_.size(), absent)};
        for (std::size_t ordinal = 0; ordinal != sections_.size(); ++ordinal)
        {
            const auto &section = sections_[ordinal];
            if (section.descriptor.type != type)
                continue;
            std::uint64_t owner = 0;
            if (!read_shard_index(section, section_payload(section), owner))
                continue;
            if (owner >= shards_.size())
                throw error(path_, "partition index section shard index is outside shard table");
            if (entry.ordinals[owner] != absent)
                throw error(path_, "partition index has duplicate section for shard");
            entry.ordinals[owner] = ordinal;
        }
        // only add the entry after decoding worked
        const auto ordinal = entry.ordinals[shard_index];
        section_lookup_cache_->entries.push_back(std::move(entry));
        return ordinal == absent ? nullptr : &sections_[ordinal];
    }

    std::uint32_t MappedOuterV4Index::read_u32(ByteSpan bytes, std::uint64_t offset,
                                               const char *context)
    {
        const std::string label = context == nullptr ? "mapped outer-v4 u32" : context;
        if (bytes.data == nullptr || offset > bytes.size ||
            sizeof(std::uint32_t) > bytes.size - offset)
        {
            throw std::runtime_error(label + ": out-of-bounds u32 read");
        }
        return read_u32_at(bytes.data, bytes.size, offset, label, "mapped outer-v4 u32 read");
    }

    std::uint64_t MappedOuterV4Index::read_u64(ByteSpan bytes, std::uint64_t offset,
                                               const char *context)
    {
        const std::string label = context == nullptr ? "mapped outer-v4 u64" : context;
        if (bytes.data == nullptr || offset > bytes.size ||
            sizeof(std::uint64_t) > bytes.size - offset)
        {
            throw std::runtime_error(label + ": out-of-bounds u64 read");
        }
        return read_u64_at(bytes.data, bytes.size, offset, label, "mapped outer-v4 u64 read");
    }

    void MappedOuterV4Index::parse_outer_v4()
    {
        if (file_size_ < checked_add(header_size, directory_header_size, path_,
                                     "partition index minimum size overflow"))
        {
            throw error(path_, "partition index is too short");
        }
        if (!magic_equals(data_, file_size_, 0, file_magic, path_,
                          "cannot read partition index header"))
        {
            throw error(path_, "not an outer-v4 partitioned .spqri file");
        }
        const std::uint32_t version =
            read_u32_at(data_, file_size_, 8, path_, "cannot read partition index version");
        if (version != outer_v4)
        {
            throw error(path_, "unsupported partition index outer version");
        }
        const std::uint32_t observed_header_size =
            read_u32_at(data_, file_size_, 12, path_, "cannot read partition index header size");
        if (observed_header_size != header_size)
        {
            throw error(path_, "unsupported partition index header");
        }

        global_counts_.nodes =
            read_u64_at(data_, file_size_, 16, path_, "cannot read global node count");
        global_counts_.edges =
            read_u64_at(data_, file_size_, 24, path_, "cannot read global edge count");
        global_counts_.components =
            read_u64_at(data_, file_size_, 32, path_, "cannot read global component count");
        global_counts_.blocks =
            read_u64_at(data_, file_size_, 40, path_, "cannot read global block count");
        const std::uint64_t shard_count =
            read_u64_at(data_, file_size_, 48, path_, "cannot read shard count");
        const std::uint64_t section_count =
            read_u64_at(data_, file_size_, 56, path_, "cannot read section count");
        directory_offset_ = read_u64_at(data_, file_size_, 64, path_,
                                        "cannot read partition index directory offset");

        if (directory_offset_ < header_size || directory_offset_ > file_size_)
        {
            throw error(path_, "partition index directory is outside file");
        }

        const std::uint64_t shard_entries_size = checked_mul(
            shard_count, shard_entry_size, path_, "partition index shard directory size overflow");
        const std::uint64_t section_entries_size =
            checked_mul(section_count, section_entry_size, path_,
                        "partition index section directory size overflow");
        const std::uint64_t directory_size =
            checked_add(directory_header_size,
                        checked_add(shard_entries_size, section_entries_size, path_,
                                    "partition index directory size overflow"),
                        path_, "partition index directory size overflow");
        if (checked_add(directory_offset_, directory_size, path_,
                        "partition index directory bounds overflow") != file_size_)
        {
            throw error(path_, "partition index directory does not end at file end");
        }

        if (!magic_equals(data_, file_size_, directory_offset_, directory_magic, path_,
                          "cannot read partition index directory"))
        {
            throw error(path_, "invalid partition index directory");
        }
        if (read_u32_at(data_, file_size_, directory_offset_ + 8u, path_,
                        "cannot read partition index directory version") != outer_v4)
        {
            throw error(path_, "unsupported partition index directory version");
        }
        if (read_u32_at(data_, file_size_, directory_offset_ + 12u, path_,
                        "cannot read partition index directory header size") !=
            directory_header_size)
        {
            throw error(path_, "unsupported partition index directory header");
        }
        if (read_u32_at(data_, file_size_, directory_offset_ + 16u, path_,
                        "cannot read shard directory entry size") != shard_entry_size)
        {
            throw error(path_, "unsupported partition index shard directory entry");
        }
        if (read_u32_at(data_, file_size_, directory_offset_ + 20u, path_,
                        "cannot read section directory entry size") != section_entry_size)
        {
            throw error(path_, "unsupported partition index section directory entry");
        }
        if (read_u64_at(data_, file_size_, directory_offset_ + 24u, path_,
                        "cannot read shard directory count") != shard_count)
        {
            throw error(path_, "partition index shard count mismatch");
        }
        if (read_u64_at(data_, file_size_, directory_offset_ + 32u, path_,
                        "cannot read section directory count") != section_count)
        {
            throw error(path_, "partition index section count mismatch");
        }

        shards_.reserve(as_size(shard_count, path_, "too many shards"));
        sections_.reserve(as_size(section_count, path_, "too many sections"));

        std::uint64_t cursor = checked_add(directory_offset_, directory_header_size, path_,
                                           "partition index directory cursor overflow");
        for (std::uint64_t i = 0; i != shard_count; ++i)
        {
            require_span(file_size_, cursor, shard_entry_size, path_,
                         "cannot read shard directory entry");
            MappedShard shard;
            shard.descriptor.offset =
                read_u64_at(data_, file_size_, cursor, path_, "cannot read shard offset");
            shard.descriptor.size =
                read_u64_at(data_, file_size_, cursor + 8u, path_, "cannot read shard size");
            shard.descriptor.counts =
                read_counts_at(data_, file_size_, cursor + 16u, path_, "cannot read shard counts");
            const std::uint64_t shard_end =
                checked_add(shard.descriptor.offset, shard.descriptor.size, path_,
                            "partition index shard bounds overflow");
            if (shard_end > directory_offset_)
            {
                throw error(path_, "partition index shard is outside payload area");
            }
            if (shard.descriptor.size < shard_header_size)
            {
                throw error(path_, "partition index shard is too short");
            }

            shard.mapping_count = read_u64_at(data_, file_size_, shard.descriptor.offset, path_,
                                              "cannot read shard mapping count");
            shard.payload_size = read_u64_at(data_, file_size_, shard.descriptor.offset + 8u, path_,
                                             "cannot read shard payload size");
            if (shard.mapping_count != shard.descriptor.counts.nodes && shard.mapping_count != 0)
            {
                throw error(path_, "partition index shard mapping count mismatch");
            }
            if (shard.mapping_count == 0)
            {
                if (shard.descriptor.counts.nodes > global_counts_.nodes)
                {
                    throw error(path_, "identity shard is outside global node range");
                }
                shard.identity_mapping = true;
            }
            else if (shard.mapping_count > global_counts_.nodes)
            {
                throw error(path_, "local-to-global mapping exceeds global node count");
            }
            if (shard.descriptor.size !=
                shard_total_size(shard.mapping_count, shard.payload_size, path_))
            {
                throw error(path_, "partition index shard size mismatch");
            }
            shard.mapping_offset = checked_add(shard.descriptor.offset, shard_header_size, path_,
                                               "partition index mapping offset overflow");
            const std::uint64_t mapping_size =
                checked_mul(shard.mapping_count, sizeof(std::uint64_t), path_,
                            "partition index mapping size overflow");
            shard.payload_offset = checked_add(shard.mapping_offset, mapping_size, path_,
                                               "partition index payload offset overflow");
            if (checked_add(shard.payload_offset, shard.payload_size, path_,
                            "partition index payload bounds overflow") != shard_end)
            {
                throw error(path_, "partition index shard payload bounds mismatch");
            }

            shards_.push_back(shard);
            cursor = checked_add(cursor, shard_entry_size, path_,
                                 "partition index directory cursor overflow");
        }

        for (std::uint64_t i = 0; i != section_count; ++i)
        {
            require_span(file_size_, cursor, section_entry_size, path_,
                         "cannot read section directory entry");
            MappedSection section;
            std::memcpy(section.descriptor.type.data(), data_ + static_cast<std::size_t>(cursor),
                        section.descriptor.type.size());
            section.descriptor.offset = read_u64_at(data_, file_size_, cursor + 8u, path_,
                                                    "cannot read partition index section offset");
            section.descriptor.size = read_u64_at(data_, file_size_, cursor + 16u, path_,
                                                  "cannot read partition index section size");
            const std::uint64_t section_end =
                checked_add(section.descriptor.offset, section.descriptor.size, path_,
                            "partition index section bounds overflow");
            if (section_end > directory_offset_)
            {
                throw error(path_, "partition index section is outside payload area");
            }
            sections_.push_back(section);
            cursor = checked_add(cursor, section_entry_size, path_,
                                 "partition index directory cursor overflow");
        }
        if (cursor != file_size_)
        {
            throw error(path_, "partition index directory cursor mismatch");
        }

        std::vector<PayloadRange> ranges;
        ranges.reserve(as_size(checked_add(shard_count, section_count, path_,
                                           "partition index payload range count overflow"),
                               path_, "too many partition index payload ranges"));
        for (const MappedShard &shard : shards_)
        {
            ranges.push_back({shard.descriptor.offset, shard.descriptor.size});
        }
        for (const MappedSection &section : sections_)
        {
            ranges.push_back({section.descriptor.offset, section.descriptor.size});
        }
        std::sort(ranges.begin(), ranges.end(),
                  [](const PayloadRange &left, const PayloadRange &right)
                  {
                      if (left.offset != right.offset)
                          return left.offset < right.offset;
                      return left.size < right.size;
                  });

        std::uint64_t expected_offset = header_size;
        for (const PayloadRange &range : ranges)
        {
            if (range.offset != expected_offset)
            {
                throw error(path_, "partition index payload area is not contiguous");
            }
            expected_offset = checked_add(range.offset, range.size, path_,
                                          "partition index payload bounds overflow");
        }
        if (expected_offset != directory_offset_)
        {
            throw error(path_, "partition index payload area has a gap");
        }
    }

    void MappedOuterV4Index::require_open() const
    {
        if (data_ == nullptr)
            throw error(path_, "partition mmap reader is closed");
    }

    MappedOuterV4Index::ByteSpan MappedOuterV4Index::span_at(std::uint64_t offset,
                                                             std::uint64_t size) const
    {
        require_open();
        require_span(file_size_, offset, size, path_, "mapped outer-v4 span is outside file");
        return {data_ + static_cast<std::size_t>(offset), size};
    }

    MappedPartitionViews::MappedPartitionViews(const std::string &path) : index_(path) {}

    const MappedOuterV4Index::MappedSection *
    MappedPartitionViews::find_spqr_view_section(std::uint64_t shard_index) const
    {
        return index_.find_indexed_section_for_shard(
            spqr_view::spqr_view_section_type, shard_index,
            [this](const MappedOuterV4Index::MappedSection &section,
                   MappedOuterV4Index::ByteSpan section_payload, std::uint64_t &section_shard) {
                return read_spqr_view_shard_index(index_.path(), section, section_payload,
                                                  section_shard);
            });
    }

    const MappedOuterV4Index::MappedSection *
    MappedPartitionViews::find_topology_section(std::uint64_t shard_index) const
    {
        return index_.find_indexed_section_for_shard(
            topology_view::topology_section_type, shard_index,
            [this](const MappedOuterV4Index::MappedSection &section,
                   MappedOuterV4Index::ByteSpan section_payload, std::uint64_t &section_shard) {
                return read_topology_view_shard_index(index_.path(), section, section_payload,
                                                      section_shard);
            });
    }

    MappedPartitionViews::ShardViews
    MappedPartitionViews::bind_shard(std::uint64_t shard_index) const
    {
        const auto &shard = index_.shard(shard_index);
        const MappedOuterV4Index::MappedSection *spqr_section = find_spqr_view_section(shard_index);
        if (spqr_section == nullptr)
        {
            throw mapped_views_error(index_.path(), "missing SPQRVIEW section for shard");
        }
        const MappedOuterV4Index::MappedSection *topology_section =
            find_topology_section(shard_index);
        if (topology_section == nullptr)
        {
            throw mapped_views_error(index_.path(), "missing TOPOLOGY section for shard");
        }

        ShardViews views;
        views.shard = &shard;
        views.spqr_section = spqr_section;
        views.topology_section = topology_section;
        views.spqr = bind_spqr_view_for_shard(index_, *spqr_section, shard, shard_index);
        const auto mapped = index_.mapped_bytes();
        views.topology = topology_view::MappedTopologyView::bind(
            mapped.data, mapped.size, topology_section->descriptor, shard.descriptor, shard_index);
        return views;
    }

    std::optional<MappedPartitionViews::ShardViews>
    MappedPartitionViews::try_bind_shard(std::uint64_t shard_index) const
    {
        index_.shard(shard_index);
        const MappedOuterV4Index::MappedSection *spqr_section = find_spqr_view_section(shard_index);
        const MappedOuterV4Index::MappedSection *topology_section =
            find_topology_section(shard_index);
        if (spqr_section == nullptr || topology_section == nullptr)
            return std::nullopt;
        return bind_shard(shard_index);
    }

}
