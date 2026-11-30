// Writes and reads a partitioned .spqri index, its node names and the links between blocks and cut nodes.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "util/spqr_partition_index.hpp"
#include "util/spqr_partition_views.hpp"

// Writes and reads the partitioned SPQR index file and checks its sections.
namespace spqr_partition_index
{
    namespace
    {

        constexpr std::array<char, 8> file_magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'P', 'I'};
        constexpr std::array<char, 8> directory_magic = {'B', 'F', 'S', 'P', 'D', 'I', 'R', 'X'};
        constexpr std::uint32_t header_size = 72;
        constexpr std::uint32_t directory_header_size = 40;
        constexpr std::uint32_t shard_header_size = 16;
        constexpr std::uint32_t shard_entry_size = 48;
        constexpr std::uint32_t section_entry_size = 24;
        constexpr std::size_t copy_buffer_size = 1u << 20;
        constexpr std::array<char, 8> bfsqri_magic = {'B', 'F', 'S', 'Q', 'R', 'I', 1, 0};
        constexpr std::uint32_t bfsqri_version = 34u;
        constexpr std::uint32_t bfsqri_runtime_magic = 0x31544353u;
        constexpr std::uint32_t bfsqri_runtime_version = 2u;
        constexpr std::uint32_t bfsqri_table_magic = 0x314c4254u;
        constexpr std::uint32_t bfsqri_table_version = 1u;
        constexpr std::uint64_t bfsqri_table_header_size = 16u;
        constexpr std::uint64_t bfsqri_table_entry_size = 40u;
        constexpr std::uint64_t bfsqri_section_offset_entry_offset = 8u;
        constexpr std::uint32_t bfsqri_section_id_zstd_chunk_directory = 3u;
        constexpr std::uint32_t bfsqri_zstd_chunk_directory_magic = 0x3144435au;
        constexpr std::uint64_t bfsqri_zstd_directory_header_size = 24u;
        constexpr std::uint64_t bfsqri_zstd_directory_record_prefix_size = 48u;
        constexpr std::uint64_t bfsqri_zstd_directory_chunk_entry_size = 32u;

        std::runtime_error error(const std::string &path, std::string_view what)
        {
            return std::runtime_error(std::string(what) + ": " + path);
        }

        std::string temporary_path(const std::string &path)
        {
            std::string pattern = path + ".tmp.XXXXXX";
            const int fd = mkstemp(pattern.data());
            if (fd == -1)
                throw error(path, "cannot create temporary partition index");
            close(fd);
            return pattern;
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

        std::uint64_t as_u64(std::size_t value, const std::string &path, std::string_view what)
        {
            if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()))
            {
                throw error(path, what);
            }
            return static_cast<std::uint64_t>(value);
        }

        std::size_t as_size(std::uint64_t value, const std::string &path, std::string_view what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                throw error(path, what);
            }
            return static_cast<std::size_t>(value);
        }

        std::streamoff as_streamoff(std::uint64_t value, const std::string &path,
                                    std::string_view what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
            {
                throw error(path, what);
            }
            return static_cast<std::streamoff>(value);
        }

        void write_bytes(std::ostream &out, const char *data, std::uint64_t size,
                         const std::string &path, std::string_view what)
        {
            while (size != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(size, copy_buffer_size);
                out.write(data, static_cast<std::streamsize>(chunk));
                if (!out)
                    throw error(path, what);
                data += static_cast<std::size_t>(chunk);
                size -= chunk;
            }
        }

        void read_bytes(std::istream &in, char *data, std::uint64_t size, const std::string &path,
                        std::string_view what)
        {
            while (size != 0)
            {
                const std::uint64_t chunk = std::min<std::uint64_t>(size, copy_buffer_size);
                in.read(data, static_cast<std::streamsize>(chunk));
                if (!in)
                    throw error(path, what);
                data += static_cast<std::size_t>(chunk);
                size -= chunk;
            }
        }

#define BF_WRITE_NUMBER(name, type, width)                                                         \
    void name(std::ostream &out, type value, const std::string &path)                              \
    {                                                                                              \
        char bytes[width];                                                                         \
        for (std::size_t i = 0; i != sizeof(bytes); ++i)                                           \
        {                                                                                          \
            bytes[i] = static_cast<char>((value >> (i * 8)) & 0xffu);                              \
        }                                                                                          \
        write_bytes(out, bytes, sizeof(bytes), path, "cannot write partition index");              \
    }

        BF_WRITE_NUMBER(write_u32, std::uint32_t, 4)
        BF_WRITE_NUMBER(write_u64, std::uint64_t, 8)
#undef BF_WRITE_NUMBER

        void write_u64_array(std::ostream &out, const std::uint64_t *values, std::uint64_t count,
                             const std::string &path)
        {
            if (count != 0 && values == nullptr)
            {
                throw error(path, "cannot write partition index mapping");
            }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            write_bytes(out, reinterpret_cast<const char *>(values),
                        checked_mul(count, sizeof(std::uint64_t), path,
                                    "partition index mapping size overflow"),
                        path, "cannot write partition index mapping");
#else
            for (std::uint64_t i = 0; i < count; ++i)
                write_u64(out, values[i], path);
#endif
        }

#define BF_READ_NUMBER(name, type, width)                                                          \
    type name(std::istream &in, const std::string &path, std::string_view what)                    \
    {                                                                                              \
        char bytes[width];                                                                         \
        read_bytes(in, bytes, sizeof(bytes), path, what);                                          \
        type value = 0;                                                                            \
        for (std::size_t i = 0; i != sizeof(bytes); ++i)                                           \
        {                                                                                          \
            value |= static_cast<type>(static_cast<unsigned char>(bytes[i])) << (i * 8);           \
        }                                                                                          \
        return value;                                                                              \
    }

        BF_READ_NUMBER(read_u16, std::uint16_t, 2)
        BF_READ_NUMBER(read_u32, std::uint32_t, 4)
        BF_READ_NUMBER(read_u64, std::uint64_t, 8)
#undef BF_READ_NUMBER

        std::uint8_t read_u8(std::istream &in, const std::string &path, std::string_view what)
        {
            char byte = 0;
            read_bytes(in, &byte, 1, path, what);
            return static_cast<std::uint8_t>(static_cast<unsigned char>(byte));
        }

        std::uint64_t tellp(std::ostream &out, const std::string &path)
        {
            const std::streampos position = out.tellp();
            if (position == std::streampos(-1))
            {
                throw error(path, "cannot determine partition index output position");
            }
            return static_cast<std::uint64_t>(position);
        }

        std::uint64_t tellg(std::istream &in, const std::string &path)
        {
            const std::streampos position = in.tellg();
            if (position == std::streampos(-1))
            {
                throw error(path, "cannot determine partition index input position");
            }
            return static_cast<std::uint64_t>(position);
        }

        void seekp(std::ostream &out, std::uint64_t offset, const std::string &path)
        {
            out.seekp(as_streamoff(offset, path, "partition index offset does not fit stream"),
                      std::ios::beg);
            if (!out)
                throw error(path, "cannot seek partition index output");
        }

        void seekg(std::istream &in, std::uint64_t offset, const std::string &path)
        {
            in.seekg(as_streamoff(offset, path, "partition index offset does not fit stream"),
                     std::ios::beg);
            if (!in)
                throw error(path, "cannot seek partition index input");
        }

        std::uint64_t file_size(std::ifstream &in, const std::string &path)
        {
            in.seekg(0, std::ios::end);
            const std::streampos position = in.tellg();
            if (position == std::streampos(-1))
            {
                throw error(path, "cannot determine partition index size");
            }
            const auto offset = static_cast<std::streamoff>(position);
            if (offset < 0)
                throw error(path, "invalid partition index size");
            in.seekg(0, std::ios::beg);
            if (!in)
                throw error(path, "cannot seek partition index input");
            return static_cast<std::uint64_t>(offset);
        }

        void write_counts(std::ostream &out, const ShardCounts &counts, const std::string &path)
        {
            write_u64(out, counts.nodes, path);
            write_u64(out, counts.edges, path);
            write_u64(out, counts.components, path);
            write_u64(out, counts.blocks, path);
        }

        ShardCounts read_counts(std::istream &in, const std::string &path, std::string_view what)
        {
            ShardCounts counts;
            counts.nodes = read_u64(in, path, what);
            counts.edges = read_u64(in, path, what);
            counts.components = read_u64(in, path, what);
            counts.blocks = read_u64(in, path, what);
            return counts;
        }

        void write_header(std::ostream &out, const GlobalCounts &counts, std::uint64_t shard_count,
                          std::uint64_t section_count, std::uint64_t directory_offset,
                          const std::string &path)
        {
            write_bytes(out, file_magic.data(), file_magic.size(), path,
                        "cannot write partition index header");
            write_u32(out, format_version, path);
            write_u32(out, header_size, path);
            write_u64(out, counts.nodes, path);
            write_u64(out, counts.edges, path);
            write_u64(out, counts.components, path);
            write_u64(out, counts.blocks, path);
            write_u64(out, shard_count, path);
            write_u64(out, section_count, path);
            write_u64(out, directory_offset, path);
        }

        GlobalCounts read_header(std::istream &in, const std::string &path, std::uint32_t &version,
                                 std::uint64_t &shard_count, std::uint64_t &section_count,
                                 std::uint64_t &directory_offset)
        {
            std::array<char, file_magic.size()> magic{};
            read_bytes(in, magic.data(), magic.size(), path, "cannot read partition index header");
            if (magic != file_magic)
                throw error(path, "not a partitioned .spqri file");
            version = read_u32(in, path, "cannot read partition index version");
            if (version != 2 && version != 3 && version != format_version)
            {
                throw error(path, "unsupported partition index version");
            }
            if (read_u32(in, path, "cannot read partition index header size") != header_size)
            {
                throw error(path, "unsupported partition index header");
            }

            GlobalCounts counts;
            counts.nodes = read_u64(in, path, "cannot read global node count");
            counts.edges = read_u64(in, path, "cannot read global edge count");
            counts.components = read_u64(in, path, "cannot read global component count");
            counts.blocks = read_u64(in, path, "cannot read global block count");
            shard_count = read_u64(in, path, "cannot read shard count");
            section_count = read_u64(in, path, "cannot read section count");
            directory_offset = read_u64(in, path, "cannot read partition index directory offset");
            return counts;
        }

        std::uint64_t shard_size(std::uint64_t mapping_count, std::uint64_t payload_size,
                                 const std::string &path)
        {
            const std::uint64_t mapping_size =
                checked_mul(mapping_count, sizeof(std::uint64_t), path,
                            "partition index mapping size overflow");
            return checked_add(checked_add(shard_header_size, mapping_size, path,
                                           "partition index shard size overflow"),
                               payload_size, path, "partition index shard size overflow");
        }

        void check_mapping(const std::vector<std::uint64_t> &local_to_global,
                           const ShardCounts &counts, const GlobalCounts &global_counts,
                           const std::string &path)
        {
            if (as_u64(local_to_global.size(), path, "too many local nodes") != counts.nodes)
            {
                throw error(path, "local-to-global mapping does not match shard node count");
            }
            for (std::uint64_t global_node : local_to_global)
            {
                if (global_node >= global_counts.nodes)
                {
                    throw error(path, "local-to-global mapping is outside global node range");
                }
            }
            detail::require_injective_mapping(local_to_global.data(), counts.nodes,
                                              "duplicate local-to-global mapping",
                                              global_counts.nodes);
        }

        std::ifstream open_input(const std::string &path)
        {
            std::ifstream in(path, std::ios::binary);
            if (!in)
                throw error(path, "cannot open partition index");
            return in;
        }

        void write_directory(std::ostream &out, const std::vector<ShardDescriptor> &shards,
                             const std::vector<SectionDescriptor> &sections,
                             const std::string &path)
        {
            write_bytes(out, directory_magic.data(), directory_magic.size(), path,
                        "cannot write partition index directory");
            write_u32(out, format_version, path);
            write_u32(out, directory_header_size, path);
            write_u32(out, shard_entry_size, path);
            write_u32(out, section_entry_size, path);
            write_u64(out, as_u64(shards.size(), path, "too many shards"), path);
            write_u64(out, as_u64(sections.size(), path, "too many sections"), path);
            for (const ShardDescriptor &shard : shards)
            {
                write_u64(out, shard.offset, path);
                write_u64(out, shard.size, path);
                write_counts(out, shard.counts, path);
            }
            for (const SectionDescriptor &section : sections)
            {
                write_bytes(out, section.type.data(), section.type.size(), path,
                            "cannot write partition index section type");
                write_u64(out, section.offset, path);
                write_u64(out, section.size, path);
            }
        }

        void read_directory_header(std::istream &in, const std::string &path, std::uint32_t version,
                                   std::uint64_t expected_shard_count,
                                   std::uint64_t expected_section_count)
        {
            std::array<char, directory_magic.size()> magic{};
            read_bytes(in, magic.data(), magic.size(), path,
                       "cannot read partition index directory");
            if (magic != directory_magic)
                throw error(path, "invalid partition index directory");
            if (read_u32(in, path, "cannot read partition index directory version") != version)
            {
                throw error(path, "unsupported partition index directory version");
            }
            if (read_u32(in, path, "cannot read partition index directory header size") !=
                directory_header_size)
            {
                throw error(path, "unsupported partition index directory header");
            }
            if (read_u32(in, path, "cannot read shard directory entry size") != shard_entry_size)
            {
                throw error(path, "unsupported partition index shard directory entry");
            }
            if (read_u32(in, path, "cannot read section directory entry size") !=
                section_entry_size)
            {
                throw error(path, "unsupported partition index section directory entry");
            }
            if (read_u64(in, path, "cannot read shard directory count") != expected_shard_count)
            {
                throw error(path, "partition index shard count mismatch");
            }
            if (read_u64(in, path, "cannot read section directory count") != expected_section_count)
            {
                throw error(path, "partition index section count mismatch");
            }
        }

        ShardDescriptor read_descriptor(std::istream &in, const std::string &path)
        {
            ShardDescriptor descriptor;
            descriptor.offset = read_u64(in, path, "cannot read shard offset");
            descriptor.size = read_u64(in, path, "cannot read shard size");
            descriptor.counts = read_counts(in, path, "cannot read shard counts");
            return descriptor;
        }

        SectionDescriptor read_section_descriptor(std::istream &in, const std::string &path)
        {
            SectionDescriptor descriptor;
            read_bytes(in, descriptor.type.data(), descriptor.type.size(), path,
                       "cannot read partition index section type");
            descriptor.offset = read_u64(in, path, "cannot read partition index section offset");
            descriptor.size = read_u64(in, path, "cannot read partition index section size");
            return descriptor;
        }

        void validate_descriptor(const ShardDescriptor &shard, std::uint64_t directory_offset,
                                 const std::string &path)
        {
            const std::uint64_t end = checked_add(shard.offset, shard.size, path,
                                                  "partition index shard bounds overflow");
            if (end > directory_offset)
                throw error(path, "partition index shard is outside payload area");
            if (shard.size < shard_header_size)
            {
                throw error(path, "partition index shard is too short");
            }
        }

        void validate_section_descriptor(const SectionDescriptor &section,
                                         std::uint64_t directory_offset, const std::string &path)
        {
            const std::uint64_t end = checked_add(section.offset, section.size, path,
                                                  "partition index section bounds overflow");
            if (end > directory_offset)
            {
                throw error(path, "partition index section is outside payload area");
            }
        }

        std::uint64_t validate_shard_header(std::istream &in, const ShardDescriptor &descriptor,
                                            std::uint32_t version, const std::string &path)
        {
            seekg(in, descriptor.offset, path);
            const std::uint64_t mapping_count =
                read_u64(in, path, "cannot read shard mapping count");
            const std::uint64_t payload_size = read_u64(in, path, "cannot read shard payload size");
            if (mapping_count != descriptor.counts.nodes && (version < 3 || mapping_count != 0))
            {
                throw error(path, "partition index shard mapping count mismatch");
            }
            if (descriptor.size != shard_size(mapping_count, payload_size, path))
            {
                throw error(path, "partition index shard size mismatch");
            }
            return mapping_count;
        }

        void validate_mapping(std::istream &in, const ShardDescriptor &descriptor,
                              std::uint64_t mapping_count, const GlobalCounts &global_counts,
                              const std::string &path)
        {
            if (mapping_count == 0)
            {
                if (descriptor.counts.nodes > global_counts.nodes)
                {
                    throw error(path, "identity shard is outside global node range");
                }
                return;
            }
            seekg(in,
                  checked_add(descriptor.offset, shard_header_size, path,
                              "partition index mapping offset overflow"),
                  path);
            detail::MappingUniquenessWorkspace values;
            values.reset(mapping_count, global_counts.nodes);
            for (std::uint64_t i = 0; i != mapping_count; ++i)
            {
                const std::uint64_t global_node =
                    read_u64(in, path, "cannot read local-to-global mapping");
                if (global_node >= global_counts.nodes)
                {
                    throw error(path, "local-to-global mapping is outside global node range");
                }
                if (!values.insert(global_node))
                {
                    throw std::runtime_error("duplicate local-to-global mapping");
                }
            }
        }

        std::uint64_t payload_offset(const ShardDescriptor &descriptor, std::uint64_t mapping_count,
                                     const std::string &path)
        {
            const std::uint64_t mapping_size =
                checked_mul(mapping_count, sizeof(std::uint64_t), path,
                            "partition index mapping size overflow");
            return checked_add(checked_add(descriptor.offset, shard_header_size, path,
                                           "partition index payload offset overflow"),
                               mapping_size, path, "partition index payload offset overflow");
        }

        std::uint64_t payload_size(const ShardDescriptor &descriptor, std::uint64_t mapping_count,
                                   const std::string &path)
        {
            return descriptor.size - shard_size(mapping_count, 0, path);
        }

        bool skip_bfsqri_string(std::istream &in, std::uint64_t payload_begin,
                                std::uint64_t payload_bytes, const std::string &path)
        {
            const std::uint64_t size = read_u64(in, path, "cannot read embedded BFSQRI string");
            const std::uint64_t position = tellg(in, path);
            if (position < payload_begin)
                return false;
            const std::uint64_t local_position = position - payload_begin;
            if (local_position > payload_bytes || size > payload_bytes - local_position)
                return false;
            seekg(in, checked_add(position, size, path, "embedded BFSQRI string bounds overflow"),
                  path);
            return true;
        }

        struct BfsqriTableLocation
        {
            std::uint64_t local_offset = 0;
            std::uint64_t absolute_offset = 0;
            std::uint64_t section_count = 0;
        };

        struct BfsqriSectionRebaseEntry
        {
            std::uint32_t id = 0;
            std::uint8_t codec = 0;
            std::uint64_t local_offset = 0;
            std::uint64_t absolute_offset = 0;
            std::uint64_t encoded_size = 0;
            std::uint64_t decoded_size = 0;
        };

        bool inspect_bfsqri_table(std::istream &in, std::uint64_t payload_begin,
                                  std::uint64_t payload_bytes, std::uint64_t header_end_local,
                                  std::uint64_t table_local, std::uint64_t table_absolute,
                                  BfsqriTableLocation &location, const std::string &path)
        {
            if (table_local < header_end_local || table_local > payload_bytes ||
                payload_bytes - table_local < bfsqri_table_header_size)
            {
                return false;
            }
            const std::uint64_t payload_end = checked_add(
                payload_begin, payload_bytes, path, "embedded BFSQRI payload bounds overflow");
            if (table_absolute < payload_begin || table_absolute > payload_end ||
                payload_end - table_absolute < bfsqri_table_header_size ||
                table_absolute - payload_begin != table_local)
            {
                return false;
            }

            seekg(in, table_absolute, path);
            if (read_u32(in, path, "cannot read embedded BFSQRI table magic") !=
                    bfsqri_table_magic ||
                read_u32(in, path, "cannot read embedded BFSQRI table version") !=
                    bfsqri_table_version)
            {
                return false;
            }
            const std::uint64_t section_count =
                read_u64(in, path, "cannot read embedded BFSQRI section count");
            const std::uint64_t table_payload =
                payload_bytes - table_local - bfsqri_table_header_size;
            if (section_count > table_payload / bfsqri_table_entry_size ||
                section_count * bfsqri_table_entry_size != table_payload)
            {
                return false;
            }

            location.local_offset = table_local;
            location.absolute_offset = table_absolute;
            location.section_count = section_count;
            return true;
        }

        void patch_rebased_u64(std::ostream &out, std::uint64_t output_offset,
                               std::uint64_t absolute_value, std::uint64_t payload_begin,
                               std::uint64_t payload_bytes, const std::string &path,
                               std::string_view what)
        {
            if (absolute_value < payload_begin)
                return;
            if (absolute_value - payload_begin > payload_bytes)
                throw error(path, what);
            seekp(out, output_offset, path);
            write_u64(out, absolute_value - payload_begin, path);
        }

        void rebase_embedded_zstd_chunk_directory(std::istream &in,
                                                  const BfsqriSectionRebaseEntry &directory,
                                                  std::uint64_t payload_begin,
                                                  std::uint64_t payload_bytes, std::ostream &out,
                                                  const std::string &path)
        {
            if (directory.encoded_size < bfsqri_zstd_directory_header_size ||
                directory.encoded_size != directory.decoded_size ||
                directory.local_offset > payload_bytes ||
                directory.encoded_size > payload_bytes - directory.local_offset)
            {
                return;
            }

            seekg(in, directory.absolute_offset, path);
            if (read_u32(in, path, "cannot read embedded zstd directory magic") !=
                    bfsqri_zstd_chunk_directory_magic ||
                read_u32(in, path, "cannot read embedded zstd directory version") != 1u)
            {
                return;
            }
            (void)read_u64(in, path, "cannot read embedded zstd directory flags");
            const std::uint64_t record_count =
                read_u64(in, path, "cannot read embedded zstd directory record count");
            std::uint64_t consumed = bfsqri_zstd_directory_header_size;
            if (record_count >
                (directory.encoded_size - consumed) / bfsqri_zstd_directory_record_prefix_size)
            {
                throw error(path, "invalid embedded zstd directory record table");
            }

            for (std::uint64_t record = 0; record != record_count; ++record)
            {
                if (directory.encoded_size - consumed < bfsqri_zstd_directory_record_prefix_size)
                {
                    throw error(path, "invalid embedded zstd directory record");
                }
                const std::uint64_t record_absolute =
                    checked_add(directory.absolute_offset, consumed, path,
                                "embedded zstd directory record overflow");
                const std::uint64_t record_local =
                    checked_add(directory.local_offset, consumed, path,
                                "embedded zstd directory output record overflow");
                seekg(in, record_absolute, path);
                (void)read_u32(in, path, "cannot read embedded zstd directory section id");
                (void)read_u32(in, path, "cannot read embedded zstd directory reserved");
                const std::uint64_t section_absolute =
                    read_u64(in, path, "cannot read embedded zstd directory section offset");
                const std::uint64_t section_encoded_size =
                    read_u64(in, path, "cannot read embedded zstd directory section size");
                (void)read_u64(in, path, "cannot read embedded zstd directory decoded size");
                (void)read_u64(in, path, "cannot read embedded zstd directory target chunk bytes");
                const std::uint64_t chunk_count =
                    read_u64(in, path, "cannot read embedded zstd directory chunk count");
                patch_rebased_u64(out, record_local + 8u, section_absolute, payload_begin,
                                  payload_bytes, path,
                                  "invalid embedded zstd directory section offset");
                const std::uint64_t section_local = section_absolute >= payload_begin
                                                        ? section_absolute - payload_begin
                                                        : section_absolute;
                if (section_local > payload_bytes ||
                    section_encoded_size > payload_bytes - section_local)
                {
                    throw error(path, "invalid embedded zstd directory section bounds");
                }
                consumed += bfsqri_zstd_directory_record_prefix_size;
                if (chunk_count >
                    (directory.encoded_size - consumed) / bfsqri_zstd_directory_chunk_entry_size)
                {
                    throw error(path, "invalid embedded zstd directory chunk table");
                }
                for (std::uint64_t chunk = 0; chunk != chunk_count; ++chunk)
                {
                    const std::uint64_t chunk_absolute_field =
                        checked_add(directory.absolute_offset, consumed, path,
                                    "embedded zstd directory chunk overflow");
                    const std::uint64_t chunk_local_field =
                        checked_add(directory.local_offset, consumed, path,
                                    "embedded zstd directory output chunk overflow");
                    seekg(in, chunk_absolute_field, path);
                    const std::uint64_t chunk_absolute =
                        read_u64(in, path, "cannot read embedded zstd directory chunk offset");
                    const std::uint64_t chunk_encoded_size =
                        read_u64(in, path, "cannot read embedded zstd directory chunk size");
                    patch_rebased_u64(out, chunk_local_field, chunk_absolute, payload_begin,
                                      payload_bytes, path,
                                      "invalid embedded zstd directory chunk offset");
                    const std::uint64_t chunk_local = chunk_absolute >= payload_begin
                                                          ? chunk_absolute - payload_begin
                                                          : chunk_absolute;
                    if (chunk_local < section_local ||
                        chunk_encoded_size > payload_bytes - chunk_local ||
                        chunk_local + chunk_encoded_size > section_local + section_encoded_size)
                    {
                        throw error(path, "invalid embedded zstd directory chunk bounds");
                    }
                    consumed += bfsqri_zstd_directory_chunk_entry_size;
                }
            }
            if (consumed > directory.encoded_size)
            {
                throw error(path, "invalid embedded zstd directory size");
            }
        }

        void rebase_embedded_bfsqri_payload(std::istream &in, std::uint64_t payload_begin,
                                            std::uint64_t payload_bytes, std::ostream &out,
                                            const std::string &path)
        {
            if (payload_bytes < bfsqri_magic.size() + sizeof(std::uint32_t))
                return;

            seekg(in, payload_begin, path);
            std::array<char, bfsqri_magic.size()> magic{};
            read_bytes(in, magic.data(), magic.size(), path, "cannot read embedded BFSQRI magic");
            if (magic != bfsqri_magic)
                return;
            if (read_u32(in, path, "cannot read embedded BFSQRI version") != bfsqri_version)
                return;
            if (!skip_bfsqri_string(in, payload_begin, payload_bytes, path) ||
                !skip_bfsqri_string(in, payload_begin, payload_bytes, path) ||
                !skip_bfsqri_string(in, payload_begin, payload_bytes, path))
            {
                return;
            }
            if (read_u32(in, path, "cannot read embedded BFSQRI runtime magic") !=
                    bfsqri_runtime_magic ||
                read_u32(in, path, "cannot read embedded BFSQRI runtime version") !=
                    bfsqri_runtime_version)
            {
                return;
            }
            (void)read_u64(in, path, "cannot read embedded BFSQRI runtime flags");

            const std::uint64_t table_field_absolute = tellg(in, path);
            const std::uint64_t table_field_local = table_field_absolute - payload_begin;
            const std::uint64_t table_offset =
                read_u64(in, path, "cannot read embedded BFSQRI section table offset");
            const std::uint64_t header_end_local = tellg(in, path) - payload_begin;

            BfsqriTableLocation location;
            if (table_offset <= payload_bytes)
            {
                const std::uint64_t local_table_absolute = checked_add(
                    payload_begin, table_offset, path, "embedded BFSQRI table bounds overflow");
                if (inspect_bfsqri_table(in, payload_begin, payload_bytes, header_end_local,
                                         table_offset, local_table_absolute, location, path))
                {
                    return;
                }
            }
            if (table_offset < payload_begin)
                return;
            const std::uint64_t absolute_table_local = table_offset - payload_begin;
            if (!inspect_bfsqri_table(in, payload_begin, payload_bytes, header_end_local,
                                      absolute_table_local, table_offset, location, path))
            {
                return;
            }

            std::vector<BfsqriSectionRebaseEntry> rebased_sections;
            rebased_sections.reserve(static_cast<std::size_t>(location.section_count));
            seekp(out, table_field_local, path);
            write_u64(out, location.local_offset, path);
            for (std::uint64_t section = 0; section != location.section_count; ++section)
            {
                const std::uint64_t entry_absolute =
                    checked_add(location.absolute_offset,
                                checked_add(bfsqri_table_header_size,
                                            checked_mul(section, bfsqri_table_entry_size, path,
                                                        "embedded BFSQRI table entry overflow"),
                                            path, "embedded BFSQRI table entry overflow"),
                                path, "embedded BFSQRI table entry overflow");
                seekg(in, entry_absolute, path);
                BfsqriSectionRebaseEntry rebased;
                rebased.id = read_u32(in, path, "cannot read embedded BFSQRI section id");
                rebased.codec = read_u8(in, path, "cannot read embedded BFSQRI section codec");
                (void)read_u8(in, path, "cannot read embedded BFSQRI section flags");
                (void)read_u16(in, path, "cannot read embedded BFSQRI section reserved");
                rebased.absolute_offset =
                    read_u64(in, path, "cannot read embedded BFSQRI section offset");
                rebased.encoded_size =
                    read_u64(in, path, "cannot read embedded BFSQRI section size");
                rebased.decoded_size =
                    read_u64(in, path, "cannot read embedded BFSQRI decoded size");
                if (rebased.absolute_offset < payload_begin + header_end_local ||
                    rebased.absolute_offset > location.absolute_offset ||
                    rebased.encoded_size > location.absolute_offset - rebased.absolute_offset)
                {
                    throw error(path, "invalid embedded BFSQRI section offset");
                }
                rebased.local_offset = rebased.absolute_offset - payload_begin;
                const std::uint64_t output_offset_field = checked_add(
                    location.local_offset,
                    checked_add(bfsqri_table_header_size,
                                checked_mul(section, bfsqri_table_entry_size, path,
                                            "embedded BFSQRI output table entry overflow"),
                                path, "embedded BFSQRI output table entry overflow"),
                    path, "embedded BFSQRI output table entry overflow");
                seekp(out,
                      checked_add(output_offset_field, bfsqri_section_offset_entry_offset, path,
                                  "embedded BFSQRI output offset field overflow"),
                      path);
                write_u64(out, rebased.local_offset, path);
                rebased_sections.push_back(rebased);
            }
            for (const BfsqriSectionRebaseEntry &section : rebased_sections)
            {
                if (section.id == bfsqri_section_id_zstd_chunk_directory && section.codec == 0u)
                {
                    rebase_embedded_zstd_chunk_directory(in, section, payload_begin, payload_bytes,
                                                         out, path);
                }
            }
            seekp(out, payload_bytes, path);
        }

    }

    std::uint64_t detail::MappingUniquenessWorkspace::mix(std::uint64_t value) noexcept
    {
        value += 0x9e3779b97f4a7c15ull;
        value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9ull;
        value = (value ^ (value >> 27u)) * 0x94d049bb133111ebull;
        return value ^ (value >> 31u);
    }

    std::size_t detail::MappingUniquenessWorkspace::table_capacity(std::size_t count)
    {
        if (count == 0)
            return 0;
        const std::size_t maximum = std::numeric_limits<std::size_t>::max();
        if (count > maximum - count / 2 - 1)
        {
            throw std::runtime_error("local-to-global mapping is too large");
        }
        const std::size_t required = count + count / 2 + 1;
        std::size_t capacity = 8;
        while (capacity < required)
        {
            if (capacity > maximum / 2)
            {
                throw std::runtime_error("local-to-global mapping is too large");
            }
            capacity *= 2;
        }
        return capacity;
    }

    void detail::MappingUniquenessWorkspace::reset(std::uint64_t count,
                                                   std::uint64_t global_node_count)
    {
        const std::size_t count_size = static_cast<std::size_t>(count);
        if (static_cast<std::uint64_t>(count_size) != count)
        {
            throw std::runtime_error("local-to-global mapping is too large");
        }
        const std::size_t capacity = table_capacity(count_size);

        dense_ = false;
        active_size_ = 0;
        bitmap_node_count_ = 0;
        has_empty_slot_value_ = false;
        if (global_node_count != 0)
        {
            const std::uint64_t word_count_u64 =
                global_node_count / 64u + (global_node_count % 64u != 0);
            const std::size_t word_count = static_cast<std::size_t>(word_count_u64);
            if (static_cast<std::uint64_t>(word_count) == word_count_u64 &&
                word_count <= capacity && word_count <= slots_.max_size())
            {
                slots_.assign(word_count, 0);
                bitmap_node_count_ = global_node_count;
                active_size_ = word_count;
                dense_ = true;
                return;
            }
        }
        if (capacity > slots_.max_size())
        {
            throw std::runtime_error("local-to-global mapping is too large");
        }
        slots_.assign(capacity, std::numeric_limits<std::uint64_t>::max());
        active_size_ = capacity;
    }

    bool detail::MappingUniquenessWorkspace::insert(std::uint64_t value)
    {
        if (dense_)
        {
            if (value >= bitmap_node_count_)
            {
                throw std::runtime_error("local-to-global mapping is outside global node range");
            }
            const std::size_t word = static_cast<std::size_t>(value >> 6u);
            const std::uint64_t bit = std::uint64_t{1} << (value & 63u);
            if ((slots_[word] & bit) != 0)
                return false;
            slots_[word] |= bit;
            return true;
        }

        const auto empty_slot = std::numeric_limits<std::uint64_t>::max();
        if (value == empty_slot)
        {
            if (has_empty_slot_value_)
                return false;
            has_empty_slot_value_ = true;
            return true;
        }
        if (active_size_ == 0)
        {
            throw std::logic_error("mapping uniqueness workspace has zero capacity");
        }
        const std::size_t mask = active_size_ - 1;
        std::size_t slot = static_cast<std::size_t>(mix(value)) & mask;
        for (;;)
        {
            std::uint64_t &current = slots_[slot];
            if (current == empty_slot)
            {
                current = value;
                return true;
            }
            if (current == value)
                return false;
            slot = (slot + 1) & mask;
        }
    }

    void detail::require_injective_mapping(const std::uint64_t *values, std::uint64_t count,
                                           const char *duplicate_error,
                                           std::uint64_t global_node_count)
    {
        if (count != 0 && values == nullptr)
        {
            throw std::runtime_error(duplicate_error);
        }
        MappingUniquenessWorkspace seen;
        seen.reset(count, global_node_count);
        for (std::uint64_t i = 0; i != count; ++i)
        {
            if (!seen.insert(values[static_cast<std::size_t>(i)]))
            {
                throw std::runtime_error(duplicate_error);
            }
        }
    }

    bool is_partitioned(const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            return false;
        std::array<char, file_magic.size()> magic{};
        in.read(magic.data(), magic.size());
        return in.gcount() == static_cast<std::streamsize>(magic.size()) && magic == file_magic;
    }

    Writer::Writer(const std::string &path, GlobalCounts global_counts)
        : path_(path), temporary_path_(temporary_path(path)), global_counts_(global_counts)
    {
        try
        {
            output_.open(temporary_path_, std::ios::binary | std::ios::trunc);
            if (!output_)
                throw error(path_, "cannot create partition index");
            write_header(output_, global_counts_, 0, 0, 0, path_);
        }
        catch (...)
        {
            std::remove(temporary_path_.c_str());
            throw;
        }
    }

    Writer::~Writer()
    {
        if (!finished_)
        {
            output_.close();
            std::remove(temporary_path_.c_str());
        }
    }

    void Writer::write_shard_prefix(const ShardCounts &counts,
                                    const std::vector<std::uint64_t> &local_to_global,
                                    std::uint64_t payload_size)
    {
        if (finished_)
            throw error(path_, "cannot add a shard after finishing partition index");
        if (section_open())
            throw error(path_, "cannot add a shard while a streamed section is open");
        check_mapping(local_to_global, counts, global_counts_, path_);

        ShardDescriptor descriptor;
        descriptor.offset = tellp(output_, path_);
        descriptor.size = shard_size(counts.nodes, payload_size, path_);
        descriptor.counts = counts;
        if (checked_add(descriptor.offset, descriptor.size, path_,
                        "partition index output offset overflow") < descriptor.offset)
        {
            throw error(path_, "partition index output offset overflow");
        }

        write_u64(output_, counts.nodes, path_);
        write_u64(output_, payload_size, path_);
        write_u64_array(output_, local_to_global.data(), counts.nodes, path_);
        shards_.push_back(descriptor);
    }

    void Writer::add_shard(const ShardCounts &counts,
                           const std::vector<std::uint64_t> &local_to_global,
                           const std::vector<std::uint8_t> &payload)
    {
        const std::uint64_t size = as_u64(payload.size(), path_, "payload is too large");
        write_shard_prefix(counts, local_to_global, size);
        if (!payload.empty())
        {
            write_bytes(output_, reinterpret_cast<const char *>(payload.data()), size, path_,
                        "cannot write shard payload");
        }
    }

    void Writer::add_shard(const ShardCounts &counts,
                           const std::vector<std::uint64_t> &local_to_global, std::istream &payload,
                           std::uint64_t size)
    {
        write_shard_prefix(counts, local_to_global, size);
        std::array<char, copy_buffer_size> buffer{};
        std::uint64_t remaining = size;
        while (remaining != 0)
        {
            const std::uint64_t chunk = std::min<std::uint64_t>(remaining, buffer.size());
            payload.read(buffer.data(), static_cast<std::streamsize>(chunk));
            if (!payload)
                throw error(path_, "cannot read shard payload input");
            write_bytes(output_, buffer.data(), chunk, path_, "cannot write shard payload");
            remaining -= chunk;
        }
    }

    void Writer::add_shard(const ShardCounts &counts,
                           const std::vector<std::uint64_t> &local_to_global,
                           const std::function<void(std::ostream &)> &write_payload)
    {
        add_shard(counts, local_to_global.data(),
                  as_u64(local_to_global.size(), path_, "too many local nodes"), write_payload);
    }

    void Writer::add_shard(const ShardCounts &counts, const std::uint64_t *local_to_global,
                           std::uint64_t mapping_count,
                           const std::function<void(std::ostream &)> &write_payload)
    {
        add_mapped_shard(counts, local_to_global, mapping_count, write_payload);
    }

    void Writer::add_compact_mapping_shard(const ShardCounts &counts,
                                           const std::vector<std::uint32_t> &local_to_global,
                                           const std::function<void(std::ostream &)> &write_payload)
    {
        add_mapped_shard(counts, local_to_global.data(), local_to_global.size(), write_payload);
    }

    template <class Node>
    void Writer::add_mapped_shard(const ShardCounts &counts, const Node *local_to_global,
                                  std::uint64_t mapping_count,
                                  const std::function<void(std::ostream &)> &write_payload)
    {
        if (finished_)
            throw error(path_, "cannot add a shard after finishing partition index");
        if (section_open())
            throw error(path_, "cannot add a shard while a streamed section is open");
        if (mapping_count != counts.nodes || (mapping_count != 0 && local_to_global == nullptr))
        {
            throw error(path_, "local-to-global mapping does not match shard node count");
        }
        if constexpr (sizeof(Node) == sizeof(std::uint64_t))
        {
            for (std::uint64_t i = 0; i < mapping_count; ++i)
                if (local_to_global[i] >= global_counts_.nodes)
                    throw error(path_, "local-to-global mapping is outside global node range");
            detail::require_injective_mapping(local_to_global, mapping_count,
                                              "duplicate local-to-global mapping",
                                              global_counts_.nodes);
        }
        else
        {
            detail::MappingUniquenessWorkspace seen;
            seen.reset(mapping_count, global_counts_.nodes);
            for (std::uint64_t i = 0; i < mapping_count; ++i)
            {
                const auto global = local_to_global[i];
                if (global >= global_counts_.nodes)
                    throw error(path_, "local-to-global mapping is outside global node range");
                if (!seen.insert(global))
                    throw std::runtime_error("duplicate local-to-global mapping");
            }
        }

        ShardDescriptor descriptor;
        descriptor.offset = tellp(output_, path_);
        descriptor.counts = counts;
        write_u64(output_, counts.nodes, path_);
        const std::uint64_t size_field = tellp(output_, path_);
        write_u64(output_, 0, path_);
        if constexpr (sizeof(Node) == sizeof(std::uint64_t))
        {
            write_u64_array(output_, local_to_global, mapping_count, path_);
        }
        else
        {
            std::array<std::uint64_t, 8192> words;
            for (std::uint64_t begin = 0; begin < mapping_count;)
            {
                const auto count = std::min<std::uint64_t>(words.size(), mapping_count - begin);
                std::copy_n(local_to_global + begin, count, words.begin());
                write_u64_array(output_, words.data(), count, path_);
                begin += count;
            }
        }
        const std::uint64_t payload_begin = tellp(output_, path_);
        write_payload(output_);
        if (!output_)
            throw error(path_, "cannot write shard payload");
        const std::uint64_t end = tellp(output_, path_);
        if (end < payload_begin)
        {
            throw error(path_, "shard payload writer moved before its payload");
        }
        const std::uint64_t payload_size = end - payload_begin;
        descriptor.size = shard_size(mapping_count, payload_size, path_);

        seekp(output_, size_field, path_);
        write_u64(output_, payload_size, path_);
        seekp(output_, end, path_);
        shards_.push_back(descriptor);
    }

    void Writer::add_identity_shard(const ShardCounts &counts,
                                    const std::function<void(std::ostream &)> &write_payload)
    {
        if (finished_)
            throw error(path_, "cannot add a shard after finishing partition index");
        if (section_open())
            throw error(path_, "cannot add a shard while a streamed section is open");
        if (counts.nodes > global_counts_.nodes)
        {
            throw error(path_, "identity shard is outside global node range");
        }

        ShardDescriptor descriptor;
        descriptor.offset = tellp(output_, path_);
        descriptor.counts = counts;
        write_u64(output_, 0, path_);
        const std::uint64_t size_field = tellp(output_, path_);
        write_u64(output_, 0, path_);
        const std::uint64_t payload_begin = tellp(output_, path_);
        write_payload(output_);
        if (!output_)
            throw error(path_, "cannot write shard payload");
        const std::uint64_t end = tellp(output_, path_);
        if (end < payload_begin)
        {
            throw error(path_, "shard payload writer moved before its payload");
        }
        const std::uint64_t payload_size = end - payload_begin;
        descriptor.size = shard_size(0, payload_size, path_);

        seekp(output_, size_field, path_);
        write_u64(output_, payload_size, path_);
        seekp(output_, end, path_);
        shards_.push_back(descriptor);
    }

    void Writer::copy_empty_shard(const Reader &source, std::uint64_t shard_index)
    {
        if (finished_)
            throw error(path_, "cannot add a shard after finishing partition index");
        if (section_open())
            throw error(path_, "cannot add a shard while a streamed section is open");
        if (source.global_counts_.nodes != global_counts_.nodes)
        {
            throw error(path_, "copied shard global node count differs");
        }
        const auto &original = source.shard_descriptor(shard_index);
        auto input = open_input(source.path_);
        const auto mapping_count =
            validate_shard_header(input, original, source.version_, source.path_);
        if (payload_size(original, mapping_count, source.path_) != 0)
        {
            throw error(source.path_, "cannot copy a nonempty legacy shard payload");
        }
        if (mapping_count == 0 && original.counts.nodes > global_counts_.nodes)
        {
            throw error(source.path_, "identity shard is outside global node range");
        }

        ShardDescriptor copied = original;
        copied.offset = tellp(output_, path_);
        write_u64(output_, mapping_count, path_);
        write_u64(output_, 0, path_);
        detail::MappingUniquenessWorkspace unique;
        unique.reset(mapping_count, global_counts_.nodes);
        std::array<char, copy_buffer_size> buffer{};
        std::uint64_t remaining = mapping_count;
        while (remaining != 0)
        {
            const auto count =
                std::min<std::uint64_t>(remaining, buffer.size() / sizeof(std::uint64_t));
            const auto bytes = count * sizeof(std::uint64_t);
            read_bytes(input, buffer.data(), bytes, source.path_, "cannot read shard mapping");
            for (std::uint64_t i = 0; i != count; ++i)
            {
                std::uint64_t value = 0;
                for (unsigned byte = 0; byte != 8; ++byte)
                {
                    value |= static_cast<std::uint64_t>(static_cast<unsigned char>(
                                 buffer[static_cast<std::size_t>(i * 8 + byte)]))
                             << (byte * 8);
                }
                if (value >= global_counts_.nodes)
                {
                    throw error(source.path_,
                                "local-to-global mapping is outside global node range");
                }
                if (!unique.insert(value))
                {
                    throw error(source.path_, "duplicate local-to-global mapping");
                }
            }
            write_bytes(output_, buffer.data(), bytes, path_, "cannot copy shard mapping");
            remaining -= count;
        }
        shards_.push_back(copied);
    }

    void Writer::add_section(const SectionType &type, const std::vector<std::uint8_t> &payload)
    {
        const std::uint64_t size = as_u64(payload.size(), path_, "section is too large");
        add_section(type,
                    [&](std::ostream &out)
                    {
                        if (!payload.empty())
                        {
                            write_bytes(out, reinterpret_cast<const char *>(payload.data()), size,
                                        path_, "cannot write partition index section");
                        }
                    });
    }

    void Writer::add_section(const SectionType &type, std::istream &payload, std::uint64_t size)
    {
        add_section(type,
                    [&](std::ostream &out)
                    {
                        std::array<char, copy_buffer_size> buffer{};
                        std::uint64_t remaining = size;
                        while (remaining != 0)
                        {
                            const std::uint64_t chunk =
                                std::min<std::uint64_t>(remaining, buffer.size());
                            payload.read(buffer.data(), static_cast<std::streamsize>(chunk));
                            if (!payload)
                                throw error(path_, "cannot read partition index section input");
                            write_bytes(out, buffer.data(), chunk, path_,
                                        "cannot write partition index section");
                            remaining -= chunk;
                        }
                    });
    }

    void Writer::add_section(const SectionType &type,
                             const std::function<void(std::ostream &)> &write_payload)
    {
        const SectionType topview = {'T', 'O', 'P', 'V', 'I', 'E', 'W', 0};
        const SectionType ubview = {'U', 'B', 'V', 'I', 'E', 'W', 0, 0};
        if (type == topview || type == ubview)
            throw error(path_, "persisted bubble result sections are forbidden");
        if (finished_)
            throw error(path_, "cannot add a section after finishing partition index");
        if (section_open())
            throw error(path_, "cannot add a section while a streamed section is open");
        SectionDescriptor descriptor;
        descriptor.type = type;
        descriptor.offset = tellp(output_, path_);
        write_payload(output_);
        if (!output_)
            throw error(path_, "cannot write partition index section");
        const std::uint64_t end = tellp(output_, path_);
        if (end < descriptor.offset)
            throw error(path_, "partition index section size overflow");
        descriptor.size = end - descriptor.offset;
        sections_.push_back(descriptor);
    }

    namespace
    {
        // Placeholder size of a section that is still open. Never a real size
        constexpr std::uint64_t open_section_size = std::numeric_limits<std::uint64_t>::max();
    }

    bool Writer::section_open() const noexcept
    {
        return !sections_.empty() && sections_.back().size == open_section_size;
    }

    std::ostream &Writer::begin_section(const SectionType &type)
    {
        const SectionType topview = {'T', 'O', 'P', 'V', 'I', 'E', 'W', 0};
        const SectionType ubview = {'U', 'B', 'V', 'I', 'E', 'W', 0, 0};
        if (type == topview || type == ubview)
            throw error(path_, "persisted bubble result sections are forbidden");
        if (finished_)
            throw error(path_, "cannot add a section after finishing partition index");
        if (section_open())
            throw error(path_, "a streamed section is already open");
        SectionDescriptor descriptor;
        descriptor.type = type;
        descriptor.offset = tellp(output_, path_);
        descriptor.size = open_section_size;
        sections_.push_back(descriptor);
        return output_;
    }

    void Writer::end_section()
    {
        if (finished_ || !section_open())
            throw error(path_, "no streamed section is open");
        if (!output_)
            throw error(path_, "cannot write partition index section");
        const std::uint64_t end = tellp(output_, path_);
        auto &descriptor = sections_.back();
        if (end < descriptor.offset || end - descriptor.offset == open_section_size)
            throw error(path_, "partition index section size overflow");
        descriptor.size = end - descriptor.offset;
    }

    void Writer::patch(std::uint64_t offset, const void *data, std::uint64_t size)
    {
        if (finished_)
            throw error(path_, "cannot patch a finished partition index");
        if (size != 0 && data == nullptr)
            throw error(path_, "cannot patch from null data");
        const std::uint64_t end = tellp(output_, path_);
        if (offset > end || size > end - offset)
        {
            throw error(path_, "partition index patch is outside written payload");
        }
        seekp(output_, offset, path_);
        if (size != 0)
        {
            write_bytes(output_, static_cast<const char *>(data), size, path_,
                        "cannot patch partition index");
        }
        seekp(output_, end, path_);
    }

    void Writer::set_global_counts(GlobalCounts counts)
    {
        if (finished_)
            throw error(path_, "cannot change counts after finishing partition index");
        if (counts.nodes < global_counts_.nodes)
            throw error(path_, "cannot shrink global node count");
        global_counts_ = counts;
    }

    void Writer::finish()
    {
        if (finished_)
            throw error(path_, "partition index is already finished");
        if (section_open())
            throw error(path_, "cannot finish while a streamed section is open");
        const std::uint64_t directory_offset = tellp(output_, path_);
        write_directory(output_, shards_, sections_, path_);
        seekp(output_, 0, path_);
        write_header(output_, global_counts_, as_u64(shards_.size(), path_, "too many shards"),
                     as_u64(sections_.size(), path_, "too many sections"), directory_offset, path_);
        output_.flush();
        if (!output_)
            throw error(path_, "cannot finish partition index");
        output_.close();
        if (output_.fail())
            throw error(path_, "cannot close partition index");
        if (std::rename(temporary_path_.c_str(), path_.c_str()) != 0)
        {
            throw error(path_, "cannot publish partition index");
        }
        finished_ = true;
    }

    bool Writer::finished() const noexcept
    {
        return finished_;
    }

    const std::vector<ShardDescriptor> &Writer::shards() const noexcept
    {
        return shards_;
    }

    Reader::Reader(const std::string &path) : path_(path)
    {
        std::ifstream in = open_input(path_);
        const std::uint64_t size = file_size(in, path_);
        if (size < header_size + directory_header_size)
        {
            throw error(path_, "partition index is too short");
        }

        std::uint64_t shard_count = 0;
        std::uint64_t section_count = 0;
        std::uint64_t directory_offset = 0;
        global_counts_ =
            read_header(in, path_, version_, shard_count, section_count, directory_offset);
        if (directory_offset < header_size || directory_offset > size)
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
        if (checked_add(directory_offset, directory_size, path_,
                        "partition index directory bounds overflow") != size)
        {
            throw error(path_, "partition index directory does not end at file end");
        }

        seekg(in, directory_offset, path_);
        read_directory_header(in, path_, version_, shard_count, section_count);
        shards_.reserve(as_size(shard_count, path_, "too many shards"));
        sections_.reserve(as_size(section_count, path_, "too many sections"));
        for (std::uint64_t i = 0; i != shard_count; ++i)
        {
            ShardDescriptor descriptor = read_descriptor(in, path_);
            validate_descriptor(descriptor, directory_offset, path_);
            shards_.push_back(descriptor);
        }
        for (std::uint64_t i = 0; i != section_count; ++i)
        {
            SectionDescriptor descriptor = read_section_descriptor(in, path_);
            validate_section_descriptor(descriptor, directory_offset, path_);
            sections_.push_back(descriptor);
        }
        std::uint64_t expected_offset = header_size;
        std::size_t shard = 0, section = 0;
        while (shard != shards_.size() || section != sections_.size())
        {
            const bool use_shard =
                section == sections_.size() ||
                (shard != shards_.size() && shards_[shard].offset < sections_[section].offset);
            const std::uint64_t offset =
                use_shard ? shards_[shard].offset : sections_[section].offset;
            const std::uint64_t span_size =
                use_shard ? shards_[shard++].size : sections_[section++].size;
            if (offset != expected_offset)
            {
                throw error(path_, "partition index payload area is not contiguous");
            }
            expected_offset =
                checked_add(offset, span_size, path_, "partition index payload bounds overflow");
        }
        if (expected_offset != directory_offset)
        {
            throw error(path_, "partition index payload area has a gap");
        }

        for (const ShardDescriptor &descriptor : shards_)
        {
            validate_shard_header(in, descriptor, version_, path_);
        }
    }

    const GlobalCounts &Reader::global_counts() const noexcept
    {
        return global_counts_;
    }

    const std::vector<ShardDescriptor> &Reader::shards() const noexcept
    {
        return shards_;
    }

    const std::vector<SectionDescriptor> &Reader::sections() const noexcept
    {
        return sections_;
    }

    const ShardDescriptor &Reader::shard_descriptor(std::uint64_t shard_index) const
    {
        if (shard_index >= shards_.size())
            throw error(path_, "partition index shard is outside table");
        return shards_[static_cast<std::size_t>(shard_index)];
    }

    const SectionDescriptor &Reader::section_descriptor(std::uint64_t section_index) const
    {
        if (section_index >= sections_.size())
        {
            throw error(path_, "partition index section is outside directory");
        }
        return sections_[static_cast<std::size_t>(section_index)];
    }

    Shard Reader::read_shard(std::uint64_t shard_index) const
    {
        const ShardDescriptor &descriptor = shard_descriptor(shard_index);
        std::ifstream in = open_input(path_);
        const std::uint64_t mapping_count = validate_shard_header(in, descriptor, version_, path_);
        seekg(in,
              checked_add(descriptor.offset, shard_header_size, path_,
                          "partition index mapping offset overflow"),
              path_);

        Shard shard;
        shard.counts = descriptor.counts;
        shard.identity_mapping = mapping_count == 0;
        if (shard.identity_mapping)
        {
            if (descriptor.counts.nodes > global_counts_.nodes)
            {
                throw error(path_, "identity shard is outside global node range");
            }
            shard.local_to_global.resize(
                as_size(descriptor.counts.nodes, path_, "too many local nodes"));
            for (std::uint64_t node = 0; node < descriptor.counts.nodes; ++node)
            {
                shard.local_to_global[static_cast<std::size_t>(node)] = node;
            }
        }
        else
        {
            shard.local_to_global.resize(as_size(mapping_count, path_, "too many local nodes"));
            for (std::uint64_t &global_node : shard.local_to_global)
            {
                global_node = read_u64(in, path_, "cannot read local-to-global mapping");
                if (global_node >= global_counts_.nodes)
                {
                    throw error(path_, "local-to-global mapping is outside global node range");
                }
            }
            detail::require_injective_mapping(shard.local_to_global.data(), mapping_count,
                                              "duplicate local-to-global mapping",
                                              global_counts_.nodes);
        }

        const std::uint64_t size = payload_size(descriptor, mapping_count, path_);
        shard.payload.resize(as_size(size, path_, "shard payload is too large"));
        if (!shard.payload.empty())
        {
            read_bytes(in, reinterpret_cast<char *>(shard.payload.data()), size, path_,
                       "cannot read shard payload");
        }
        return shard;
    }

    Section Reader::read_section(std::uint64_t section_index) const
    {
        const SectionDescriptor &descriptor = section_descriptor(section_index);
        std::ifstream in = open_input(path_);
        seekg(in, descriptor.offset, path_);

        Section section;
        section.type = descriptor.type;
        section.payload.resize(as_size(descriptor.size, path_, "section is too large"));
        if (!section.payload.empty())
        {
            read_bytes(in, reinterpret_cast<char *>(section.payload.data()), descriptor.size, path_,
                       "cannot read partition index section");
        }
        return section;
    }

    void Reader::copy_payload(std::uint64_t shard_index, std::ostream &out) const
    {
        const ShardDescriptor &descriptor = shard_descriptor(shard_index);
        std::ifstream in = open_input(path_);
        const std::uint64_t mapping_count = validate_shard_header(in, descriptor, version_, path_);
        validate_mapping(in, descriptor, mapping_count, global_counts_, path_);
        const std::uint64_t begin = payload_offset(descriptor, mapping_count, path_);
        const std::uint64_t size = payload_size(descriptor, mapping_count, path_);
        seekg(in, begin, path_);

        std::array<char, copy_buffer_size> buffer{};
        std::uint64_t remaining = size;
        while (remaining != 0)
        {
            const std::uint64_t chunk = std::min<std::uint64_t>(remaining, buffer.size());
            read_bytes(in, buffer.data(), chunk, path_, "cannot read shard payload");
            write_bytes(out, buffer.data(), chunk, path_, "cannot copy shard payload");
            remaining -= chunk;
        }
        rebase_embedded_bfsqri_payload(in, begin, size, out, path_);
    }

    void Reader::copy_section(std::uint64_t section_index, std::ostream &out) const
    {
        const SectionDescriptor &descriptor = section_descriptor(section_index);
        std::ifstream in = open_input(path_);
        seekg(in, descriptor.offset, path_);

        std::array<char, copy_buffer_size> buffer{};
        std::uint64_t remaining = descriptor.size;
        while (remaining != 0)
        {
            const std::uint64_t chunk = std::min<std::uint64_t>(remaining, buffer.size());
            read_bytes(in, buffer.data(), chunk, path_, "cannot read partition index section");
            write_bytes(out, buffer.data(), chunk, path_, "cannot copy partition index section");
            remaining -= chunk;
        }
    }

    void Reader::validate() const
    {
        std::ifstream in = open_input(path_);
        for (const ShardDescriptor &descriptor : shards_)
        {
            const std::uint64_t mapping_count =
                validate_shard_header(in, descriptor, version_, path_);
            validate_mapping(in, descriptor, mapping_count, global_counts_, path_);
        }
    }

    // Writes and reads two index sections, the node names of the whole graph
    // and the big components that need 64 bit ids.
    namespace
    {

        constexpr std::array<char, 8> magic = {'B', 'F', 'N', 'A', 'M', 'E', 'S', '\0'};
        constexpr std::uint32_t version = 2;

        template <class T> void write_number(std::ostream &out, T value)
        {
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                out.put(static_cast<char>(value >> shift));
            }
        }

        std::uint8_t read_u8(std::istream &in)
        {
            if (const int byte = in.get(); byte != std::char_traits<char>::eof())
            {
                return static_cast<std::uint8_t>(byte);
            }
            throw std::runtime_error("truncated global node names");
        }

        template <class T> T read_number(std::istream &in)
        {
            T value = 0;
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                value |= static_cast<T>(read_u8(in)) << shift;
            }
            return value;
        }

        std::size_t names_as_size(std::uint64_t value)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error("global node names are too large");
            }
            return static_cast<std::size_t>(value);
        }

        void names_write_bytes(std::ostream &out, const char *data, std::uint64_t size)
        {
            constexpr std::uint64_t chunk_size = 1u << 20;
            while (size != 0)
            {
                const std::uint64_t chunk = std::min(size, chunk_size);
                out.write(data, static_cast<std::streamsize>(chunk));
                if (!out)
                    throw std::runtime_error("cannot write global node names");
                data += chunk;
                size -= chunk;
            }
        }

        void names_read_bytes(std::istream &in, char *data, std::uint64_t size)
        {
            constexpr std::uint64_t chunk_size = 1u << 20;
            while (size != 0)
            {
                const std::uint64_t chunk = std::min(size, chunk_size);
                in.read(data, static_cast<std::streamsize>(chunk));
                if (!in)
                    throw std::runtime_error("truncated global node names");
                data += chunk;
                size -= chunk;
            }
        }

    }

    void GlobalNodeNames::validate() const
    {
        if (mode != gfa_wide::NodeNameMode::stored &&
            mode != gfa_wide::NodeNameMode::dense_zero_based &&
            mode != gfa_wide::NodeNameMode::dense_one_based &&
            mode != gfa_wide::NodeNameMode::dense_numeric)
        {
            throw std::runtime_error("invalid global node name mode");
        }
        if (trash_begin > count)
            throw std::runtime_error("invalid global trash name range");
        if (mode == gfa_wide::NodeNameMode::stored)
        {
            if (numeric_base != 0)
                throw std::runtime_error("invalid stored global name base");
            const std::size_t count_size = names_as_size(trash_begin);
            if (count_size == std::numeric_limits<std::size_t>::max() ||
                offsets.size() != count_size + 1 || offsets.front() != 0 ||
                offsets.back() != bytes.size())
            {
                throw std::runtime_error("invalid global node name table");
            }
            for (std::size_t i = 1; i < offsets.size(); ++i)
            {
                if (offsets[i] < offsets[i - 1])
                {
                    throw std::runtime_error("invalid global node name offsets");
                }
            }
        }
        else
        {
            const std::uint64_t base = mode == gfa_wide::NodeNameMode::dense_one_based ? 1 : 0;
            if ((mode != gfa_wide::NodeNameMode::dense_numeric && numeric_base != base) ||
                (trash_begin != 0 &&
                 numeric_base > std::numeric_limits<std::uint64_t>::max() - (trash_begin - 1)))
            {
                throw std::runtime_error("invalid dense global name range");
            }
            if (!offsets.empty() || !bytes.empty())
            {
                throw std::runtime_error("invalid dense global node name table");
            }
        }
    }

    std::string GlobalNodeNames::get(std::uint64_t node) const
    {
        if (node >= count)
            throw std::out_of_range("global node name index");
        if (node >= trash_begin)
            return "_trash";
        if (mode == gfa_wide::NodeNameMode::dense_zero_based)
        {
            return std::to_string(node);
        }
        if (mode == gfa_wide::NodeNameMode::dense_one_based)
        {
            if (node == std::numeric_limits<std::uint64_t>::max())
            {
                throw std::overflow_error("global node name index");
            }
            return std::to_string(node + 1);
        }
        if (mode == gfa_wide::NodeNameMode::dense_numeric)
        {
            if (node > std::numeric_limits<std::uint64_t>::max() - numeric_base)
            {
                throw std::overflow_error("global node name index");
            }
            return std::to_string(numeric_base + node);
        }
        const std::size_t begin = names_as_size(offsets[names_as_size(node)]);
        const std::size_t end = names_as_size(offsets[names_as_size(node) + 1]);
        return begin == end ? std::string() : std::string(bytes.data() + begin, end - begin);
    }

    GlobalNodeNames GlobalNodeNames::read(std::istream &in)
    {
        return read(in, detail::remaining_stream_size(in));
    }

    GlobalNodeNames GlobalNodeNames::read(std::istream &in, std::uint64_t size)
    {
        if (size < 28)
            throw std::runtime_error("truncated global node names");
        std::array<char, magic.size()> file_magic{};
        in.read(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
        const std::uint32_t file_version = read_number<std::uint32_t>(in);
        if (!in || file_magic != magic || (file_version != 1 && file_version != version))
        {
            throw std::runtime_error("unsupported global node names");
        }
        const std::uint64_t header = file_version == 1 ? 28 : 44;
        if (size < header)
            throw std::runtime_error("truncated global node names");
        GlobalNodeNames names;
        names.mode = static_cast<gfa_wide::NodeNameMode>(read_u8(in));
        for (unsigned i = 0; i != 7; ++i)
        {
            if (read_u8(in) != 0)
                throw std::runtime_error("invalid global node name flags");
        }
        names.count = read_number<std::uint64_t>(in);
        names.trash_begin = file_version == 1 ? names.count : read_number<std::uint64_t>(in);
        names.numeric_base = file_version == 1
                                 ? (names.mode == gfa_wide::NodeNameMode::dense_one_based ? 1 : 0)
                                 : read_number<std::uint64_t>(in);
        if (names.mode == gfa_wide::NodeNameMode::stored)
        {
            if (names.trash_begin == std::numeric_limits<std::uint64_t>::max())
            {
                throw std::runtime_error("global node names are too large");
            }
            const std::uint64_t offset_count = names.trash_begin + 1;
            if (size - header < 8 || offset_count > (size - header - 8) / 8)
            {
                throw std::runtime_error("invalid global node name size");
            }
            const std::uint64_t prefix = header + offset_count * 8 + 8;
            if (prefix > size)
                throw std::runtime_error("invalid global node name size");
            names.offsets.resize(names_as_size(offset_count));
            for (auto &offset : names.offsets)
                offset = read_number<std::uint64_t>(in);
            const std::uint64_t byte_count = read_number<std::uint64_t>(in);
            if (byte_count != size - prefix)
            {
                throw std::runtime_error("invalid global node name size");
            }
            names.bytes.resize(names_as_size(byte_count));
            names_read_bytes(in, names.bytes.data(), byte_count);
        }
        else if (names.mode != gfa_wide::NodeNameMode::dense_zero_based &&
                 names.mode != gfa_wide::NodeNameMode::dense_one_based &&
                 names.mode != gfa_wide::NodeNameMode::dense_numeric)
        {
            throw std::runtime_error("invalid global node name mode");
        }
        else if (size != header)
        {
            throw std::runtime_error("invalid global node name size");
        }
        names.validate();
        return names;
    }

    void write_global_node_names(std::ostream &out, const gfa_wide::Graph &graph)
    {
        const std::uint64_t named = graph.named_node_count();
        if (graph.has_numeric_node_names() && named != 0 &&
            graph.numeric_name_base() > std::numeric_limits<std::uint64_t>::max() - (named - 1))
        {
            throw std::runtime_error("invalid dense global name range");
        }
        const bool legacy = named == graph.node_count() &&
                            graph.node_name_mode != gfa_wide::NodeNameMode::dense_numeric;
        out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
        write_number<std::uint32_t>(out, legacy ? 1 : version);
        out.put(static_cast<char>(static_cast<std::uint8_t>(graph.node_name_mode)));
        for (unsigned i = 0; i != 7; ++i)
            out.put(0);
        write_number<std::uint64_t>(out, graph.node_count());
        if (!legacy)
        {
            write_number<std::uint64_t>(out, named);
            write_number<std::uint64_t>(
                out, graph.has_numeric_node_names() ? graph.numeric_name_base() : 0);
        }
        if (graph.has_stored_node_names())
        {
            if (named > std::numeric_limits<std::size_t>::max() - 1)
            {
                throw std::runtime_error("global node names are too large");
            }
            if (graph.node_name_offsets.size() != static_cast<std::size_t>(named) + 1 ||
                graph.node_name_offsets.front() != 0 ||
                graph.node_name_offsets.back() != graph.node_name_bytes.size())
            {
                throw std::runtime_error("invalid global node name storage");
            }
            std::uint64_t previous = 0;
            for (const std::uint64_t offset : graph.node_name_offsets)
            {
                if (offset < previous)
                    throw std::runtime_error("invalid global node name storage");
                write_number<std::uint64_t>(out, offset);
                previous = offset;
            }
            write_number<std::uint64_t>(out, graph.node_name_bytes.size());
            names_write_bytes(out, graph.node_name_bytes.data(), graph.node_name_bytes.size());
        }
        else
        {
            graph.numeric_name_base();
        }
        if (!out)
            throw std::runtime_error("cannot write global node names");
    }

    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::uint64_t *cut_vertices, std::uint64_t cut_count,
                                    std::uint64_t global_node_count)
    {
        namespace format = wide_component_format;
        if (component.node_count == 0 || component.edge_count == 0 ||
            (component.root >= component.node_count && component.identity_mapping) ||
            (global_node_count != 0u &&
             (component.node_count > global_node_count || component.root >= global_node_count)))
        {
            throw std::runtime_error("invalid wide graph component");
        }
        const std::size_t edge_begin = names_as_size(component.edge_begin);
        const std::size_t edge_count = names_as_size(component.edge_count);
        const bool u32 = component.uses_u32_local_ids;
        if (u32)
        {
            if (edge_begin > partition.local_sources.size() ||
                edge_count > partition.local_sources.size() - edge_begin ||
                partition.local_targets.size() != partition.local_sources.size() ||
                partition.local_orientations.size() != partition.local_sources.size())
            {
                throw std::runtime_error("invalid wide graph component edges");
            }
        }
        else if (edge_begin > partition.wide_edge_indices.source.size() ||
                 edge_count > partition.wide_edge_indices.source.size() - edge_begin ||
                 partition.wide_edge_indices.target.size() !=
                     partition.wide_edge_indices.source.size() ||
                 partition.wide_edge_indices.orientation.size() !=
                     partition.wide_edge_indices.source.size())
        {
            throw std::runtime_error("invalid wide graph component edges");
        }
        const std::uint64_t *mapping = nullptr;
        bool mapping_fits_u32 = true;
        if (!component.identity_mapping)
        {
            const std::size_t node_begin = names_as_size(component.node_begin);
            const std::size_t node_count = names_as_size(component.node_count);
            if (node_begin > partition.local_to_global_nodes.size() ||
                node_count > partition.local_to_global_nodes.size() - node_begin)
            {
                throw std::runtime_error("invalid wide graph component mapping");
            }
            mapping = partition.local_to_global_nodes.data() + node_begin;
            detail::MappingUniquenessWorkspace seen;
            seen.reset(component.node_count, global_node_count);
            bool has_root = false;
            for (std::size_t node = 0; node < node_count; ++node)
            {
                const std::uint64_t global = mapping[node];
                if (global_node_count != 0u && global >= global_node_count)
                {
                    throw std::runtime_error("invalid wide graph component mapping");
                }
                if (!seen.insert(global))
                {
                    throw std::runtime_error("duplicate wide graph component mapping");
                }
                has_root = has_root || global == component.root;
                mapping_fits_u32 = mapping_fits_u32 && global <= UINT32_MAX;
            }
            if (!has_root)
                throw std::runtime_error("wide graph component root is not mapped");
        }
        if (cut_count > component.node_count || (cut_count != 0 && cut_vertices == nullptr))
        {
            throw std::runtime_error("invalid wide graph component cut vertices");
        }
        std::uint64_t previous = 0;
        for (std::uint64_t i = 0; i < cut_count; ++i)
        {
            if (cut_vertices[names_as_size(i)] >= component.node_count ||
                (i != 0 && cut_vertices[names_as_size(i)] <= previous))
            {
                throw std::runtime_error("invalid wide graph component cut vertices");
            }
            previous = cut_vertices[names_as_size(i)];
        }
        const bool local_u32 =
            global_node_count != 0u && component.node_count <= format::u32_node_limit;
        const bool mapping_u32 = local_u32 && mapping != nullptr && mapping_fits_u32;
        const std::uint32_t flags = (component.identity_mapping ? format::identity_flag : 0u) |
                                    (local_u32 ? format::local_u32_flag : 0u) |
                                    (mapping_u32 ? format::mapping_u32_flag : 0u);
        const unsigned local_bytes = local_u32 ? 4u : 8u;
        const unsigned edge_bytes = 2u * local_bytes + 1u;
        out.write(format::magic.data(), format::magic.size());
        write_number<std::uint32_t>(out,
                                    local_u32 ? format::compact_version : format::legacy_version);
        write_number<std::uint32_t>(out, flags);
        write_number<std::uint64_t>(out, component.root);
        write_number<std::uint64_t>(out, component.node_count);
        write_number<std::uint64_t>(out, component.edge_count);
        write_number<std::uint64_t>(out, cut_count);
        if (mapping != nullptr)
        {
            for (std::uint64_t node = 0; node < component.node_count; ++node)
            {
                const std::uint64_t global = mapping[names_as_size(node)];
                if (mapping_u32)
                    write_number<std::uint32_t>(out, static_cast<std::uint32_t>(global));
                else
                    write_number<std::uint64_t>(out, global);
            }
        }
        for (std::uint64_t cut = 0; cut < cut_count; ++cut)
        {
            if (local_u32)
            {
                write_number<std::uint32_t>(
                    out, static_cast<std::uint32_t>(cut_vertices[names_as_size(cut)]));
            }
            else
                write_number<std::uint64_t>(out, cut_vertices[names_as_size(cut)]);
        }
        std::array<char, 17 * 4096> buffer{};
        std::size_t used = 0;
        for (std::size_t edge = 0; edge < edge_count; ++edge)
        {
            const std::size_t index = edge_begin + edge;
            const std::uint64_t source =
                u32 ? partition.local_sources[index] : partition.wide_edge_indices.source[index];
            const std::uint64_t target =
                u32 ? partition.local_targets[index] : partition.wide_edge_indices.target[index];
            const std::uint8_t orientation = u32 ? partition.local_orientations[index]
                                                 : partition.wide_edge_indices.orientation[index];
            if (source >= component.node_count || target >= component.node_count || orientation > 3)
            {
                throw std::runtime_error("invalid wide graph component edge");
            }
            if (used + edge_bytes > buffer.size())
            {
                out.write(buffer.data(), static_cast<std::streamsize>(used));
                used = 0;
            }
            for (unsigned shift = 0; shift != local_bytes * 8u; shift += 8)
            {
                buffer[used++] = static_cast<char>(source >> shift);
            }
            for (unsigned shift = 0; shift != local_bytes * 8u; shift += 8)
            {
                buffer[used++] = static_cast<char>(target >> shift);
            }
            buffer[used++] = static_cast<char>(orientation);
        }
        out.write(buffer.data(), static_cast<std::streamsize>(used));
        if (!out)
            throw std::runtime_error("cannot write wide graph component");
    }

    void write_wide_graph_component(std::ostream &out, const gfa_wide::Partition &partition,
                                    const gfa_wide::ComponentRange &component,
                                    const std::vector<std::uint64_t> &cut_vertices,
                                    std::uint64_t global_node_count)
    {
        write_wide_graph_component(out, partition, component, cut_vertices.data(),
                                   cut_vertices.size(), global_node_count);
    }

    WideGraphComponent read_wide_graph_component(std::istream &in, std::uint64_t size,
                                                 std::uint64_t global_nodes)
    {
        namespace format = wide_component_format;
        if (size < format::header_bytes)
            throw std::runtime_error("truncated wide graph component");
        std::array<char, format::magic.size()> file_magic{};
        in.read(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
        if (!in || file_magic != format::magic)
        {
            throw std::runtime_error("unsupported wide graph component");
        }
        const std::uint32_t file_version = read_number<std::uint32_t>(in);
        const std::uint32_t flags = read_number<std::uint32_t>(in);
        WideGraphComponent component;
        component.root = read_number<std::uint64_t>(in);
        component.node_count = read_number<std::uint64_t>(in);
        const std::uint64_t edge_count = read_number<std::uint64_t>(in);
        const std::uint64_t cut_count = read_number<std::uint64_t>(in);
        const auto layout =
            format::layout(file_version, flags, component.root, component.node_count, edge_count,
                           cut_count, size, global_nodes);
        component.identity_mapping = layout.identity;
        if (!component.identity_mapping)
        {
            component.local_to_global.resize(names_as_size(component.node_count));
            bool has_root = false;
            for (auto &node : component.local_to_global)
            {
                node = layout.mapping_bytes == 4u ? read_number<std::uint32_t>(in)
                                                  : read_number<std::uint64_t>(in);
                if (node >= global_nodes)
                    throw std::runtime_error("invalid wide graph component mapping");
                has_root = has_root || node == component.root;
            }
            detail::require_injective_mapping(
                component.local_to_global.data(), component.node_count,
                "duplicate wide graph component mapping", global_nodes);
            if (!has_root)
                throw std::runtime_error("wide graph component root is not mapped");
        }
        component.cut_vertices.resize(names_as_size(cut_count));
        std::uint64_t previous = 0;
        for (std::size_t i = 0; i < component.cut_vertices.size(); ++i)
        {
            const std::uint64_t cut = layout.local_bytes == 4u ? read_number<std::uint32_t>(in)
                                                               : read_number<std::uint64_t>(in);
            if (cut >= component.node_count || (i != 0 && cut <= previous))
            {
                throw std::runtime_error("invalid wide graph component cut vertices");
            }
            component.cut_vertices[i] = cut;
            previous = cut;
        }
        component.edges.resize(names_as_size(edge_count), component.node_count - 1);
        for (std::size_t edge = 0; edge < component.edges.source.size(); ++edge)
        {
            const std::uint64_t source = layout.local_bytes == 4u ? read_number<std::uint32_t>(in)
                                                                  : read_number<std::uint64_t>(in);
            const std::uint64_t target = layout.local_bytes == 4u ? read_number<std::uint32_t>(in)
                                                                  : read_number<std::uint64_t>(in);
            const std::uint8_t orientation = read_u8(in);
            if (source >= component.node_count || target >= component.node_count || orientation > 3)
            {
                throw std::runtime_error("invalid wide graph component edge");
            }
            component.edges.source[edge] = source;
            component.edges.target[edge] = target;
            component.edges.orientation[edge] = orientation;
        }
        return component;
    }

    // Reads the section of node names in a partition index, and finds names by hash.
    namespace
    {

        constexpr std::array<std::uint8_t, 8> names_magic = {'B', 'F', 'N', 'A',
                                                             'M', 'E', 'S', '\0'};
        constexpr std::uint32_t legacy_version = 1;
        constexpr std::uint32_t current_version = 2;
        constexpr std::uint64_t legacy_header_bytes = 28;
        constexpr std::uint64_t current_header_bytes = 44;
        constexpr std::string_view trash_name = "_trash";

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid mapped global node names: ") + detail);
        }

        const std::uint8_t *bytes_at(MappedOuterV4Index::ByteSpan payload, std::uint64_t offset,
                                     std::uint64_t size)
        {
            if (payload.data == nullptr || offset > payload.size || size > payload.size - offset ||
                offset > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
                size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail("out-of-bounds byte range");
            }
            return payload.data + static_cast<std::size_t>(offset);
        }

        std::uint32_t read_le_u32(MappedOuterV4Index::ByteSpan payload, std::uint64_t offset)
        {
            std::array<std::uint8_t, sizeof(std::uint32_t)> encoded{};
            std::memcpy(encoded.data(), bytes_at(payload, offset, encoded.size()), encoded.size());
            std::uint32_t value = 0;
            for (std::size_t i = 0; i < encoded.size(); ++i)
            {
                value |= static_cast<std::uint32_t>(encoded[i]) << (8u * i);
            }
            return value;
        }

        std::uint64_t read_le_u64(MappedOuterV4Index::ByteSpan payload, std::uint64_t offset)
        {
            std::array<std::uint8_t, sizeof(std::uint64_t)> encoded{};
            std::memcpy(encoded.data(), bytes_at(payload, offset, encoded.size()), encoded.size());
            std::uint64_t value = 0;
            for (std::size_t i = 0; i < encoded.size(); ++i)
            {
                value |= static_cast<std::uint64_t>(encoded[i]) << (8u * i);
            }
            return value;
        }

        std::uint64_t view_checked_add(std::uint64_t left, std::uint64_t right, const char *detail)
        {
            if (right > std::numeric_limits<std::uint64_t>::max() - left)
                fail(detail);
            return left + right;
        }

        std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right, const char *detail)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail(detail);
            }
            return left * right;
        }

        std::size_t decimal_digits(std::uint64_t value, char *output) noexcept
        {
            char reversed[20];
            std::size_t size = 0;
            do
            {
                reversed[size++] = static_cast<char>('0' + value % 10u);
                value /= 10u;
            } while (value != 0);
            for (std::size_t i = 0; i < size; ++i)
                output[i] = reversed[size - i - 1u];
            return size;
        }

        bool numeric_equals_string(std::uint64_t numeric, std::string_view string) noexcept
        {
            char digits[20];
            const std::size_t size = decimal_digits(numeric, digits);
            return string.size() == size && std::memcmp(string.data(), digits, size) == 0;
        }

        std::uint64_t hash_bytes(std::string_view value) noexcept
        {
            std::uint64_t hash = 1469598103934665603ull;
            for (const unsigned char byte : value)
            {
                hash ^= static_cast<std::uint64_t>(byte);
                hash *= 1099511628211ull;
            }
            return hash;
        }

        std::size_t fold_hash(std::uint64_t hash) noexcept
        {
            if (sizeof(std::size_t) >= sizeof(hash))
                return static_cast<std::size_t>(hash);
            return static_cast<std::size_t>(hash ^ (hash >> 32u));
        }

        std::uint64_t rendered_hash(const BorrowedGlobalNodeName &value) noexcept
        {
            if (value.is_string())
                return hash_bytes(value.string_view_value());
            char digits[20];
            const std::size_t size = decimal_digits(value.numeric_value(), digits);
            return hash_bytes(std::string_view(digits, size));
        }

        void stable_radix_sort_hashes(const std::vector<std::uint64_t> &hashes,
                                      std::vector<std::uint32_t> &order,
                                      std::vector<std::uint32_t> &scratch)
        {
            std::array<std::size_t, 256> positions{};
            for (unsigned pass = 0; pass != 8; ++pass)
            {
                positions.fill(0);
                const unsigned shift = pass * 8u;
                for (const std::uint32_t ordinal : order)
                {
                    const std::size_t byte =
                        static_cast<std::size_t>((hashes[ordinal] >> shift) & 0xffu);
                    ++positions[byte];
                }
                std::size_t next = 0;
                for (std::size_t byte = 0; byte < positions.size(); ++byte)
                {
                    const std::size_t count = positions[byte];
                    positions[byte] = next;
                    next += count;
                }
                for (const std::uint32_t ordinal : order)
                {
                    const std::size_t byte =
                        static_cast<std::size_t>((hashes[ordinal] >> shift) & 0xffu);
                    scratch[positions[byte]++] = ordinal;
                }
                order.swap(scratch);
            }
        }

        bool stored_name_less(const MappedGlobalNodeNamesView &view, std::uint32_t left,
                              std::uint32_t right)
        {
            return view.name(left).string_view_value() < view.name(right).string_view_value();
        }

        void stable_sort_hash_group(const MappedGlobalNodeNamesView &view,
                                    std::vector<std::uint32_t> &order,
                                    std::vector<std::uint32_t> &scratch, std::size_t begin,
                                    std::size_t end)
        {
            const std::size_t length = end - begin;
            if (length < 2u)
                return;

            bool source_is_order = true;
            for (std::size_t width = 1u; width < length;)
            {
                const std::vector<std::uint32_t> &source = source_is_order ? order : scratch;
                std::vector<std::uint32_t> &destination = source_is_order ? scratch : order;
                std::size_t block = begin;
                while (block < end)
                {
                    const std::size_t middle = block + std::min(width, end - block);
                    const std::size_t block_end = middle + std::min(width, end - middle);
                    std::size_t left = block;
                    std::size_t right = middle;
                    for (std::size_t output = block; output < block_end; ++output)
                    {
                        if (left == middle)
                        {
                            destination[output] = source[right++];
                        }
                        else if (right == block_end ||
                                 !stored_name_less(view, source[right], source[left]))
                        {
                            destination[output] = source[left++];
                        }
                        else
                        {
                            destination[output] = source[right++];
                        }
                    }
                    block = block_end;
                }
                source_is_order = !source_is_order;
                if (width > length / 2u)
                    break;
                width *= 2u;
            }
            if (!source_is_order)
            {
                std::copy(scratch.begin() + static_cast<std::ptrdiff_t>(begin),
                          scratch.begin() + static_cast<std::ptrdiff_t>(end),
                          order.begin() + static_cast<std::ptrdiff_t>(begin));
            }
        }

    }

    BorrowedGlobalNodeName BorrowedGlobalNodeName::from_string(std::string_view value) noexcept
    {
        BorrowedGlobalNodeName result;
        result.kind_ = Kind::string;
        result.string_ = value;
        return result;
    }

    BorrowedGlobalNodeName BorrowedGlobalNodeName::from_numeric(std::uint64_t value) noexcept
    {
        BorrowedGlobalNodeName result;
        result.kind_ = Kind::numeric;
        result.numeric_ = value;
        return result;
    }

    std::string_view BorrowedGlobalNodeName::string_view_value() const
    {
        if (!is_string())
            throw std::logic_error("borrowed global node name is numeric");
        return string_;
    }

    std::uint64_t BorrowedGlobalNodeName::numeric_value() const
    {
        if (!is_numeric())
            throw std::logic_error("borrowed global node name is a string");
        return numeric_;
    }

    bool operator==(const BorrowedGlobalNodeName &left,
                    const BorrowedGlobalNodeName &right) noexcept
    {
        if (left.kind_ == BorrowedGlobalNodeName::Kind::numeric &&
            right.kind_ == BorrowedGlobalNodeName::Kind::numeric)
        {
            return left.numeric_ == right.numeric_;
        }
        if (left.kind_ == BorrowedGlobalNodeName::Kind::string &&
            right.kind_ == BorrowedGlobalNodeName::Kind::string)
        {
            return left.string_ == right.string_;
        }
        if (left.kind_ == BorrowedGlobalNodeName::Kind::numeric)
        {
            return numeric_equals_string(left.numeric_, right.string_);
        }
        return numeric_equals_string(right.numeric_, left.string_);
    }

    std::size_t
    BorrowedGlobalNodeNameHash::operator()(const BorrowedGlobalNodeName &value) const noexcept
    {
        return fold_hash(rendered_hash(value));
    }

    MappedGlobalNodeNamesView::MappedGlobalNodeNamesView(ByteSpan payload)
    {
        parse(payload);
    }

    void MappedGlobalNodeNamesView::parse(ByteSpan payload)
    {
        if (payload.size < legacy_header_bytes)
            fail("truncated header");
        if (std::memcmp(bytes_at(payload, 0, names_magic.size()), names_magic.data(),
                        names_magic.size()) != 0)
        {
            fail("magic");
        }

        const std::uint32_t source_version = read_le_u32(payload, 8);
        if (source_version != legacy_version && source_version != current_version)
        {
            fail("version");
        }
        const std::uint64_t header_bytes =
            source_version == legacy_version ? legacy_header_bytes : current_header_bytes;
        if (payload.size < header_bytes)
            fail("truncated header");

        const std::uint8_t mode_byte = *bytes_at(payload, 12, 1);
        for (std::uint64_t offset = 13; offset != 20; ++offset)
        {
            if (*bytes_at(payload, offset, 1) != 0)
                fail("reserved header flags");
        }
        if (mode_byte > static_cast<std::uint8_t>(gfa_wide::NodeNameMode::dense_numeric))
        {
            fail("name mode");
        }
        const auto mode = static_cast<gfa_wide::NodeNameMode>(mode_byte);
        const std::uint64_t count = read_le_u64(payload, 20);
        const std::uint64_t trash_begin =
            source_version == legacy_version ? count : read_le_u64(payload, 28);
        const std::uint64_t numeric_base =
            source_version == legacy_version
                ? (mode == gfa_wide::NodeNameMode::dense_one_based ? 1u : 0u)
                : read_le_u64(payload, 36);
        if (trash_begin > count)
            fail("trash range");

        std::uint64_t offsets_offset = 0;
        std::uint64_t offset_count = 0;
        std::uint64_t bytes_offset = 0;
        std::uint64_t byte_count = 0;
        if (mode == gfa_wide::NodeNameMode::stored)
        {
            if (numeric_base != 0 || trash_begin == std::numeric_limits<std::uint64_t>::max())
            {
                fail("stored name metadata");
            }
            offsets_offset = header_bytes;
            offset_count = trash_begin + 1u;
            const std::uint64_t offsets_bytes =
                checked_multiply(offset_count, sizeof(std::uint64_t), "stored offset table size");
            const std::uint64_t byte_count_offset =
                view_checked_add(offsets_offset, offsets_bytes, "stored offset table end");
            bytes_offset = view_checked_add(byte_count_offset, sizeof(std::uint64_t),
                                            "stored byte payload offset");
            bytes_at(payload, byte_count_offset, sizeof(std::uint64_t));
            byte_count = read_le_u64(payload, byte_count_offset);
            if (bytes_offset > payload.size || byte_count != payload.size - bytes_offset)
            {
                fail("stored byte payload size");
            }

            std::uint64_t previous = 0;
            for (std::uint64_t i = 0; i < offset_count; ++i)
            {
                const std::uint64_t offset =
                    read_le_u64(payload, view_checked_add(offsets_offset,
                                                          checked_multiply(i, sizeof(std::uint64_t),
                                                                           "stored offset index"),
                                                          "stored offset address"));
                if ((i == 0 && offset != 0) || offset < previous || offset > byte_count)
                {
                    fail("stored name offsets");
                }
                previous = offset;
            }
            if (previous != byte_count)
                fail("stored name terminal offset");
        }
        else
        {
            const std::uint64_t expected_base =
                mode == gfa_wide::NodeNameMode::dense_one_based ? 1u : 0u;
            if ((mode != gfa_wide::NodeNameMode::dense_numeric && numeric_base != expected_base) ||
                payload.size != header_bytes)
            {
                fail("dense name metadata");
            }
            if (trash_begin != 0 &&
                numeric_base > std::numeric_limits<std::uint64_t>::max() - (trash_begin - 1u))
            {
                fail("dense numeric range");
            }
        }

        payload_ = payload;
        source_version_ = source_version;
        mode_ = mode;
        count_ = count;
        trash_begin_ = trash_begin;
        numeric_base_ = numeric_base;
        offsets_offset_ = offsets_offset;
        offset_count_ = offset_count;
        bytes_offset_ = bytes_offset;
        byte_count_ = byte_count;
        valid_ = true;
    }

    void MappedGlobalNodeNamesView::require_valid() const
    {
        if (!valid_)
            throw std::logic_error("mapped global node names view is not bound");
    }

    std::uint64_t MappedGlobalNodeNamesView::stored_offset(std::uint64_t index) const
    {
        if (index >= offset_count_)
            throw std::out_of_range("stored global name offset");
        const std::uint64_t relative =
            checked_multiply(index, sizeof(std::uint64_t), "stored global name offset index");
        return read_le_u64(payload_, view_checked_add(offsets_offset_, relative,
                                                      "stored global name offset address"));
    }

    BorrowedGlobalNodeName MappedGlobalNodeNamesView::name(std::uint64_t ordinal) const
    {
        require_valid();
        if (ordinal >= count_)
            throw std::out_of_range("global node name ordinal");
        if (ordinal >= trash_begin_)
        {
            return BorrowedGlobalNodeName::from_string(trash_name);
        }
        if (mode_ != gfa_wide::NodeNameMode::stored)
        {
            return BorrowedGlobalNodeName::from_numeric(numeric_base_ + ordinal);
        }

        const std::uint64_t begin = stored_offset(ordinal);
        const std::uint64_t end = stored_offset(ordinal + 1u);
        const std::uint64_t size = end - begin;
        const std::uint8_t *data = bytes_at(
            payload_, view_checked_add(bytes_offset_, begin, "stored global name begin"), size);
        return BorrowedGlobalNodeName::from_string(
            std::string_view(reinterpret_cast<const char *>(data), static_cast<std::size_t>(size)));
    }

    GlobalNameAliasCertificate MappedGlobalNodeNamesView::alias_certificate() const
    {
        require_valid();
        GlobalNameAliasCertificate result;
        result.ordinal_count = count_;

        if (mode_ != gfa_wide::NodeNameMode::stored)
        {
            const std::uint64_t trash_count = count_ - trash_begin_;
            result.canonical_name_count = trash_begin_ + (trash_count == 0 ? 0u : 1u);
            result.aliased_ordinal_count = trash_count <= 1u ? 0u : trash_count - 1u;
            result.alias_class_count = trash_count <= 1u ? 0u : 1u;
            return result;
        }

        if (count_ > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) ||
            count_ > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            throw std::length_error(
                "stored global name alias certificate exceeds u32 ordinal space");
        }
        const std::size_t size = static_cast<std::size_t>(count_);
        std::vector<std::uint64_t> hashes(size);
        std::vector<std::uint32_t> order(size);
        std::vector<std::uint32_t> scratch(size);
        for (std::size_t i = 0; i < size; ++i)
        {
            order[i] = static_cast<std::uint32_t>(i);
            hashes[i] = rendered_hash(name(static_cast<std::uint64_t>(i)));
        }
        stable_radix_sort_hashes(hashes, order, scratch);

        std::size_t hash_begin = 0;
        while (hash_begin < size)
        {
            std::size_t hash_end = hash_begin + 1u;
            while (hash_end < size && hashes[order[hash_end]] == hashes[order[hash_begin]])
            {
                ++hash_end;
            }
            stable_sort_hash_group(*this, order, scratch, hash_begin, hash_end);

            ++result.canonical_name_count;
            std::uint64_t class_size = 1u;
            std::string_view previous = name(order[hash_begin]).string_view_value();
            for (std::size_t i = hash_begin + 1u; i < hash_end; ++i)
            {
                const std::string_view current = name(order[i]).string_view_value();
                if (current == previous)
                {
                    if (class_size == 1u)
                        ++result.alias_class_count;
                    ++class_size;
                    ++result.aliased_ordinal_count;
                }
                else
                {
                    ++result.canonical_name_count;
                    class_size = 1u;
                    previous = current;
                }
            }
            hash_begin = hash_end;
        }
        return result;
    }

    // Writes and reads the block and cut vertex list of the graph in the index.
    namespace
    {

        constexpr std::array<char, 8> manifest_magic = {'B', 'F', 'B', 'C', 'F', 'M', '\0', '\0'};
        constexpr std::uint32_t manifest_version = 3;
        constexpr std::size_t io_bytes = 1u << 20;

        static_assert(sizeof(BlockCutComponent) == 16);
        static_assert(sizeof(BlockCutBlock) == 16);
        static_assert(sizeof(BlockCutVertex) == 24);
        static_assert(sizeof(BlockCutIncidence) == 16);
        static_assert(offsetof(BlockCutBlock, flags) == 8);

        template <class T> void write_array(std::ostream &out, const std::vector<T> &values)
        {
            const char *data = reinterpret_cast<const char *>(values.data());
            std::size_t bytes = values.size() * sizeof(T);
            while (bytes != 0)
            {
                const std::size_t chunk = std::min(bytes, io_bytes);
                out.write(data, static_cast<std::streamsize>(chunk));
                if (!out)
                    throw std::runtime_error("cannot write block-cut manifest");
                data += chunk;
                bytes -= chunk;
            }
        }

        template <class T> void read_array(std::istream &in, std::vector<T> &values)
        {
            char *data = reinterpret_cast<char *>(values.data());
            std::size_t bytes = values.size() * sizeof(T);
            while (bytes != 0)
            {
                const std::size_t chunk = std::min(bytes, io_bytes);
                in.read(data, static_cast<std::streamsize>(chunk));
                if (!in)
                    throw std::runtime_error("truncated block-cut manifest");
                data += chunk;
                bytes -= chunk;
            }
        }

        template <class T> void manifest_write_number(std::ostream &out, T value)
        {
            std::array<char, sizeof(T)> bytes{};
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                bytes[shift / 8] = static_cast<char>(value >> shift);
            }
            out.write(bytes.data(), bytes.size());
            if (!out)
                throw std::runtime_error("cannot write block-cut manifest");
        }

        void write_blocks(std::ostream &out, const std::vector<BlockCutBlock> &blocks)
        {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            constexpr std::size_t record_size = 16;
            std::vector<char> buffer(std::min(blocks.size(), io_bytes / record_size) * record_size);
            const std::size_t records_per_chunk = buffer.size() / record_size;
            for (std::size_t first = 0; first < blocks.size();)
            {
                const std::size_t count = std::min(blocks.size() - first, records_per_chunk);
                const std::size_t bytes = count * record_size;
                std::fill(buffer.begin(), buffer.begin() + bytes, 0);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const auto &block = blocks[first + i];
                    std::memcpy(buffer.data() + i * record_size, &block.shard, sizeof(block.shard));
                    std::memcpy(buffer.data() + i * record_size + 8, &block.flags,
                                sizeof(block.flags));
                }
                out.write(buffer.data(), static_cast<std::streamsize>(bytes));
                if (!out)
                    throw std::runtime_error("cannot write block-cut manifest");
                first += count;
            }
#else
            for (const auto &block : blocks)
            {
                manifest_write_number<std::uint64_t>(out, block.shard);
                manifest_write_number<std::uint32_t>(out, block.flags);
                manifest_write_number<std::uint32_t>(out, 0);
            }
#endif
        }

        template <class T> T manifest_read_number(std::istream &in)
        {
            T value = 0;
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                const int byte = in.get();
                if (byte == std::char_traits<char>::eof())
                    throw std::runtime_error("truncated block-cut manifest");
                value |= static_cast<T>(byte) << shift;
            }
            return value;
        }

        std::size_t size_of(std::uint64_t value, std::size_t width)
        {
            if (value > std::numeric_limits<std::size_t>::max() / width)
            {
                throw std::runtime_error("block-cut manifest is too large");
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t add_records(std::uint64_t size, std::uint64_t count, std::uint64_t width)
        {
            if (count > (std::numeric_limits<std::uint64_t>::max() - size) / width)
            {
                throw std::runtime_error("block-cut manifest is too large");
            }
            return size + count * width;
        }

    }

    void BlockCutManifest::validate(std::uint64_t global_nodes,
                                    const std::vector<std::uint64_t> &shard_nodes) const
    {
        std::uint64_t next_block = 0;
        for (const auto &component : components)
        {
            if (component.block_count == 0 || component.first_block != next_block ||
                next_block > blocks.size() ||
                component.block_count > blocks.size() - static_cast<std::size_t>(next_block))
            {
                throw std::runtime_error("invalid block-cut component range");
            }
            next_block += component.block_count;
        }
        if (next_block != blocks.size())
        {
            throw std::runtime_error("block-cut components do not cover all blocks");
        }
        for (const auto &block : blocks)
        {
            if ((block.flags & ~block_cut_wide_spqr_flag) != 0)
            {
                throw std::runtime_error("invalid block-cut block flags");
            }
            if (block.shard >= shard_nodes.size())
            {
                throw std::runtime_error("block-cut block refers to an unknown shard");
            }
        }

        std::uint64_t next_incidence = 0;
        for (const auto &cut : cuts)
        {
            if (cut.global_node >= global_nodes || cut.incidence_count == 0 ||
                cut.first_incidence != next_incidence || next_incidence > incidences.size() ||
                cut.incidence_count > incidences.size() - static_cast<std::size_t>(next_incidence))
            {
                throw std::runtime_error("invalid block-cut vertex");
            }
            next_incidence += cut.incidence_count;
        }
        if (next_incidence != incidences.size())
        {
            throw std::runtime_error("block-cut vertices do not cover all incidences");
        }
        for (const auto &incidence : incidences)
        {
            if (incidence.block >= blocks.size())
            {
                throw std::runtime_error("block-cut incidence refers to an unknown block");
            }
            const auto shard = blocks[incidence.block].shard;
            if (incidence.local_node >= shard_nodes[shard])
            {
                throw std::runtime_error("block-cut incidence has an invalid local node");
            }
        }
    }

    void write_block_cut_manifest_prefix(std::ostream &out,
                                         const std::vector<BlockCutComponent> &components,
                                         const std::vector<BlockCutBlock> &blocks,
                                         std::uint64_t cut_count, std::uint64_t incidence_count)
    {
        out.write(manifest_magic.data(), manifest_magic.size());
        manifest_write_number<std::uint32_t>(out, manifest_version);
        manifest_write_number<std::uint32_t>(out, 0);
        manifest_write_number<std::uint64_t>(out, components.size());
        manifest_write_number<std::uint64_t>(out, blocks.size());
        manifest_write_number<std::uint64_t>(out, cut_count);
        manifest_write_number<std::uint64_t>(out, incidence_count);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        write_array(out, components);
#else
        for (const auto &component : components)
        {
            manifest_write_number<std::uint64_t>(out, component.first_block);
            manifest_write_number<std::uint64_t>(out, component.block_count);
        }
#endif
        write_blocks(out, blocks);
    }

    void BlockCutManifest::write(std::ostream &out) const
    {
        write_block_cut_manifest_prefix(out, components, blocks, cuts.size(), incidences.size());
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        write_array(out, cuts);
        write_array(out, incidences);
#else
        for (const auto &cut : cuts)
        {
            manifest_write_number<std::uint64_t>(out, cut.global_node);
            manifest_write_number<std::uint64_t>(out, cut.first_incidence);
            manifest_write_number<std::uint64_t>(out, cut.incidence_count);
        }
        for (const auto &incidence : incidences)
        {
            manifest_write_number<std::uint64_t>(out, incidence.block);
            manifest_write_number<std::uint64_t>(out, incidence.local_node);
        }
#endif
    }

    BlockCutManifest BlockCutManifest::read(std::istream &in)
    {
        return read(in, detail::remaining_stream_size(in));
    }

    BlockCutManifest BlockCutManifest::read(std::istream &in, std::uint64_t size)
    {
        if (size < 48)
            throw std::runtime_error("truncated block-cut manifest");
        std::array<char, manifest_magic.size()> file_magic{};
        in.read(file_magic.data(), file_magic.size());
        if (file_magic != manifest_magic ||
            manifest_read_number<std::uint32_t>(in) != manifest_version)
        {
            throw std::runtime_error("unsupported block-cut manifest");
        }
        if (manifest_read_number<std::uint32_t>(in) != 0)
            throw std::runtime_error("invalid block-cut manifest flags");

        const std::uint64_t component_count = manifest_read_number<std::uint64_t>(in);
        const std::uint64_t block_count = manifest_read_number<std::uint64_t>(in);
        const std::uint64_t cut_count = manifest_read_number<std::uint64_t>(in);
        const std::uint64_t incidence_count = manifest_read_number<std::uint64_t>(in);
        std::uint64_t expected = add_records(48, component_count, 16);
        expected = add_records(expected, block_count, 16);
        expected = add_records(expected, cut_count, 24);
        expected = add_records(expected, incidence_count, 16);
        if (expected != size)
            throw std::runtime_error("invalid block-cut manifest size");

        BlockCutManifest manifest;
        manifest.components.resize(size_of(component_count, sizeof(BlockCutComponent)));
        manifest.blocks.resize(size_of(block_count, sizeof(BlockCutBlock)));
        manifest.cuts.resize(size_of(cut_count, sizeof(BlockCutVertex)));
        manifest.incidences.resize(size_of(incidence_count, sizeof(BlockCutIncidence)));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        read_array(in, manifest.components);
        read_array(in, manifest.blocks);
        read_array(in, manifest.cuts);
        read_array(in, manifest.incidences);
#else
        for (auto &component : manifest.components)
        {
            component.first_block = manifest_read_number<std::uint64_t>(in);
            component.block_count = manifest_read_number<std::uint64_t>(in);
        }
        for (auto &block : manifest.blocks)
        {
            block.shard = manifest_read_number<std::uint64_t>(in);
            block.flags = manifest_read_number<std::uint32_t>(in);
            if (manifest_read_number<std::uint32_t>(in) != 0)
                throw std::runtime_error("invalid block-cut block flags");
        }
        for (auto &cut : manifest.cuts)
        {
            cut.global_node = manifest_read_number<std::uint64_t>(in);
            cut.first_incidence = manifest_read_number<std::uint64_t>(in);
            cut.incidence_count = manifest_read_number<std::uint64_t>(in);
        }
        for (auto &incidence : manifest.incidences)
        {
            incidence.block = manifest_read_number<std::uint64_t>(in);
            incidence.local_node = manifest_read_number<std::uint64_t>(in);
        }
#endif
        return manifest;
    }

}
