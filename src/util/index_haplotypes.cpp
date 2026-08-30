// Builds and reads the haplotype tables of a .spqri index and which haplotypes visit each node.

#define BUBBLEFINDER_SPQR_HAPLOTYPE_PROJECTION_TESTING 1

#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <gbwt/gbwt.h>
#include <gbwtgraph/gbwtgraph.h>
#include <istream>
#include <limits>
#include <map>
#include <mutex>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/index_haplotypes.hpp"
#include "util/safe_files.hpp"
#include "io/partitioned_input.hpp"

// Writes the global haplotype list of a partitioned index and reads it back.
namespace spqr_partition_index
{
    namespace
    {

        constexpr std::array<char, 8> magic = {'B', 'F', 'H', 'A', 'P', 'S', '\0', '\0'};
        constexpr std::uint32_t legacy_version = 1;
        constexpr std::uint32_t version = 2;
        constexpr std::uint8_t path_ineligible_flag = 1u << 0;
        constexpr std::uint64_t u40_max = (std::uint64_t(1) << 40) - 1;
        // Chunk sizes are fixed on purpose and don't depend on the thread count
        constexpr std::size_t path_records_per_chunk = 256;
        constexpr std::size_t step_nodes_per_chunk = 1u << 16;

        template <class T> void write_number(std::ostream &out, T value)
        {
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
                out.put(static_cast<char>(value >> shift));
        }

        std::uint8_t read_u8(std::istream &in)
        {
            if (const int byte = in.get(); byte != std::char_traits<char>::eof())
            {
                return static_cast<std::uint8_t>(byte);
            }
            throw std::runtime_error("truncated global haplotypes");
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

        std::size_t as_size(std::uint64_t value)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error("global haplotypes are too large");
            }
            return static_cast<std::size_t>(value);
        }

        void write_bytes(std::ostream &out, const char *data, std::size_t size)
        {
            constexpr std::size_t chunk_size = 1u << 20;
            while (size != 0)
            {
                const std::size_t chunk = std::min(size, chunk_size);
                out.write(data, static_cast<std::streamsize>(chunk));
                if (!out)
                    throw std::runtime_error("cannot write global haplotypes");
                data += chunk;
                size -= chunk;
            }
        }

        void read_bytes(std::istream &in, char *data, std::size_t size)
        {
            constexpr std::size_t chunk_size = 1u << 20;
            while (size != 0)
            {
                const std::size_t chunk = std::min(size, chunk_size);
                in.read(data, static_cast<std::streamsize>(chunk));
                if (!in)
                    throw std::runtime_error("truncated global haplotypes");
                data += chunk;
                size -= chunk;
            }
        }

        template <class T> void append_number(std::string &bytes, T value)
        {
            std::array<char, sizeof(T)> encoded{};
            for (unsigned shift = 0; shift != sizeof(T) * 8; shift += 8)
            {
                encoded[shift / 8] = static_cast<char>(value >> shift);
            }
            bytes.append(encoded.data(), encoded.size());
        }

        void write_string(std::ostream &out, const std::string &value)
        {
            write_number<std::uint64_t>(out, value.size());
            write_bytes(out, value.data(), value.size());
        }

        void append_string(std::string &bytes, const std::string &value)
        {
            append_number<std::uint64_t>(bytes, value.size());
            bytes.append(value);
        }

        void append_path_record(std::string &bytes, const gfa_wide::HaplotypePath &path)
        {
            append_string(bytes, path.name);
            append_string(bytes, path.sample);
            append_string(bytes, path.locus);
            append_number<std::uint64_t>(bytes, path.haplotype);
            append_number<std::uint64_t>(bytes, path.phase_block);
            bytes.push_back(static_cast<char>(path.sense));
            bytes.push_back(path.eligible ? 0 : static_cast<char>(path_ineligible_flag));
            bytes.append(6, char{0});
            append_number<std::uint64_t>(bytes, path.step_begin);
            append_number<std::uint64_t>(bytes, path.step_end);
        }

        std::string read_string(std::istream &in, std::uint64_t &remaining)
        {
            if (remaining < 8)
                throw std::runtime_error("truncated global haplotypes");
            const std::uint64_t size = read_number<std::uint64_t>(in);
            remaining -= 8;
            if (size > remaining)
                throw std::runtime_error("invalid global haplotype size");
            std::string value(as_size(size), '\0');
            read_bytes(in, value.data(), value.size());
            remaining -= size;
            return value;
        }

        struct EncodedChunk
        {
            std::size_t id = std::numeric_limits<std::size_t>::max();
            std::string bytes;
            std::exception_ptr error;
            bool ready = false;
        };

        template <class Encode>
        void write_parallel_chunks(std::ostream &out, std::size_t value_count,
                                   std::size_t values_per_chunk, std::uint32_t workers,
                                   const Encode &encode)
        {
            if (workers == 0)
            {
                throw std::runtime_error("global haplotype writer requires at least one worker");
            }
            if (value_count == 0)
                return;
            const std::size_t chunk_count =
                value_count / values_per_chunk + (value_count % values_per_chunk == 0 ? 0 : 1);
            const std::size_t worker_count = std::min<std::size_t>(workers, chunk_count);
            const std::size_t queue_capacity =
                std::min<std::size_t>(chunk_count, worker_count * 2u);

            struct State
            {
                std::mutex mutex;
                std::condition_variable work_available;
                std::condition_variable result_available;
                std::size_t next_to_assign = 0;
                std::size_t next_to_commit = 0;
                bool cancelled = false;
                std::vector<EncodedChunk> slots;
            } state;
            state.slots.resize(queue_capacity);

            std::vector<std::thread> threads;
            threads.reserve(worker_count);
            const auto cancel = [&]
            {
                {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    state.cancelled = true;
                }
                state.work_available.notify_all();
                state.result_available.notify_all();
            };
            const auto join = [&]
            {
                for (std::thread &thread : threads)
                {
                    if (thread.joinable())
                        thread.join();
                }
            };
            const auto worker = [&]
            {
                for (;;)
                {
                    std::size_t chunk_id = 0;
                    {
                        std::unique_lock<std::mutex> lock(state.mutex);
                        state.work_available.wait(
                            lock,
                            [&]
                            {
                                return state.cancelled || state.next_to_assign >= chunk_count ||
                                       state.next_to_assign - state.next_to_commit < queue_capacity;
                            });
                        if (state.cancelled || state.next_to_assign >= chunk_count)
                        {
                            return;
                        }
                        chunk_id = state.next_to_assign++;
                    }

                    EncodedChunk result;
                    result.id = chunk_id;
                    try
                    {
                        const std::size_t begin = chunk_id * values_per_chunk;
                        const std::size_t end = std::min(value_count, begin + values_per_chunk);
                        result.bytes = encode(begin, end);
                    }
                    catch (...)
                    {
                        result.error = std::current_exception();
                    }

                    {
                        std::lock_guard<std::mutex> lock(state.mutex);
                        if (state.cancelled)
                            return;
                        EncodedChunk &slot = state.slots[chunk_id % queue_capacity];
                        slot = std::move(result);
                        slot.ready = true;
                    }
                    state.result_available.notify_all();
                }
            };

            try
            {
                for (std::size_t i = 0; i < worker_count; ++i)
                {
                    threads.emplace_back(worker);
                }
            }
            catch (...)
            {
                cancel();
                join();
                throw;
            }

            std::exception_ptr failure;
            try
            {
                // Commit in chunk order so errors are reported in input order
                for (std::size_t chunk_id = 0; chunk_id < chunk_count; ++chunk_id)
                {
                    EncodedChunk result;
                    {
                        std::unique_lock<std::mutex> lock(state.mutex);
                        EncodedChunk &slot = state.slots[chunk_id % queue_capacity];
                        state.result_available.wait(
                            lock,
                            [&] { return state.cancelled || (slot.ready && slot.id == chunk_id); });
                        if (state.cancelled)
                        {
                            throw std::runtime_error(
                                "global haplotype parallel writer was cancelled");
                        }
                        result = std::move(slot);
                        slot = EncodedChunk{};
                        ++state.next_to_commit;
                    }
                    state.work_available.notify_all();
                    if (result.error)
                        std::rethrow_exception(result.error);
                    write_bytes(out, result.bytes.data(), result.bytes.size());
                }
            }
            catch (...)
            {
                failure = std::current_exception();
                cancel();
            }
            join();
            if (failure)
                std::rethrow_exception(failure);
        }

        void write_steps(std::ostream &out, const gfa_wide::HaplotypeSteps &steps)
        {
            constexpr std::size_t chunk_values = 1u << 17;
            const std::size_t width = steps.nodes.uses_u64() ? 8 : 5;
            std::vector<char> buffer(chunk_values * width);
            for (std::size_t first = 0; first < steps.size(); first += chunk_values)
            {
                const std::size_t count = std::min(chunk_values, steps.size() - first);
                for (std::size_t i = 0; i < count; ++i)
                {
                    const std::uint64_t value = steps.nodes[first + i];
                    for (std::size_t byte = 0; byte < width; ++byte)
                    {
                        buffer[i * width + byte] = static_cast<char>(value >> (byte * 8));
                    }
                }
                write_bytes(out, buffer.data(), count * width);
            }
            write_bytes(out, reinterpret_cast<const char *>(steps.reverse.data()),
                        steps.reverse.size());
        }

        void read_steps(std::istream &in, gfa_wide::HaplotypeSteps &steps, std::size_t count,
                        std::size_t width)
        {
            steps.nodes.resize(count,
                               width == 8 ? std::numeric_limits<std::uint64_t>::max() : u40_max);
            steps.reverse.resize(count);
            constexpr std::size_t chunk_values = 1u << 17;
            std::vector<char> buffer(chunk_values * width);
            for (std::size_t first = 0; first < count; first += chunk_values)
            {
                const std::size_t current = std::min(chunk_values, count - first);
                read_bytes(in, buffer.data(), current * width);
                for (std::size_t i = 0; i < current; ++i)
                {
                    std::uint64_t value = 0;
                    for (std::size_t byte = 0; byte < width; ++byte)
                    {
                        value |= static_cast<std::uint64_t>(
                                     static_cast<unsigned char>(buffer[i * width + byte]))
                                 << (byte * 8);
                    }
                    steps.nodes[first + i] = value;
                }
            }
            read_bytes(in, reinterpret_cast<char *>(steps.reverse.data()), count);
        }

        void write_parallel_paths(std::ostream &out,
                                  const std::vector<gfa_wide::HaplotypePath> &paths,
                                  std::uint32_t workers)
        {
            write_parallel_chunks(out, paths.size(), path_records_per_chunk, workers,
                                  [&](std::size_t begin, std::size_t end)
                                  {
                                      std::string bytes;
                                      for (std::size_t i = begin; i < end; ++i)
                                      {
                                          append_path_record(bytes, paths[i]);
                                      }
                                      return bytes;
                                  });
        }

        void write_parallel_step_nodes(std::ostream &out, const gfa_wide::HaplotypeSteps &steps,
                                       std::uint32_t workers)
        {
            const std::size_t width = steps.nodes.uses_u64() ? 8 : 5;
            write_parallel_chunks(out, steps.size(), step_nodes_per_chunk, workers,
                                  [&](std::size_t begin, std::size_t end)
                                  {
                                      std::string bytes((end - begin) * width, char{0});
                                      for (std::size_t i = begin; i < end; ++i)
                                      {
                                          const std::uint64_t value = steps.nodes[i];
                                          for (std::size_t byte = 0; byte < width; ++byte)
                                          {
                                              bytes[(i - begin) * width + byte] =
                                                  static_cast<char>(value >> (byte * 8));
                                          }
                                      }
                                      return bytes;
                                  });
        }

        template <class Paths, class Steps>
        void validate_haplotype_data(std::uint64_t graph_nodes, const Paths &paths,
                                     const Steps &steps)
        {
            if (steps.nodes.size() != steps.reverse.size())
            {
                throw std::runtime_error("invalid global haplotype steps");
            }
            for (const auto &path : paths)
            {
                if (path.sense > 2 || path.step_begin > path.step_end ||
                    path.step_end > steps.size())
                {
                    throw std::runtime_error("invalid global haplotype path");
                }
            }
            for (std::size_t i = 0; i < steps.size(); ++i)
            {
                if (steps.nodes[i] >= graph_nodes || steps.reverse[i] > 1)
                {
                    throw std::runtime_error("invalid global haplotype step");
                }
            }
        }

    }

    void GlobalHaplotypes::validate() const
    {
        validate_haplotype_data(graph_nodes, paths, steps);
    }

    GlobalHaplotypes GlobalHaplotypes::read(std::istream &in)
    {
        return read(in, detail::remaining_stream_size(in));
    }

    GlobalHaplotypes GlobalHaplotypes::read(std::istream &in, std::uint64_t size)
    {
        if (size < 40)
            throw std::runtime_error("truncated global haplotypes");
        std::array<char, magic.size()> file_magic{};
        in.read(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
        if (!in || file_magic != magic)
        {
            throw std::runtime_error("unsupported global haplotypes");
        }
        const std::uint32_t file_version = read_number<std::uint32_t>(in);
        if (file_version != legacy_version && file_version != version)
        {
            throw std::runtime_error("unsupported global haplotypes");
        }
        const std::size_t width = read_u8(in);
        if (width != 5 && width != 8)
            throw std::runtime_error("invalid haplotype id width");
        for (unsigned i = 0; i != 3; ++i)
        {
            if (read_u8(in) != 0)
                throw std::runtime_error("invalid global haplotype flags");
        }

        GlobalHaplotypes result;
        result.source_version = file_version;
        result.graph_nodes = read_number<std::uint64_t>(in);
        const std::uint64_t path_count = read_number<std::uint64_t>(in);
        const std::uint64_t step_count_u64 = read_number<std::uint64_t>(in);
        const std::uint64_t payload = size - 40;
        if (step_count_u64 > payload / (width + 1))
        {
            throw std::runtime_error("invalid global haplotype size");
        }
        const std::uint64_t step_bytes = step_count_u64 * (width + 1);
        std::uint64_t path_bytes = payload - step_bytes;
        if (path_count > path_bytes / 64)
        {
            throw std::runtime_error("invalid global haplotype size");
        }
        result.paths.resize(as_size(path_count));
        const std::size_t step_count = as_size(step_count_u64);
        for (auto &path : result.paths)
        {
            path.name = read_string(in, path_bytes);
            path.sample = read_string(in, path_bytes);
            path.locus = read_string(in, path_bytes);
            if (path_bytes < 40)
                throw std::runtime_error("truncated global haplotypes");
            path.haplotype = read_number<std::uint64_t>(in);
            path.phase_block = read_number<std::uint64_t>(in);
            path.sense = read_u8(in);
            const std::uint8_t path_flags = read_u8(in);
            if ((file_version == legacy_version && path_flags != 0) ||
                (file_version == version && (path_flags & ~path_ineligible_flag) != 0))
            {
                throw std::runtime_error("invalid global haplotype flags");
            }
            path.eligible =
                file_version == legacy_version || (path_flags & path_ineligible_flag) == 0;
            for (unsigned i = 0; i != 6; ++i)
            {
                if (read_u8(in) != 0)
                    throw std::runtime_error("invalid global haplotype flags");
            }
            path.step_begin = read_number<std::uint64_t>(in);
            path.step_end = read_number<std::uint64_t>(in);
            path_bytes -= 40;
        }
        if (path_bytes != 0)
            throw std::runtime_error("invalid global haplotype size");
        read_steps(in, result.steps, step_count, width);
        result.validate();
        return result;
    }

    void write_haplotype_header(std::ostream &out, const gfa_wide::Graph &graph)
    {
        out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
        write_number<std::uint32_t>(out, version);
        out.put(graph.haplotype_steps.nodes.uses_u64() ? 8 : 5);
        for (unsigned i = 0; i != 3; ++i)
            out.put(0);
        write_number<std::uint64_t>(out, graph.nodes);
        write_number<std::uint64_t>(out, graph.haplotype_paths.size());
        write_number<std::uint64_t>(out, graph.haplotype_steps.size());
    }

    void write_global_haplotypes(std::ostream &out, const gfa_wide::Graph &graph)
    {
        validate_haplotype_data(graph.nodes, graph.haplotype_paths, graph.haplotype_steps);

        write_haplotype_header(out, graph);
        for (const auto &path : graph.haplotype_paths)
        {
            write_string(out, path.name);
            write_string(out, path.sample);
            write_string(out, path.locus);
            write_number<std::uint64_t>(out, path.haplotype);
            write_number<std::uint64_t>(out, path.phase_block);
            out.put(static_cast<char>(path.sense));
            out.put(path.eligible ? 0 : static_cast<char>(path_ineligible_flag));
            for (unsigned i = 0; i != 6; ++i)
                out.put(0);
            write_number<std::uint64_t>(out, path.step_begin);
            write_number<std::uint64_t>(out, path.step_end);
        }
        write_steps(out, graph.haplotype_steps);
        if (!out)
            throw std::runtime_error("cannot write global haplotypes");
    }

    void write_global_haplotypes(std::ostream &out, const gfa_wide::Graph &graph,
                                 std::uint32_t workers)
    {
        if (workers == 0)
        {
            throw std::runtime_error("global haplotype writer requires at least one worker");
        }
        validate_haplotype_data(graph.nodes, graph.haplotype_paths, graph.haplotype_steps);

        write_haplotype_header(out, graph);
        write_parallel_paths(out, graph.haplotype_paths, workers);
        write_parallel_step_nodes(out, graph.haplotype_steps, workers);
        write_bytes(out, reinterpret_cast<const char *>(graph.haplotype_steps.reverse.data()),
                    graph.haplotype_steps.reverse.size());
        if (!out)
            throw std::runtime_error("cannot write global haplotypes");
    }

}

// Groups paths into haplotypes by sample name and haplotype number.
namespace spqr_partition_index::logical_haplotypes
{
    namespace
    {

        struct LogicalHaplotypeKey
        {
            std::string_view sample;
            std::uint64_t haplotype = std::numeric_limits<std::uint64_t>::max();

            bool operator==(const LogicalHaplotypeKey &other) const noexcept
            {
                return sample == other.sample && haplotype == other.haplotype;
            }
        };

        struct LogicalHaplotypeKeyHash
        {
            std::size_t operator()(const LogicalHaplotypeKey &key) const noexcept
            {
                const std::size_t sample_hash = std::hash<std::string_view>{}(key.sample);
                const std::size_t haplotype_hash = std::hash<std::uint64_t>{}(key.haplotype);
                return sample_hash ^
                       (haplotype_hash + static_cast<std::size_t>(0x9e3779b97f4a7c15ull) +
                        (sample_hash << 6u) + (sample_hash >> 2u));
            }
        };

        LogicalHaplotypePartition group_paths(const std::vector<gfa_wide::HaplotypePath> &paths,
                                              EligibilityProvenance provenance)
        {
            LogicalHaplotypePartition result;
            result.eligibility_provenance = provenance;
            result.groups.reserve(paths.size());
            result.record_to_logical.resize(paths.size());

            std::vector<std::size_t> fragment_counts;
            fragment_counts.reserve(paths.size());
            std::unordered_map<LogicalHaplotypeKey, std::size_t, LogicalHaplotypeKeyHash>
                keyed_groups;
            keyed_groups.reserve(paths.size());

            const auto append_group = [&](std::size_t record, bool keyed)
            {
                const std::size_t group = result.groups.size();
                result.groups.push_back({record, 0u, 0u, keyed, true});
                fragment_counts.push_back(0u);
                return group;
            };

            for (std::size_t record = 0; record < paths.size(); ++record)
            {
                const auto &path = paths[record];
                const bool keyed = !path.sample.empty() &&
                                   path.haplotype != std::numeric_limits<std::uint64_t>::max();

                std::size_t group = result.groups.size();
                if (keyed)
                {
                    const LogicalHaplotypeKey key{path.sample, path.haplotype};
                    const auto inserted = keyed_groups.emplace(key, group);
                    if (inserted.second)
                    {
                        group = append_group(record, true);
                    }
                    else
                    {
                        group = inserted.first->second;
                    }
                }
                else
                {
                    group = append_group(record, false);
                }

                result.record_to_logical[record] = group;
                ++fragment_counts[group];
                result.groups[group].eligible = result.groups[group].eligible && path.eligible;
            }

            std::size_t fragment_offset = 0u;
            for (std::size_t group = 0; group < result.groups.size(); ++group)
            {
                result.groups[group].fragment_begin = fragment_offset;
                fragment_offset += fragment_counts[group];
                result.groups[group].fragment_end = fragment_offset;
            }

            result.fragment_record_indices.resize(paths.size());
            std::vector<std::size_t> next_fragment;
            next_fragment.reserve(result.groups.size());
            for (const auto &group : result.groups)
            {
                next_fragment.push_back(group.fragment_begin);
            }
            for (std::size_t record = 0; record < paths.size(); ++record)
            {
                const std::size_t group = result.record_to_logical[record];
                result.fragment_record_indices[next_fragment[group]++] = record;
            }

            return result;
        }

        EligibilityProvenance provenance_of(const GlobalHaplotypes &source) noexcept
        {
            if (source.has_explicit_eligibility())
            {
                return EligibilityProvenance::ExplicitSource;
            }
            if (source.source_version == 1u)
            {
                return EligibilityProvenance::LegacyImplicit;
            }
            return EligibilityProvenance::Unknown;
        }

    }

    void LogicalHaplotypePartition::require_explicit_source() const
    {
        if (eligibility_provenance != EligibilityProvenance::ExplicitSource)
        {
            throw std::runtime_error("logical haplotype eligibility is not explicitly sourced");
        }
    }

    bool LogicalHaplotypePartition::strict_group_eligible(std::size_t group) const
    {
        require_explicit_source();
        if (group >= groups.size())
        {
            throw std::out_of_range("logical haplotype group is out of range");
        }
        return groups[group].eligible;
    }

    LogicalHaplotypePartition group_logical_haplotypes(const GlobalHaplotypes &source)
    {
        return group_paths(source.paths, provenance_of(source));
    }

}

// Groups GBWT paths by sample and haplotype and hashes the result.
namespace spqr_partition_index::gbwt_logical_haplotypes
{
    namespace
    {

        constexpr std::string_view mapping_domain =
            "spqr.gbwt-logical-haplotypes.record-to-logical.v1";

        [[noreturn]] void fail(const std::string &message)
        {
            throw std::runtime_error("GBWT logical haplotypes: " + message);
        }

        std::uint8_t hex_digit(char value)
        {
            if (value >= '0' && value <= '9')
            {
                return static_cast<std::uint8_t>(value - '0');
            }
            if (value >= 'a' && value <= 'f')
            {
                return static_cast<std::uint8_t>(value - 'a' + 10);
            }
            if (value >= 'A' && value <= 'F')
            {
                return static_cast<std::uint8_t>(value - 'A' + 10);
            }
            fail("invalid SHA-256 encoding");
        }

        Sha256Digest decode_sha256(const std::string &encoded)
        {
            Sha256Digest result{};
            if (encoded.size() != result.size() * 2u)
            {
                fail("invalid SHA-256 length");
            }
            for (std::size_t index = 0; index != result.size(); ++index)
            {
                result[index] = static_cast<std::uint8_t>((hex_digit(encoded[2u * index]) << 4u) |
                                                          hex_digit(encoded[2u * index + 1u]));
            }
            return result;
        }

        std::uint64_t physical_path_count(const gbwt::GBWT &source)
        {
            if (!source.bidirectional())
                fail("GBWT is not bidirectional");
            if ((source.sequences() & 1u) != 0u)
            {
                fail("bidirectional GBWT has an odd sequence count");
            }
            const gbwt::size_type count = source.sequences() / 2u;
            if (count > static_cast<gbwt::size_type>(std::numeric_limits<std::uint64_t>::max()))
            {
                fail("physical path count exceeds u64");
            }
            if (count > static_cast<gbwt::size_type>(std::numeric_limits<std::size_t>::max()))
            {
                fail("physical path count exceeds addressable memory");
            }
            return static_cast<std::uint64_t>(count);
        }

        Sha256Digest mapping_sha256(const Receipt &receipt,
                                    const std::vector<std::uint64_t> &mapping)
        {
            bfcore::Sha256 digest;
            digest.update_framed(mapping_domain);
            digest.update_u64_be(receipt.format_version);
            digest.update_u64_be(static_cast<std::uint32_t>(receipt.rule_id));
            digest.update_u64_be(receipt.physical_records);
            digest.update_u64_be(receipt.logical_groups);
            digest.update_u64_be(receipt.eligible_groups);
            digest.update_u64_be(receipt.excluded_groups);
            for (std::size_t record = 0; record != mapping.size(); ++record)
            {
                digest.update_u64_be(static_cast<std::uint64_t>(record));
                digest.update_u64_be(mapping[record]);
            }
            return decode_sha256(digest.finish_hex());
        }

    }

    Capability::Capability(const gbwt::GBWT *source_identity, Receipt receipt,
                           std::vector<std::uint64_t> record_to_logical) noexcept
        : source_identity_(source_identity), receipt_(std::move(receipt)),
          record_to_logical_(std::move(record_to_logical))
    {
    }

    Capability::Capability(Capability &&other) noexcept
        : source_identity_(other.source_identity_), receipt_(other.receipt_),
          record_to_logical_(std::move(other.record_to_logical_))
    {
        other.source_identity_ = nullptr;
        other.receipt_ = {};
        other.record_to_logical_.clear();
    }

    Capability &Capability::operator=(Capability &&other) noexcept
    {
        if (this != &other)
        {
            source_identity_ = other.source_identity_;
            receipt_ = other.receipt_;
            record_to_logical_ = std::move(other.record_to_logical_);
            other.source_identity_ = nullptr;
            other.receipt_ = {};
            other.record_to_logical_.clear();
        }
        return *this;
    }

    std::uint64_t Capability::logical_for_record(std::uint64_t record) const
    {
        if (source_identity_ == nullptr)
        {
            fail("moved-from capability has no source authority");
        }
        if (record >= record_to_logical_.size())
        {
            throw std::out_of_range("GBWT logical haplotype record is out of range");
        }
        return record_to_logical_[static_cast<std::size_t>(record)];
    }

    void Capability::require_source(const gbwt::GBWT &source) const
    {
        if (source_identity_ != &source)
        {
            fail("source identity mismatch");
        }
    }

    Capability derive(const gbwt::GBWT &source, RuleId rule)
    {
        const std::uint64_t physical_records = physical_path_count(source);
        std::vector<std::uint64_t> mapping(static_cast<std::size_t>(physical_records));
        std::uint64_t logical_groups = 0;

        switch (rule)
        {
        case RuleId::ExplicitPhysicalSingletonsV1:
            for (std::uint64_t record = 0; record != physical_records; ++record)
            {
                mapping[static_cast<std::size_t>(record)] = record;
            }
            logical_groups = physical_records;
            break;

        case RuleId::ExplicitDerivedFromGbwtMetadataV1:
        {
            if (!source.hasMetadata() || !source.metadata.hasPathNames())
            {
                fail("metadata grouping requires GBWT path-name metadata");
            }
            if (source.metadata.paths() != static_cast<gbwt::size_type>(physical_records))
            {
                fail("metadata path count does not match forward GBWT paths");
            }
            const std::uint64_t declared = static_cast<std::uint64_t>(source.metadata.haplotypes());
            using Key = std::pair<std::uint64_t, std::uint64_t>;
            std::map<Key, std::uint64_t> logical_ids;
            for (std::uint64_t record = 0; record != physical_records; ++record)
            {
                const gbwt::PathName &path =
                    source.metadata.path(static_cast<gbwt::size_type>(record));
                const Key key{static_cast<std::uint64_t>(path.sample),
                              static_cast<std::uint64_t>(path.phase)};
                auto found = logical_ids.find(key);
                if (found == logical_ids.end())
                {
                    const std::uint64_t logical = static_cast<std::uint64_t>(logical_ids.size());
                    found = logical_ids.emplace(key, logical).first;
                    if (declared != 0u && static_cast<std::uint64_t>(logical_ids.size()) > declared)
                    {
                        fail("observed more logical haplotypes than metadata "
                             "declares");
                    }
                }
                mapping[static_cast<std::size_t>(record)] = found->second;
            }
            logical_groups = static_cast<std::uint64_t>(logical_ids.size());
            if (logical_groups != declared)
            {
                fail("observed logical haplotype count does not match metadata");
            }
            break;
        }

        default:
            fail("unknown grouping rule");
        }

        Receipt receipt;
        receipt.rule_id = rule;
        receipt.physical_records = physical_records;
        receipt.logical_groups = logical_groups;
        receipt.eligible_groups = logical_groups;
        receipt.excluded_groups = 0;
        receipt.mapping_sha256 = mapping_sha256(receipt, mapping);
        return Capability(&source, std::move(receipt), std::move(mapping));
    }

    Capability derive_default(const gbwt::GBWT &source)
    {
        const RuleId rule = source.hasMetadata() && source.metadata.hasPathNames()
                                ? RuleId::ExplicitDerivedFromGbwtMetadataV1
                                : RuleId::ExplicitPhysicalSingletonsV1;
        return derive(source, rule);
    }

}

// Turns haplotype paths into the form kept in the index, from a GBWT or from a plain GFA.
namespace spqr_haplotype_projection
{
    namespace
    {

        using GlobalNodeNamesReceipt =
            spqr_partition_index::haplotype_postings::GlobalNodeNamesReceipt;
        using FixtureRecord = test_support::FixtureRecord;

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid haplotype projection: ") + detail);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *detail)
        {
            if (right > std::numeric_limits<std::uint64_t>::max() - left)
            {
                fail(detail);
            }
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

        std::size_t as_size(std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::size_t>::max())
                fail(detail);
            return static_cast<std::size_t>(value);
        }

        std::uint64_t word_count(std::uint64_t bits)
        {
            return bits == 0 ? 0 : 1u + (bits - 1u) / 64u;
        }

        std::uint64_t popcount(std::uint64_t value) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            return static_cast<std::uint64_t>(__builtin_popcountll(value));
#else
            std::uint64_t count = 0;
            while (value != 0)
            {
                value &= value - 1u;
                ++count;
            }
            return count;
#endif
        }

        void set_bit(std::vector<std::uint64_t> &words, std::uint64_t offset)
        {
            const std::size_t word = as_size(offset >> 6u, "bit word index");
            const unsigned bit = static_cast<unsigned>(offset & 63u);
            words[word] |= std::uint64_t{1} << bit;
        }

        Sha256Digest decode_sha256(std::string_view hex)
        {
            if (hex.size() != 64u)
                fail("SHA-256 width");
            const auto nibble = [](char digit) -> std::uint8_t
            {
                if (digit >= '0' && digit <= '9')
                {
                    return static_cast<std::uint8_t>(digit - '0');
                }
                if (digit >= 'a' && digit <= 'f')
                {
                    return static_cast<std::uint8_t>(digit - 'a' + 10);
                }
                if (digit >= 'A' && digit <= 'F')
                {
                    return static_cast<std::uint8_t>(digit - 'A' + 10);
                }
                fail("SHA-256 digit");
            };

            Sha256Digest result{};
            for (std::size_t i = 0; i != result.size(); ++i)
            {
                result[i] = static_cast<std::uint8_t>((nibble(hex[2u * i]) << 4u) |
                                                      nibble(hex[2u * i + 1u]));
            }
            return result;
        }

        class CanonicalMappingHash
        {
          public:
            explicit CanonicalMappingHash(std::uint64_t records)
            {
                digest_.update_framed("spqr_haplotype_projection.raw_to_global.v1");
                digest_.update_u64_be(records);
            }

            void add(std::uint64_t raw_id, std::uint64_t global_ordinal,
                     std::uint8_t continuation_flags)
            {
                digest_.update_u64_be(raw_id);
                digest_.update_u64_be(global_ordinal);
                const char encoded = static_cast<char>(continuation_flags);
                digest_.update(std::string_view(&encoded, 1u));
            }

            Sha256Digest finish() { return decode_sha256(digest_.finish_hex()); }

          private:
            bfcore::Sha256 digest_;
        };

        struct RawSummary
        {
            std::uint64_t count = 0;
            std::uint64_t minimum = 0;
            std::uint64_t maximum = 0;

            void observe(std::uint64_t raw_id)
            {
                if (count == 0)
                {
                    minimum = raw_id;
                }
                else if (raw_id <= maximum)
                {
                    fail("raw ids are not strictly increasing");
                }
                maximum = raw_id;
                count = checked_add(count, 1u, "raw node count");
            }

            std::uint64_t span() const
            {
                return count == 0 ? 0 : checked_add(maximum - minimum, 1u, "raw id span");
            }
        };

        struct BuiltProjection
        {
            ProjectionReceipt receipt;
            std::uint64_t first_raw_id = 0;
            std::uint64_t raw_id_span = 0;
            std::vector<std::uint32_t> dense32;
            std::vector<std::uint64_t> occupied_words;
            std::vector<std::uint64_t> rank_words;
            std::vector<std::uint64_t> rank_prefix;
            std::vector<std::uint64_t> forward_words;
            std::vector<std::uint64_t> reverse_words;
        };

        class ProjectionAssembler
        {
          public:
            ProjectionAssembler(ProjectionSource source, ProjectionMode mode,
                                std::uint64_t global_count, const Sha256Digest &globnam,
                                const RawSummary &summary, const BuildOptions &options)
                : expected_records_(summary.count), hash_(summary.count)
            {
                if (mode == ProjectionMode::IdentityOrdinal)
                {
                    fail("identity projection passed to materialized assembler");
                }
                if (source != ProjectionSource::Gbwt)
                {
                    fail("materialized projection is not GBWT");
                }
                if (mode != ProjectionMode::NodeOnly && mode != ProjectionMode::SegmentManyToOne)
                {
                    fail("projection mode");
                }
                if (options.storage_max_bytes == 0)
                {
                    fail("zero storage ceiling");
                }

                result_.receipt.source = source;
                result_.receipt.mode = mode;
                result_.receipt.global_ordinal_count = global_count;
                result_.receipt.globnam_sha256 = globnam;
                result_.receipt.raw_id_min = summary.count == 0 ? 0 : summary.minimum;
                result_.receipt.raw_id_max = summary.count == 0 ? 0 : summary.maximum;
                result_.receipt.raw_id_span = summary.span();
                result_.receipt.global_ordinal_min = 0;
                result_.receipt.global_ordinal_max = global_count == 0 ? 0 : global_count - 1u;
                result_.receipt.global_ordinal_span = global_count;
                result_.first_raw_id = result_.receipt.raw_id_min;
                result_.raw_id_span = result_.receipt.raw_id_span;

                const std::uint64_t words = word_count(result_.raw_id_span);
                const std::uint64_t continuation_bytes =
                    mode == ProjectionMode::SegmentManyToOne
                        ? checked_multiply(words, 16u, "continuation storage bytes")
                        : 0u;
                const std::uint64_t dense_bytes =
                    checked_add(checked_multiply(result_.raw_id_span, sizeof(std::uint32_t),
                                                 "Dense32 storage bytes"),
                                continuation_bytes, "Dense32 total bytes");

                const std::uint64_t rank_bitplanes = mode == ProjectionMode::NodeOnly ? 1u : 4u;
                const std::uint64_t rank_bytes = checked_add(
                    checked_multiply(checked_multiply(words, rank_bitplanes, "rank bitplane words"),
                                     sizeof(std::uint64_t), "rank bitplane bytes"),
                    checked_multiply(checked_add(words, 1u, "rank prefix words"),
                                     sizeof(std::uint64_t), "rank prefix bytes"),
                    "rank total bytes");

                const bool dense_admitted =
                    global_count <
                        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) &&
                    dense_bytes <= options.dense32_max_bytes &&
                    dense_bytes <= options.storage_max_bytes &&
                    result_.raw_id_span <=
                        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());

                if (dense_admitted)
                {
                    result_.receipt.storage = ProjectionStorage::Dense32;
                    result_.dense32.assign(as_size(result_.raw_id_span, "Dense32 entries"),
                                           std::numeric_limits<std::uint32_t>::max());
                }
                else
                {
                    if (rank_bytes > options.storage_max_bytes)
                    {
                        fail("rank storage exceeds ceiling");
                    }
                    result_.receipt.storage = ProjectionStorage::Rank;
                    const std::size_t word_size = as_size(words, "rank words");
                    result_.occupied_words.assign(word_size, 0);
                    if (mode == ProjectionMode::SegmentManyToOne)
                    {
                        result_.rank_words.assign(word_size, 0);
                    }
                }

                if (mode == ProjectionMode::SegmentManyToOne)
                {
                    const std::size_t word_size = as_size(words, "continuation words");
                    result_.forward_words.assign(word_size, 0);
                    result_.reverse_words.assign(word_size, 0);
                }
            }

            void add(std::uint64_t raw_id, std::uint64_t global_ordinal,
                     std::uint8_t continuation_flags)
            {
                if ((continuation_flags & ~known_continuation_flags) != 0)
                {
                    fail("unknown continuation flags");
                }
                if (global_ordinal >= result_.receipt.global_ordinal_count)
                {
                    fail("global ordinal out of range");
                }
                if (seen_ != 0 && raw_id <= previous_raw_)
                {
                    fail("raw ids changed during projection build");
                }

                const bool first_record = (seen_ == 0);
                const bool same_global = !first_record && global_ordinal == previous_global_;
                const bool new_global = first_record || !same_global;

                if (result_.receipt.mode == ProjectionMode::NodeOnly)
                {
                    if (continuation_flags != 0 || global_ordinal != seen_)
                    {
                        fail("node-only projection is not an ordered bijection");
                    }
                }
                else
                {
                    if (first_record)
                    {
                        if (global_ordinal != 0 || (continuation_flags & continue_forward) != 0)
                        {
                            fail("first segment projection record");
                        }
                    }
                    else if (same_global)
                    {
                        if ((continuation_flags & continue_forward) == 0 ||
                            (previous_flags_ & continue_reverse) == 0)
                        {
                            fail("internal segment continuation flags");
                        }
                    }
                    else
                    {
                        if (global_ordinal != previous_global_ + 1u ||
                            (continuation_flags & continue_forward) != 0 ||
                            (previous_flags_ & continue_reverse) != 0)
                        {
                            fail("segment boundary continuation flags");
                        }
                    }
                    if (same_global && current_group_size_ == 1u)
                    {
                        result_.receipt.many_to_one_global_ordinals =
                            checked_add(result_.receipt.many_to_one_global_ordinals, 1u,
                                        "many-to-one global count");
                    }
                }

                const std::uint64_t offset = raw_id - result_.first_raw_id;
                if (offset >= result_.raw_id_span)
                {
                    fail("raw id outside certified span");
                }
                const std::size_t index = as_size(offset, "projection offset");

                if (result_.receipt.storage == ProjectionStorage::Dense32)
                {
                    if (global_ordinal >=
                        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
                    {
                        fail("Dense32 global ordinal sentinel collision");
                    }
                    if (result_.dense32[index] != std::numeric_limits<std::uint32_t>::max())
                    {
                        fail("duplicate Dense32 raw id");
                    }
                    result_.dense32[index] = static_cast<std::uint32_t>(global_ordinal);
                }
                else
                {
                    set_bit(result_.occupied_words, offset);
                    if (result_.receipt.mode == ProjectionMode::SegmentManyToOne && new_global)
                    {
                        set_bit(result_.rank_words, offset);
                    }
                }

                if ((continuation_flags & continue_forward) != 0)
                {
                    set_bit(result_.forward_words, offset);
                    result_.receipt.forward_continuations = checked_add(
                        result_.receipt.forward_continuations, 1u, "forward continuation count");
                }
                if ((continuation_flags & continue_reverse) != 0)
                {
                    set_bit(result_.reverse_words, offset);
                    result_.receipt.reverse_continuations = checked_add(
                        result_.receipt.reverse_continuations, 1u, "reverse continuation count");
                }

                hash_.add(raw_id, global_ordinal, continuation_flags);
                previous_raw_ = raw_id;
                previous_global_ = global_ordinal;
                previous_flags_ = continuation_flags;
                current_group_size_ =
                    new_global ? 1u
                               : checked_add(current_group_size_, 1u, "segment raw-node count");
                seen_ = checked_add(seen_, 1u, "projection record count");
            }

            BuiltProjection finish()
            {
                if (seen_ != expected_records_)
                {
                    fail("projection record count changed");
                }
                const std::uint64_t globals = result_.receipt.global_ordinal_count;
                if ((globals == 0) != (seen_ == 0))
                {
                    fail("empty global/raw domain mismatch");
                }
                if (seen_ != 0)
                {
                    if (previous_global_ + 1u != globals)
                    {
                        fail("projection does not cover every global ordinal");
                    }
                    if (result_.receipt.mode == ProjectionMode::SegmentManyToOne &&
                        (previous_flags_ & continue_reverse) != 0)
                    {
                        fail("last segment reverse-continuation flag");
                    }
                }
                if (result_.receipt.mode == ProjectionMode::NodeOnly && seen_ != globals)
                {
                    fail("node-only cardinality mismatch");
                }
                if (result_.receipt.forward_continuations != result_.receipt.reverse_continuations)
                {
                    fail("orientation continuation counts differ");
                }

                result_.receipt.mapped_raw_nodes = seen_;
                result_.receipt.mapping_sha256 = hash_.finish();

                if (result_.receipt.storage == ProjectionStorage::Rank)
                {
                    const std::vector<std::uint64_t> &markers =
                        result_.receipt.mode == ProjectionMode::NodeOnly ? result_.occupied_words
                                                                         : result_.rank_words;
                    result_.rank_prefix.resize(markers.size() + 1u, 0);
                    for (std::size_t word = 0; word != markers.size(); ++word)
                    {
                        const std::uint64_t next = checked_add(
                            result_.rank_prefix[word], popcount(markers[word]), "rank prefix");
                        result_.rank_prefix[word + 1u] = next;
                    }
                    if (result_.rank_prefix.back() != globals)
                    {
                        fail("rank marker cardinality");
                    }
                }
                return std::move(result_);
            }

          private:
            BuiltProjection result_;
            std::uint64_t expected_records_ = 0;
            CanonicalMappingHash hash_;
            std::uint64_t seen_ = 0;
            std::uint64_t previous_raw_ = 0;
            std::uint64_t previous_global_ = 0;
            std::uint64_t current_group_size_ = 0;
            std::uint8_t previous_flags_ = 0;
        };

        BuiltProjection build_identity(std::uint64_t count, const Sha256Digest &globnam)
        {
            BuiltProjection result;
            result.receipt.source = ProjectionSource::Gfa;
            result.receipt.mode = ProjectionMode::IdentityOrdinal;
            result.receipt.storage = ProjectionStorage::Identity;
            result.receipt.mapped_raw_nodes = count;
            result.receipt.global_ordinal_count = count;
            result.receipt.raw_id_min = 0;
            result.receipt.raw_id_max = count == 0 ? 0 : count - 1u;
            result.receipt.raw_id_span = count;
            result.receipt.global_ordinal_min = 0;
            result.receipt.global_ordinal_max = count == 0 ? 0 : count - 1u;
            result.receipt.global_ordinal_span = count;
            result.receipt.globnam_sha256 = globnam;
            result.first_raw_id = 0;
            result.raw_id_span = count;

            CanonicalMappingHash hash(count);
            for (std::uint64_t ordinal = 0; ordinal != count; ++ordinal)
            {
                hash.add(ordinal, ordinal, 0);
            }
            result.receipt.mapping_sha256 = hash.finish();
            return result;
        }

        bool parse_canonical_u64(std::string_view value, std::uint64_t &result)
        {
            if (value.empty() || (value.size() > 1u && value.front() == '0'))
            {
                return false;
            }
            std::uint64_t parsed = 0;
            const auto status = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (status.ec != std::errc{} || status.ptr != value.data() + value.size())
            {
                return false;
            }
            result = parsed;
            return true;
        }

        bool global_name_matches(const gfa_wide::Graph &graph, std::uint64_t ordinal,
                                 std::string_view expected)
        {
            if (ordinal >= graph.named_node_count())
                return false;
            if (graph.node_has_numeric_name(ordinal))
            {
                std::uint64_t numeric = 0;
                return parse_canonical_u64(expected, numeric) &&
                       graph.numeric_node_name(ordinal) == numeric;
            }
            return graph.node_name(ordinal) == expected;
        }

        bool global_name_matches_raw(const gfa_wide::Graph &graph, std::uint64_t ordinal,
                                     std::uint64_t raw_id)
        {
            if (ordinal >= graph.named_node_count())
                return false;
            if (graph.node_has_numeric_name(ordinal))
            {
                return graph.numeric_node_name(ordinal) == raw_id;
            }
            std::array<char, 32> rendered{};
            const auto conversion =
                std::to_chars(rendered.data(), rendered.data() + rendered.size(), raw_id);
            if (conversion.ec != std::errc{})
                fail("render raw node id");
            return graph.node_name(ordinal) ==
                   std::string_view(rendered.data(),
                                    static_cast<std::size_t>(conversion.ptr - rendered.data()));
        }

        void require_globnam_binding(const gfa_wide::Graph &graph,
                                     const GlobalNodeNamesReceipt &globnam)
        {
            globnam.require_source(graph);
            if (globnam.graph_nodes() != graph.node_count())
            {
                fail("GLOBNAM receipt node count");
            }
            if (graph.named_node_count() != graph.node_count())
            {
                fail("global graph contains unnamed trash ordinals");
            }
        }

        template <class Function>
        void for_each_translated_segment(const gbwtgraph::GBWTGraph &graph, Function &&function)
        {
            auto segment = graph.node_to_segment.one_begin();
            while (segment != graph.node_to_segment.one_end())
            {
                const gbwt::size_type segment_id = segment->first;
                const handlegraph::nid_t first = segment->second;
                ++segment;
                const handlegraph::nid_t last = segment->second;
                if (last < first || first < 0)
                {
                    fail("GBWT segment range");
                }
                if (segment_id >= graph.segments.size())
                {
                    fail("GBWT segment id");
                }
                const std::string_view name = graph.segments.view(segment_id);
                if (last == first)
                {
                    if (name.empty())
                        continue;
                    fail("nonempty zero-length GBWT segment");
                }
                if (!graph.has_node(first))
                    continue;
                function(segment_id, first, last, name);
            }
        }

        RawSummary summarize_node_projection(const gbwtgraph::GBWTGraph &source,
                                             const gfa_wide::Graph &global_graph)
        {
            RawSummary summary;
            std::uint64_t ordinal = 0;
            source.for_each_handle(
                [&](const handlegraph::handle_t &handle)
                {
                    const handlegraph::nid_t signed_raw = source.get_id(handle);
                    if (signed_raw < 0)
                        fail("negative GBWT raw node id");
                    const std::uint64_t raw_id = static_cast<std::uint64_t>(signed_raw);
                    if (ordinal >= global_graph.node_count() ||
                        !global_name_matches_raw(global_graph, ordinal, raw_id))
                    {
                        fail("GBWT node/GLOBNAM order");
                    }
                    summary.observe(raw_id);
                    ordinal = checked_add(ordinal, 1u, "GBWT node ordinal");
                    return true;
                });
            if (ordinal != global_graph.node_count() ||
                ordinal != static_cast<std::uint64_t>(source.get_node_count()))
            {
                fail("GBWT node/global cardinality");
            }
            return summary;
        }

        RawSummary summarize_segment_projection(const gbwtgraph::GBWTGraph &source,
                                                const gfa_wide::Graph &global_graph)
        {
            RawSummary summary;
            std::uint64_t ordinal = 0;
            for_each_translated_segment(
                source,
                [&](gbwt::size_type, handlegraph::nid_t first, handlegraph::nid_t last,
                    std::string_view name)
                {
                    if (ordinal >= global_graph.node_count() ||
                        !global_name_matches(global_graph, ordinal, name))
                    {
                        fail("GBWT segment/GLOBNAM order");
                    }
                    for (handlegraph::nid_t raw = first; raw < last; ++raw)
                    {
                        if (source.has_node(raw))
                        {
                            summary.observe(static_cast<std::uint64_t>(raw));
                        }
                    }
                    ordinal = checked_add(ordinal, 1u, "GBWT segment ordinal");
                });
            if (ordinal != global_graph.node_count())
            {
                fail("GBWT segment/global cardinality");
            }
            return summary;
        }

        template <class Accept>
        void emit_node_projection(const gbwtgraph::GBWTGraph &source, Accept &&accept)
        {
            std::uint64_t ordinal = 0;
            source.for_each_handle(
                [&](const handlegraph::handle_t &handle)
                {
                    const handlegraph::nid_t signed_raw = source.get_id(handle);
                    if (signed_raw < 0)
                        fail("negative GBWT raw node id");
                    accept(static_cast<std::uint64_t>(signed_raw), ordinal, 0u);
                    ordinal = checked_add(ordinal, 1u, "GBWT node ordinal");
                    return true;
                });
        }

        template <class Accept>
        void emit_segment_projection(const gbwtgraph::GBWTGraph &source, Accept &&accept)
        {
            std::uint64_t ordinal = 0;
            for_each_translated_segment(
                source,
                [&](gbwt::size_type, handlegraph::nid_t first, handlegraph::nid_t last,
                    std::string_view)
                {
                    bool pending = false;
                    std::uint64_t pending_raw = 0;
                    std::uint64_t segment_nodes = 0;
                    for (handlegraph::nid_t raw = first; raw < last; ++raw)
                    {
                        if (!source.has_node(raw))
                            continue;
                        if (pending)
                        {
                            const std::uint8_t flags = static_cast<std::uint8_t>(
                                continue_reverse | (segment_nodes > 1u ? continue_forward : 0u));
                            accept(pending_raw, ordinal, flags);
                        }
                        pending = true;
                        pending_raw = static_cast<std::uint64_t>(raw);
                        segment_nodes = checked_add(segment_nodes, 1u, "segment node count");
                    }
                    if (!pending)
                        fail("translated segment has no real nodes");
                    const std::uint8_t final_flags = segment_nodes > 1u ? continue_forward : 0u;
                    accept(pending_raw, ordinal, final_flags);
                    ordinal = checked_add(ordinal, 1u, "GBWT segment ordinal");
                });
        }

        void require_gbwt_alphabet_coverage(const gbwt::GBWT &source,
                                            const ProjectionView &projection)
        {
            projection.require_gbwt_source(source);
            for (gbwt::node_type node = source.firstNode(); node < source.sigma(); ++node)
            {
                if (source.empty(node))
                    continue;
                const std::uint64_t raw_id = static_cast<std::uint64_t>(gbwt::Node::id(node));
                if (projection.global_or_missing(raw_id) == missing_global_ordinal)
                {
                    fail("occupied GBWT alphabet node is not projectable");
                }
            }
        }

    }

    void ProjectionView::require_source(ProjectionSource expected) const
    {
        if (!valid_ || receipt_->source != expected)
        {
            throw std::invalid_argument("haplotype projection source mismatch");
        }
    }

    void ProjectionView::require_global_source(const gfa_wide::Graph &source) const
    {
        if (!valid_ || global_source_identity_ != &source)
        {
            throw std::invalid_argument("haplotype projection global Graph source mismatch");
        }
    }

    void ProjectionView::require_gbwt_source(const gbwt::GBWT &source) const
    {
        if (!valid_ || receipt_->source != ProjectionSource::Gbwt ||
            gbwt_source_identity_ != &source)
        {
            throw std::invalid_argument("haplotype projection GBWT source mismatch");
        }
    }

    ProjectionCapability::ProjectionCapability(ProjectionCapability &&other) noexcept
        : valid_(std::exchange(other.valid_, false)),
          global_source_identity_(std::exchange(other.global_source_identity_, nullptr)),
          gbwt_source_identity_(std::exchange(other.gbwt_source_identity_, nullptr)),
          receipt_(std::move(other.receipt_)), first_raw_id_(other.first_raw_id_),
          raw_id_span_(other.raw_id_span_), dense32_(std::move(other.dense32_)),
          occupied_words_(std::move(other.occupied_words_)),
          rank_words_(std::move(other.rank_words_)), rank_prefix_(std::move(other.rank_prefix_)),
          forward_words_(std::move(other.forward_words_)),
          reverse_words_(std::move(other.reverse_words_))
    {
        other.receipt_ = {};
        other.first_raw_id_ = 0;
        other.raw_id_span_ = 0;
        other.dense32_.clear();
        other.occupied_words_.clear();
        other.rank_words_.clear();
        other.rank_prefix_.clear();
        other.forward_words_.clear();
        other.reverse_words_.clear();
    }

    ProjectionCapability &ProjectionCapability::operator=(ProjectionCapability &&other) noexcept
    {
        if (this != &other)
        {
            valid_ = std::exchange(other.valid_, false);
            global_source_identity_ = std::exchange(other.global_source_identity_, nullptr);
            gbwt_source_identity_ = std::exchange(other.gbwt_source_identity_, nullptr);
            receipt_ = std::move(other.receipt_);
            first_raw_id_ = other.first_raw_id_;
            raw_id_span_ = other.raw_id_span_;
            dense32_ = std::move(other.dense32_);
            occupied_words_ = std::move(other.occupied_words_);
            rank_words_ = std::move(other.rank_words_);
            rank_prefix_ = std::move(other.rank_prefix_);
            forward_words_ = std::move(other.forward_words_);
            reverse_words_ = std::move(other.reverse_words_);
            other.receipt_ = {};
            other.first_raw_id_ = 0;
            other.raw_id_span_ = 0;
            other.dense32_.clear();
            other.occupied_words_.clear();
            other.rank_words_.clear();
            other.rank_prefix_.clear();
            other.forward_words_.clear();
            other.reverse_words_.clear();
        }
        return *this;
    }

    void ProjectionCapability::require_global_source(const gfa_wide::Graph &source) const
    {
        view().require_global_source(source);
    }

    void ProjectionCapability::require_gbwt_source(const gbwt::GBWT &source) const
    {
        view().require_gbwt_source(source);
    }

    ProjectionCapability::ProjectionCapability(
        const gfa_wide::Graph *global_source_identity, const gbwt::GBWT *gbwt_source_identity,
        ProjectionReceipt receipt, std::uint64_t first_raw_id, std::uint64_t raw_id_span,
        std::vector<std::uint32_t> dense32, std::vector<std::uint64_t> occupied_words,
        std::vector<std::uint64_t> rank_words, std::vector<std::uint64_t> rank_prefix,
        std::vector<std::uint64_t> forward_words, std::vector<std::uint64_t> reverse_words)
        : valid_(true), global_source_identity_(global_source_identity),
          gbwt_source_identity_(gbwt_source_identity), receipt_(std::move(receipt)),
          first_raw_id_(first_raw_id), raw_id_span_(raw_id_span), dense32_(std::move(dense32)),
          occupied_words_(std::move(occupied_words)), rank_words_(std::move(rank_words)),
          rank_prefix_(std::move(rank_prefix)), forward_words_(std::move(forward_words)),
          reverse_words_(std::move(reverse_words))
    {
    }

    ProjectionView ProjectionCapability::view() const noexcept
    {
        const auto pointer = [](const auto &values)
        { return values.empty() ? nullptr : values.data(); };
        const std::uint64_t *rank =
            !rank_words_.empty() ? rank_words_.data() : pointer(occupied_words_);
        return ProjectionView(valid_, global_source_identity_, gbwt_source_identity_, &receipt_,
                              first_raw_id_, raw_id_span_, pointer(dense32_),
                              pointer(occupied_words_), rank, pointer(rank_prefix_),
                              pointer(forward_words_), pointer(reverse_words_));
    }

    ProjectionCapability build_gfa_identity_projection(const gfa_wide::Graph &graph,
                                                       const GlobalNodeNamesReceipt &globnam)
    {
        require_globnam_binding(graph, globnam);
        BuiltProjection built = build_identity(graph.node_count(), globnam.digest());
        return ProjectionCapability(&graph, nullptr, std::move(built.receipt), built.first_raw_id,
                                    built.raw_id_span, std::move(built.dense32),
                                    std::move(built.occupied_words), std::move(built.rank_words),
                                    std::move(built.rank_prefix), std::move(built.forward_words),
                                    std::move(built.reverse_words));
    }

    ProjectionCapability build_gbwt_projection(const gbwtgraph::GBWTGraph &source,
                                               const gfa_wide::Graph &global_graph,
                                               const GlobalNodeNamesReceipt &globnam,
                                               const BuildOptions &options)
    {
        if (source.index == nullptr)
        {
            fail("GBWTGraph has no backing GBWT source");
        }
        require_globnam_binding(global_graph, globnam);
        const ProjectionMode mode = source.has_segment_names() ? ProjectionMode::SegmentManyToOne
                                                               : ProjectionMode::NodeOnly;
        const RawSummary summary = mode == ProjectionMode::NodeOnly
                                       ? summarize_node_projection(source, global_graph)
                                       : summarize_segment_projection(source, global_graph);

        ProjectionAssembler assembler(ProjectionSource::Gbwt, mode, global_graph.node_count(),
                                      globnam.digest(), summary, options);
        if (mode == ProjectionMode::NodeOnly)
        {
            emit_node_projection(source,
                                 [&](std::uint64_t raw, std::uint64_t global, std::uint8_t flags)
                                 { assembler.add(raw, global, flags); });
        }
        else
        {
            emit_segment_projection(source,
                                    [&](std::uint64_t raw, std::uint64_t global, std::uint8_t flags)
                                    { assembler.add(raw, global, flags); });
        }
        BuiltProjection built = assembler.finish();
        ProjectionCapability result(&global_graph, source.index, std::move(built.receipt),
                                    built.first_raw_id, built.raw_id_span, std::move(built.dense32),
                                    std::move(built.occupied_words), std::move(built.rank_words),
                                    std::move(built.rank_prefix), std::move(built.forward_words),
                                    std::move(built.reverse_words));
        require_gbwt_alphabet_coverage(*source.index, result.view());
        return result;
    }

    namespace test_support
    {

        SealedFixtureInput::SealedFixtureInput(ProjectionSource source, ProjectionMode mode,
                                               std::uint64_t global_ordinal_count,
                                               Sha256Digest globnam_sha256,
                                               std::vector<FixtureRecord> records,
                                               BuildOptions options)
            : source_(source), mode_(mode), global_ordinal_count_(global_ordinal_count),
              globnam_sha256_(globnam_sha256), records_(std::move(records)), options_(options)
        {
        }

        ProjectionCapability build_fixture(SealedFixtureInput &&input)
        {
            BuiltProjection built;
            if (input.source_ == ProjectionSource::Gfa)
            {
                if (input.mode_ != ProjectionMode::IdentityOrdinal || !input.records_.empty())
                {
                    fail("GFA fixture must be implicit identity");
                }
                built = build_identity(input.global_ordinal_count_, input.globnam_sha256_);
            }
            else
            {
                if (input.source_ != ProjectionSource::Gbwt ||
                    (input.mode_ != ProjectionMode::NodeOnly &&
                     input.mode_ != ProjectionMode::SegmentManyToOne))
                {
                    fail("GBWT fixture mode");
                }
                RawSummary summary;
                for (const FixtureRecord &record : input.records_)
                {
                    summary.observe(record.raw_id);
                }
                ProjectionAssembler assembler(input.source_, input.mode_,
                                              input.global_ordinal_count_, input.globnam_sha256_,
                                              summary, input.options_);
                for (const FixtureRecord &record : input.records_)
                {
                    assembler.add(record.raw_id, record.global_ordinal, record.continuation_flags);
                }
                built = assembler.finish();
            }

            return ProjectionCapability(
                nullptr, nullptr, std::move(built.receipt), built.first_raw_id, built.raw_id_span,
                std::move(built.dense32), std::move(built.occupied_words),
                std::move(built.rank_words), std::move(built.rank_prefix),
                std::move(built.forward_words), std::move(built.reverse_words));
        }

    }
}
