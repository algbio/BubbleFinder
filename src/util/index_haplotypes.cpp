// Builds and reads the haplotype tables of a .spqri index and which haplotypes visit each node.

#define BUBBLEFINDER_SPQR_HAPLOTYPE_PROJECTION_TESTING 1

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <gbwt/gbwt.h>
#include <gbwt/support.h>
#include <gbwtgraph/gbwtgraph.h>
#include <istream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <openssl/evp.h>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <system_error>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/index_haplotypes.hpp"
#include "stats/provenance/provenance.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_partition_embedded_gbwt.hpp"
#include "util/spqr_partition_index.hpp"
#include "io/partitioned_input.hpp"

// Writes the global haplotype list of a partitioned index and reads it back.
namespace spqr_partition_index
{
    namespace
    {

        constexpr std::array<char, 8> magic = {'B', 'F', 'H', 'A', 'P', 'S', '\0', '\0'};
        constexpr std::uint32_t legacy_version = 1;
        constexpr std::uint32_t version = global_haplotypes_v2_version;
        constexpr std::uint32_t packed_version = global_haplotypes_packed_v4_version;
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

        void read_packed_steps(std::istream &in, gfa_wide::HaplotypeSteps &steps, std::size_t count)
        {
            steps.nodes.resize(count, std::uint64_t{0x7fffffffu});
            steps.reverse.resize(count);
            constexpr std::size_t chunk_values = 1u << 17;
            std::vector<std::uint8_t> buffer(chunk_values * sizeof(std::uint32_t));
            for (std::size_t first = 0; first < count; first += chunk_values)
            {
                const std::size_t current = std::min(chunk_values, count - first);
                read_bytes(in, reinterpret_cast<char *>(buffer.data()),
                           current * sizeof(std::uint32_t));
                for (std::size_t i = 0; i < current; ++i)
                {
                    const std::size_t offset = i * sizeof(std::uint32_t);
                    const std::uint32_t value = std::uint32_t{buffer[offset]} |
                                                (std::uint32_t{buffer[offset + 1u]} << 8u) |
                                                (std::uint32_t{buffer[offset + 2u]} << 16u) |
                                                (std::uint32_t{buffer[offset + 3u]} << 24u);
                    steps.nodes[first + i] = value & 0x7fffffffu;
                    steps.reverse[first + i] = static_cast<std::uint8_t>(value >> 31u);
                }
            }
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

        // Shared by both encoders. Little endian
        void encode_packed_step(char *destination, std::uint64_t node, std::uint8_t reverse)
        {
            const std::uint32_t value =
                static_cast<std::uint32_t>(node) | (static_cast<std::uint32_t>(reverse) << 31u);
            for (std::size_t byte = 0; byte < sizeof(value); ++byte)
                destination[byte] = static_cast<char>(value >> (byte * 8u));
        }

        void write_packed_haplotype_header(std::ostream &out, std::uint64_t nodes,
                                           std::uint64_t records, std::uint64_t steps)
        {
            out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
            write_number<std::uint32_t>(out, packed_version);
            out.put(4);
            for (unsigned i = 0; i != 3; ++i)
                out.put(0);
            write_number<std::uint64_t>(out, nodes);
            write_number<std::uint64_t>(out, records);
            write_number<std::uint64_t>(out, steps);
        }

        void write_parallel_packed_steps(std::ostream &out, const gfa_wide::HaplotypeSteps &steps,
                                         std::uint32_t workers)
        {
            write_parallel_chunks(
                out, steps.size(), step_nodes_per_chunk, workers,
                [&](std::size_t begin, std::size_t end)
                {
                    std::string bytes((end - begin) * sizeof(std::uint32_t), char{0});
                    for (std::size_t i = begin; i < end; ++i)
                    {
                        encode_packed_step(bytes.data() + (i - begin) * sizeof(std::uint32_t),
                                           steps.nodes[i], steps.reverse[i]);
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
        if (file_version != legacy_version && file_version != version &&
            file_version != packed_version)
        {
            throw std::runtime_error("unsupported global haplotypes");
        }
        const std::size_t width = read_u8(in);
        if ((file_version == packed_version && width != 4) ||
            (file_version != packed_version && width != 5 && width != 8))
        {
            throw std::runtime_error("invalid haplotype id width");
        }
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
        const std::uint64_t step_stride = file_version == packed_version ? 4u : width + 1u;
        if (step_count_u64 > payload / step_stride)
        {
            throw std::runtime_error("invalid global haplotype size");
        }
        const std::uint64_t step_bytes = step_count_u64 * step_stride;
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
                ((file_version == version || file_version == packed_version) &&
                 (path_flags & ~path_ineligible_flag) != 0))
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
        if (file_version == packed_version)
        {
            read_packed_steps(in, result.steps, step_count);
        }
        else
        {
            read_steps(in, result.steps, step_count, width);
        }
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

    bool can_write_global_haplotypes_v4(const gfa_wide::Graph &graph) noexcept
    {
        return graph.nodes <= (std::uint64_t{1} << 31u);
    }

    void write_global_haplotypes_v4(std::ostream &out, const gfa_wide::Graph &graph,
                                    std::uint32_t workers)
    {
        if (workers == 0u)
        {
            throw std::runtime_error("global haplotype writer requires at least one worker");
        }
        if (!can_write_global_haplotypes_v4(graph))
        {
            throw std::runtime_error("global haplotype v4 requires at most 2^31 graph nodes");
        }
        validate_haplotype_data(graph.nodes, graph.haplotype_paths, graph.haplotype_steps);

        write_packed_haplotype_header(out, graph.nodes, graph.haplotype_paths.size(),
                                      graph.haplotype_steps.size());
        write_parallel_paths(out, graph.haplotype_paths, workers);
        write_parallel_packed_steps(out, graph.haplotype_steps, workers);
        if (!out)
            throw std::runtime_error("cannot write global haplotypes");
    }

    struct GlobalHaplotypesV4StreamEncoder::Impl
    {
        std::ostream &out;
        std::uint32_t workers;
        // One end offset per record, and no traversal column is kept
        std::vector<std::uint64_t> ends;
        std::array<char, step_nodes_per_chunk * sizeof(std::uint32_t)> buffer{};
        std::size_t used = 0;
        std::uint64_t nodes = 0, total = 0, seen = 0, record = 0;
        bool begun = false, done = false, failed = false;
        Impl(std::ostream &destination, std::uint32_t count) : out(destination), workers(count) {}
        void flush()
        {
            write_bytes(out, buffer.data(), used);
            used = 0;
        }
        [[noreturn]] void reject(const char *message)
        {
            failed = true;
            throw std::runtime_error(message);
        }
    };

    GlobalHaplotypesV4StreamEncoder::GlobalHaplotypesV4StreamEncoder(std::ostream &out,
                                                                     std::uint32_t workers)
        : impl_(std::make_unique<Impl>(out, workers))
    {
        if (workers == 0u)
            impl_->reject("global haplotype writer requires at least one worker");
    }
    GlobalHaplotypesV4StreamEncoder::~GlobalHaplotypesV4StreamEncoder() = default;

    void GlobalHaplotypesV4StreamEncoder::begin(std::uint64_t graph_nodes,
                                                const std::vector<gfa_wide::HaplotypePath> &paths,
                                                std::uint64_t source_steps)
    {
        auto &s = *impl_;
        if (s.begun || s.failed)
            s.reject("global haplotype stream reused");
        if (graph_nodes > (std::uint64_t{1} << 31u))
            s.reject("global haplotype v4 requires at most 2^31 graph nodes");
        // Check everything before writing the first byte
        std::uint64_t end = 0;
        for (const auto &path : paths)
        {
            if (path.sense > 2u || path.step_begin != end || path.step_end < end ||
                path.step_end > source_steps)
                s.reject("invalid global haplotype stream path partition");
            end = path.step_end;
        }
        if (end != source_steps)
            s.reject("invalid global haplotype stream coverage");
        s.ends.reserve(paths.size());
        for (const auto &path : paths)
            s.ends.push_back(path.step_end);
        s.nodes = graph_nodes;
        s.total = source_steps;
        s.begun = true;
        try
        {
            write_packed_haplotype_header(s.out, graph_nodes, paths.size(), source_steps);
            write_parallel_paths(s.out, paths, s.workers);
            if (!s.out)
                s.reject("cannot write global haplotypes");
        }
        catch (...)
        {
            s.failed = true;
            throw;
        }
    }

    void GlobalHaplotypesV4StreamEncoder::step(std::uint64_t record, std::uint64_t node,
                                               std::uint8_t reverse)
    {
        steps(record, &node, &reverse, 1u);
    }

    void GlobalHaplotypesV4StreamEncoder::steps(std::uint64_t record,
                                                const std::uint64_t *nodes,
                                                const std::uint8_t *reverse_values,
                                                std::size_t count)
    {
        auto &s = *impl_;
        for (std::size_t index = 0; index < count; ++index)
        {
            const auto node = nodes[index];
            const auto reverse = reverse_values[index];
            if (!s.begun || s.done || s.failed || s.seen >= s.total || node >= s.nodes || reverse > 1u)
                s.reject("invalid global haplotype stream step");
            // Skip empty paths, but nonempty records must come in order
            while (s.record < s.ends.size() && s.ends[s.record] == s.seen)
                ++s.record;
            if (record != s.record)
                s.reject("invalid global haplotype stream record order");
            encode_packed_step(s.buffer.data() + s.used, node, reverse);
            s.used += sizeof(std::uint32_t);
            ++s.seen;
            if (s.used == s.buffer.size())
            {
                try
                {
                    s.flush();
                }
                catch (...)
                {
                    s.failed = true;
                    throw;
                }
            }
        }
    }

    void GlobalHaplotypesV4StreamEncoder::complete(std::uint64_t records,
                                                   std::uint64_t source_steps)
    {
        auto &s = *impl_;
        if (!s.begun || s.done || s.failed || records != s.ends.size() || source_steps != s.total ||
            s.seen != s.total)
            s.reject("incomplete global haplotype stream");
        try
        {
            s.flush();
            if (!s.out)
                s.reject("cannot write global haplotypes");
            s.done = true;
        }
        catch (...)
        {
            s.failed = true;
            throw;
        }
    }
    bool GlobalHaplotypesV4StreamEncoder::completed() const noexcept
    {
        return impl_->done && !impl_->failed;
    }

    namespace
    {
        constexpr std::array<char, 8> carrier_magic = {'B', 'F', 'C', 'A', 'R', 'R', '0', '1'};
        constexpr std::uint64_t carrier_header_bytes = 160;
        [[noreturn]] void carrier_fail(const char *what)
        {
            throw std::runtime_error(std::string("source carrier metadata: ") + what);
        }
        bool nonzero_digest(const SourceCarrierDigest &value)
        {
            return std::any_of(value.begin(), value.end(), [](auto b) { return b != 0; });
        }
        SourceCarrierDigest digest_bytes(const std::string &hex)
        {
            if (hex.size() != 64)
                carrier_fail("invalid SHA-256 length");
            SourceCarrierDigest result{};
            const auto nibble = [](char c) -> unsigned
            {
                if (c >= '0' && c <= '9')
                    return unsigned(c - '0');
                if (c >= 'a' && c <= 'f')
                    return unsigned(c - 'a' + 10);
                carrier_fail("invalid SHA-256 encoding");
            };
            for (std::size_t i = 0; i != result.size(); ++i)
                result[i] =
                    static_cast<std::uint8_t>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
            return result;
        }
        bool carrier_less(const SourceCarrierIdentity &a, const SourceCarrierIdentity &b)
        {
            return std::tie(a.sample, a.haplotype) < std::tie(b.sample, b.haplotype);
        }
        bool carrier_equal(const SourceCarrierIdentity &a, const SourceCarrierIdentity &b)
        {
            return a.sample == b.sample && a.haplotype == b.haplotype;
        }
        void validate_carrier_identity(const SourceCarrierIdentity &carrier)
        {
            if (carrier.sample.empty() || carrier.sample == "." || carrier.sample == "*" ||
                carrier.sample.find_first_of("\t\r\n") != std::string::npos ||
                carrier.sample.find('\0') != std::string::npos || carrier.haplotype.empty())
                carrier_fail("invalid biological carrier");
            std::uint64_t parsed = 0;
            const auto &hap = carrier.haplotype;
            const auto result = std::from_chars(hap.data(), hap.data() + hap.size(), parsed);
            if (result.ec != std::errc{} || result.ptr != hap.data() + hap.size() ||
                std::to_string(parsed) != hap)
                carrier_fail("haplotype is not canonical decimal uint64");
        }
        void validate_carrier_metadata(const SourceCarrierMetadata &metadata)
        {
            const auto &binding = metadata.bindings();
            const auto &carriers = metadata.carriers();
            const auto &records = metadata.record_carrier_ids();
            if (!nonzero_digest(binding.source_sha256) || !binding.graph_nodes ||
                !binding.physical_records || !binding.source_steps ||
                binding.physical_records != records.size() || carriers.empty() ||
                carriers.size() > records.size() || metadata.excluded_records() > records.size() ||
                binding.excluded_records != metadata.excluded_records())
                carrier_fail("incomplete biological capability");
            std::vector<std::uint8_t> seen(carriers.size(), 0);
            for (std::size_t i = 0; i != carriers.size(); ++i)
            {
                validate_carrier_identity(carriers[i]);
                if (i && !carrier_less(carriers[i - 1], carriers[i]))
                    carrier_fail("carrier table is not sorted unique");
            }
            for (auto id : records)
            {
                if (id >= carriers.size())
                    carrier_fail("physical carrier ID out of range");
                seen[static_cast<std::size_t>(id)] = 1;
            }
            if (std::find(seen.begin(), seen.end(), std::uint8_t{0}) != seen.end())
                carrier_fail("carrier table contains an unreferenced carrier");
        }

        // Hash the source bytes while the reader parses, so the file is read only once
        class CarrierHashInput final : public std::streambuf
        {
          public:
            explicit CarrierHashInput(std::istream &input) : input_(input) {}
            SourceCarrierDigest finish()
            {
                if (!eof_)
                    carrier_fail("strict source parser did not consume the complete source");
                return digest_bytes(hash_.finish_hex());
            }

          protected:
            int_type underflow() override
            {
                if (gptr() && gptr() != egptr())
                    return traits_type::to_int_type(*gptr());
                if (eof_)
                    return traits_type::eof();
                input_.read(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
                const auto count = input_.gcount();
                if (input_.bad() || (input_.fail() && !input_.eof()))
                    carrier_fail("source read failed");
                if (count == 0)
                {
                    eof_ = true;
                    return traits_type::eof();
                }
                hash_.update(std::string_view(buffer_.data(), static_cast<std::size_t>(count)));
                setg(buffer_.data(), buffer_.data(), buffer_.data() + count);
                return traits_type::to_int_type(*gptr());
            }

          private:
            std::istream &input_;
            bfcore::Sha256 hash_;
            std::array<char, 65536> buffer_{};
            bool eof_ = false;
        };
        bool same_carrier_source_file(const struct stat &a, const struct stat &b)
        {
            return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
                   a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
                   a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
        }
    }

    SourceCarrierMetadata prepare_source_carrier_metadata(const std::filesystem::path &source,
                                                          const gfa_wide::Graph &graph)
    {
        namespace reference = bubblefinder::stats::provenance::source;
        struct stat before
        {
        }, after{};
        if (::stat(source.c_str(), &before) != 0 || !S_ISREG(before.st_mode))
            carrier_fail("source must be a regular file");
        std::ifstream file(source, std::ios::binary);
        if (!file)
            carrier_fail("cannot open strict source");
        CarrierHashInput buffer(file);
        std::istream input(&buffer);
        // Behave like the reference parser and pass on I/O errors
        input.exceptions(std::ios::badbit);
        const auto strict = reference::parse_gfa_paths(input, source.string());
        SourceCarrierMetadata result;
        result.bindings_.source_sha256 = buffer.finish();
        if (::stat(source.c_str(), &after) != 0 || !same_carrier_source_file(before, after))
            carrier_fail("source changed during strict preparation");
        if (strict.empty() || strict.size() != graph.haplotype_paths.size() ||
            graph.haplotype_steps.nodes.size() != graph.haplotype_steps.reverse.size())
            carrier_fail("strict/wide physical path coverage differs");
        result.bindings_.graph_nodes = graph.node_count();
        result.bindings_.physical_records = strict.size();
        result.bindings_.source_steps = graph.haplotype_steps.size();
        result.carriers_.reserve(strict.size());
        std::uint64_t expected_step = 0;
        for (std::size_t i = 0; i != strict.size(); ++i)
        {
            const auto &path = strict[i];
            const auto &wide = graph.haplotype_paths[i];
            if (path.source_record_ordinal != i + 1u || wide.input_ordinal != i ||
                path.record_type != wide.kind || path.eligible != wide.eligible ||
                wide.step_begin != expected_step || wide.step_begin >= wide.step_end ||
                wide.step_end > graph.haplotype_steps.size() ||
                wide.step_end - wide.step_begin != path.endpoints.size())
                carrier_fail("strict/wide physical ordinal, eligibility or step span differs");
            if (wide.kind == 'P')
            {
                if (path.name != wide.name)
                    carrier_fail("P physical name differs");
            }
            else if (wide.kind == 'W')
            {
                if (path.sample != wide.sample ||
                    path.haplotype != std::to_string(wide.haplotype) || path.contig != wide.locus)
                    carrier_fail("W structured identity differs");
            }
            else
                carrier_fail("unknown physical record kind");
            for (std::size_t j = 0; j != path.endpoints.size(); ++j)
            {
                const auto step = static_cast<std::size_t>(wide.step_begin) + j;
                const auto node = graph.haplotype_steps.nodes[step];
                if (node >= graph.node_count() || graph.haplotype_steps.reverse[step] > 1 ||
                    path.endpoints[j].name != graph.node_name_string(node) ||
                    path.endpoints[j].reverse != (graph.haplotype_steps.reverse[step] != 0))
                    carrier_fail("strict/wide path endpoint or orientation differs");
            }
            expected_step = wide.step_end;
            if (!path.eligible)
                ++result.excluded_;
            result.carriers_.push_back({path.sample, path.haplotype});
        }
        if (expected_step != graph.haplotype_steps.size())
            carrier_fail("physical paths leave uncovered source steps");
        std::sort(result.carriers_.begin(), result.carriers_.end(), carrier_less);
        result.carriers_.erase(
            std::unique(result.carriers_.begin(), result.carriers_.end(), carrier_equal),
            result.carriers_.end());
        result.records_.reserve(strict.size());
        for (const auto &path : strict)
        {
            const SourceCarrierIdentity key{path.sample, path.haplotype};
            const auto found = std::lower_bound(result.carriers_.begin(), result.carriers_.end(),
                                                key, carrier_less);
            if (found == result.carriers_.end() || !carrier_equal(*found, key))
                carrier_fail("carrier disappeared during canonicalization");
            result.records_.push_back(static_cast<std::uint64_t>(found - result.carriers_.begin()));
        }
        result.bindings_.excluded_records = result.excluded_;
        validate_carrier_metadata(result);
        return result;
    }

    void write_source_carrier_metadata(std::ostream &out, const SourceCarrierMetadata &metadata,
                                       const SourceCarrierDigest &globname,
                                       const SourceCarrierDigest &globhaps)
    {
        validate_carrier_metadata(metadata);
        if (!nonzero_digest(globname) || !nonzero_digest(globhaps))
            carrier_fail("exact GLOBNAME/GLOBHAPS payload bindings required");
        write_bytes(out, carrier_magic.data(), carrier_magic.size());
        write_number<std::uint32_t>(out, 1); // format version
        write_number<std::uint32_t>(out, 0); // reserved flags
        const auto &binding = metadata.bindings_;
        write_number<std::uint64_t>(out, binding.graph_nodes);
        write_number<std::uint64_t>(out, binding.physical_records);
        write_number<std::uint64_t>(out, binding.source_steps);
        write_number<std::uint64_t>(out, metadata.carriers_.size());
        write_number<std::uint64_t>(out, metadata.excluded_);
        for (const auto *digest : {&binding.source_sha256, &globname, &globhaps})
            write_bytes(out, reinterpret_cast<const char *>(digest->data()), digest->size());
        write_number<std::uint32_t>(out,
                                    1); // rule 1, group path pieces by source haplotype and OR them
        write_number<std::uint32_t>(out, 0);
        for (const auto &carrier : metadata.carriers_)
        {
            write_string(out, carrier.sample);
            write_string(out, carrier.haplotype);
        }
        for (auto id : metadata.records_)
            write_number<std::uint64_t>(out, id);
        if (!out)
            carrier_fail("CARRMETA write failed");
    }

    SourceCarrierMetadata read_source_carrier_metadata(std::istream &in, std::uint64_t bytes,
                                                       const SourceCarrierBindings &expected)
    {
        if (bytes < carrier_header_bytes)
            carrier_fail("missing/truncated CARRMETA evidence");
        if (!nonzero_digest(expected.source_sha256) || !nonzero_digest(expected.globname_sha256) ||
            !nonzero_digest(expected.globhaps_sha256))
            carrier_fail("external source/section binding required");
        std::array<char, 8> magic_read{};
        read_bytes(in, magic_read.data(), magic_read.size());
        if (magic_read != carrier_magic || read_number<std::uint32_t>(in) != 1 ||
            read_number<std::uint32_t>(in) != 0)
            carrier_fail("unsupported CARRMETA header");
        SourceCarrierMetadata result;
        auto &binding = result.bindings_;
        binding.graph_nodes = read_number<std::uint64_t>(in);
        binding.physical_records = read_number<std::uint64_t>(in);
        binding.source_steps = read_number<std::uint64_t>(in);
        const auto carrier_count = read_number<std::uint64_t>(in);
        result.excluded_ = read_number<std::uint64_t>(in);
        binding.excluded_records = result.excluded_;
        for (auto *digest :
             {&binding.source_sha256, &binding.globname_sha256, &binding.globhaps_sha256})
            read_bytes(in, reinterpret_cast<char *>(digest->data()), digest->size());
        if (read_number<std::uint32_t>(in) != 1 || read_number<std::uint32_t>(in) != 0)
            carrier_fail("unsupported carrier semantics");
        if (binding.source_sha256 != expected.source_sha256 ||
            binding.globname_sha256 != expected.globname_sha256 ||
            binding.globhaps_sha256 != expected.globhaps_sha256 ||
            binding.graph_nodes != expected.graph_nodes ||
            binding.physical_records != expected.physical_records ||
            binding.source_steps != expected.source_steps ||
            binding.excluded_records != expected.excluded_records)
            carrier_fail("source/GLOBNAME/GLOBHAPS binding mismatch");
        std::uint64_t remaining = bytes - carrier_header_bytes;
        if (binding.physical_records > remaining / 8 || carrier_count > binding.physical_records)
            carrier_fail("invalid carrier column sizes");
        const auto record_bytes = binding.physical_records * 8;
        std::uint64_t table_bytes = remaining - record_bytes;
        if (carrier_count >
            table_bytes / 18) // each entry has two non empty strings with length prefixes
            carrier_fail("truncated carrier dictionary");
        result.carriers_.reserve(as_size(carrier_count));
        for (std::uint64_t i = 0; i != carrier_count; ++i)
            result.carriers_.push_back(
                {read_string(in, table_bytes), read_string(in, table_bytes)});
        if (table_bytes != 0)
            carrier_fail("carrier table has trailing bytes");
        result.records_.resize(as_size(binding.physical_records));
        for (auto &id : result.records_)
            id = read_number<std::uint64_t>(in);
        validate_carrier_metadata(result);
        return result;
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

// Writes and reads the haplotype section of the partition index, version 3.
namespace spqr_partition_index::haplotypes_v3
{
    namespace
    {

        constexpr std::array<char, 8> magic = {'B', 'F', 'H', 'A', 'P', 'S', '\0', '\0'};

        constexpr std::uint32_t explicit_eligibility_flag = 1u << 0;
        constexpr std::uint32_t metadata_sha256_flag = 1u << 1;
        constexpr std::uint32_t header_sha256_flag = 1u << 2;
        constexpr std::uint32_t producer_receipts_flag = 1u << 3;
        constexpr std::uint32_t required_flags = explicit_eligibility_flag | metadata_sha256_flag |
                                                 header_sha256_flag | producer_receipts_flag;

        constexpr std::size_t off_version = 8;
        constexpr std::size_t off_header_bytes = 12;
        constexpr std::size_t off_evidence_kind = 16;
        constexpr std::size_t off_flags = 20;
        constexpr std::size_t off_total_bytes = 24;
        constexpr std::size_t off_graph_nodes = 32;
        constexpr std::size_t off_record_count = 40;
        constexpr std::size_t off_forward_steps = 48;
        constexpr std::size_t off_metadata_offset = 56;
        constexpr std::size_t off_metadata_bytes = 64;
        constexpr std::size_t off_simple_sds_elements = 72;
        constexpr std::size_t off_index_size = 80;
        constexpr std::size_t off_sequences = 88;
        constexpr std::size_t off_paths = 96;
        constexpr std::size_t off_alphabet_size = 104;
        constexpr std::size_t off_first_node = 112;
        constexpr std::size_t off_effective_records = 120;
        constexpr std::size_t off_da_samples = 128;
        constexpr std::size_t off_metadata_paths = 136;
        constexpr std::size_t off_metadata_samples = 144;
        constexpr std::size_t off_metadata_haplotypes = 152;
        constexpr std::size_t off_metadata_contigs = 160;
        constexpr std::size_t off_projection_source = 168;
        constexpr std::size_t off_projection_mode = 169;
        constexpr std::size_t off_projection_storage = 170;
        constexpr std::size_t off_projection_orientation = 171;
        constexpr std::size_t off_projection_reserved = 172;
        constexpr std::size_t projection_reserved_bytes = 4;
        constexpr std::size_t off_mapped_raw_nodes = 176;
        constexpr std::size_t off_global_ordinal_count = 184;
        constexpr std::size_t off_many_to_one = 192;
        constexpr std::size_t off_forward_continuations = 200;
        constexpr std::size_t off_reverse_continuations = 208;
        constexpr std::size_t off_raw_id_min = 216;
        constexpr std::size_t off_raw_id_max = 224;
        constexpr std::size_t off_raw_id_span = 232;
        constexpr std::size_t off_global_ordinal_min = 240;
        constexpr std::size_t off_global_ordinal_max = 248;
        constexpr std::size_t off_global_ordinal_span = 256;
        constexpr std::size_t off_hapgbwt_header_sha256 = 264;
        constexpr std::size_t off_hapgbwt_payload_sha256 = 296;
        constexpr std::size_t off_hapgbwt_projection_sha256 = 328;
        constexpr std::size_t off_projection_mapping_sha256 = 360;
        constexpr std::size_t off_projection_globnam_sha256 = 392;
        constexpr std::size_t off_metadata_sha256 = 424;
        constexpr std::size_t off_header_sha256 = 456;
        constexpr std::size_t off_reserved_tail = 488;
        constexpr std::size_t reserved_tail_bytes = 24;
        constexpr std::uint64_t minimum_record_bytes = 72;

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid GLOBHAPS v3: ") + detail);
        }

        [[noreturn]] void build_fail(const char *detail)
        {
            throw std::runtime_error(std::string("cannot write GLOBHAPS v3: ") + detail);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *detail)
        {
            if (right > std::numeric_limits<std::uint64_t>::max() - left)
            {
                build_fail(detail);
            }
            return left + right;
        }

        std::uint64_t checked_incremental_span(std::uint64_t first, std::uint64_t last,
                                               const char *detail)
        {
            if (last < first || last - first == std::numeric_limits<std::uint64_t>::max())
            {
                fail(detail);
            }
            return last - first + 1u;
        }

        std::size_t as_size(std::uint64_t value, const char *detail)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail(detail);
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t as_u64(std::size_t value, const char *detail)
        {
            if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t))
            {
                if (value > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()))
                {
                    build_fail(detail);
                }
            }
            return static_cast<std::uint64_t>(value);
        }

        bool is_zero_digest(const Sha256Digest &digest) noexcept
        {
            return std::all_of(digest.begin(), digest.end(),
                               [](std::uint8_t value) { return value == 0; });
        }

        class Sha256
        {
          public:
            Sha256() : context_(EVP_MD_CTX_new(), &EVP_MD_CTX_free)
            {
                if (!context_ || EVP_DigestInit_ex(context_.get(), EVP_sha256(), nullptr) != 1)
                {
                    throw std::runtime_error("cannot initialize GLOBHAPS v3 SHA-256");
                }
            }

            void update(const void *data, std::size_t size)
            {
                if (finished_)
                {
                    throw std::runtime_error("GLOBHAPS v3 SHA-256 finalized twice");
                }
                if (size != 0 && EVP_DigestUpdate(context_.get(), data, size) != 1)
                {
                    throw std::runtime_error("cannot update GLOBHAPS v3 SHA-256");
                }
            }

            Sha256Digest finish()
            {
                if (finished_)
                {
                    throw std::runtime_error("GLOBHAPS v3 SHA-256 finalized twice");
                }
                finished_ = true;
                Sha256Digest result{};
                unsigned int size = 0;
                if (EVP_DigestFinal_ex(context_.get(), result.data(), &size) != 1 ||
                    size != result.size())
                {
                    throw std::runtime_error("cannot finalize GLOBHAPS v3 SHA-256");
                }
                return result;
            }

          private:
            std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context_;
            bool finished_ = false;
        };

        Sha256Digest sha256(const void *data, std::size_t size)
        {
            Sha256 digest;
            digest.update(data, size);
            return digest.finish();
        }

        void write_bytes(std::ostream &out, const void *data, std::size_t size)
        {
            constexpr std::size_t chunk_bytes = 1u << 20;
            const char *cursor = static_cast<const char *>(data);
            while (size != 0)
            {
                const std::size_t chunk = std::min(size, chunk_bytes);
                out.write(cursor, static_cast<std::streamsize>(chunk));
                if (!out)
                    build_fail("output stream");
                cursor += chunk;
                size -= chunk;
            }
        }

        void read_bytes(std::istream &in, void *data, std::size_t size)
        {
            constexpr std::size_t chunk_bytes = 1u << 20;
            char *cursor = static_cast<char *>(data);
            while (size != 0)
            {
                const std::size_t chunk = std::min(size, chunk_bytes);
                in.read(cursor, static_cast<std::streamsize>(chunk));
                if (!in)
                    fail("truncated section");
                cursor += chunk;
                size -= chunk;
            }
        }

        template <std::size_t Size>
        void put_u32(std::array<std::uint8_t, Size> &bytes, std::size_t offset, std::uint32_t value)
        {
            for (unsigned index = 0; index != 4; ++index)
            {
                bytes[offset + index] = static_cast<std::uint8_t>(value >> (index * 8u));
            }
        }

        template <std::size_t Size>
        void put_u64(std::array<std::uint8_t, Size> &bytes, std::size_t offset, std::uint64_t value)
        {
            for (unsigned index = 0; index != 8; ++index)
            {
                bytes[offset + index] = static_cast<std::uint8_t>(value >> (index * 8u));
            }
        }

        std::uint32_t read_u32(const std::array<std::uint8_t, disk_header_bytes> &bytes,
                               std::size_t offset)
        {
            return static_cast<std::uint32_t>(bytes[offset]) |
                   (static_cast<std::uint32_t>(bytes[offset + 1]) << 8u) |
                   (static_cast<std::uint32_t>(bytes[offset + 2]) << 16u) |
                   (static_cast<std::uint32_t>(bytes[offset + 3]) << 24u);
        }

        std::uint64_t read_u64(const std::array<std::uint8_t, disk_header_bytes> &bytes,
                               std::size_t offset)
        {
            std::uint64_t value = 0;
            for (unsigned index = 0; index != 8; ++index)
            {
                value |= static_cast<std::uint64_t>(bytes[offset + index]) << (index * 8u);
            }
            return value;
        }

        void require_zero(const std::array<std::uint8_t, disk_header_bytes> &bytes,
                          std::size_t offset, std::size_t count, const char *detail)
        {
            for (std::size_t index = 0; index != count; ++index)
            {
                if (bytes[offset + index] != 0)
                    fail(detail);
            }
        }

        template <std::size_t Size>
        void put_digest(std::array<std::uint8_t, Size> &bytes, std::size_t offset,
                        const Sha256Digest &digest)
        {
            std::copy(digest.begin(), digest.end(), bytes.begin() + offset);
        }

        Sha256Digest read_digest(const std::array<std::uint8_t, disk_header_bytes> &bytes,
                                 std::size_t offset)
        {
            Sha256Digest result{};
            std::copy_n(bytes.begin() + offset, result.size(), result.begin());
            return result;
        }

        struct HashSink
        {
            explicit HashSink(Sha256 &value) : digest(value) {}
            void put(const void *data, std::size_t size) { digest.update(data, size); }
            Sha256 &digest;
        };

        struct StreamSink
        {
            explicit StreamSink(std::ostream &value) : out(value) {}
            void put(const void *data, std::size_t size) { write_bytes(out, data, size); }
            std::ostream &out;
        };

        template <class Sink> void emit_u64(Sink &sink, std::uint64_t value)
        {
            std::array<std::uint8_t, 8> bytes{};
            for (unsigned index = 0; index != bytes.size(); ++index)
            {
                bytes[index] = static_cast<std::uint8_t>(value >> (index * 8u));
            }
            sink.put(bytes.data(), bytes.size());
        }

        template <class Sink> void emit_string(Sink &sink, const std::string &value)
        {
            emit_u64(sink, as_u64(value.size(), "string is too large"));
            sink.put(value.data(), value.size());
        }

        template <class Sink> void emit_record(Sink &sink, const Record &record)
        {
            emit_u64(sink, record.record_ordinal);
            emit_string(sink, record.name);
            emit_string(sink, record.sample);
            emit_string(sink, record.locus);
            emit_u64(sink, record.haplotype);
            emit_u64(sink, record.phase_block);
            const std::array<std::uint8_t, 8> flags = {
                record.sense,
                static_cast<std::uint8_t>(record.eligible ? 1u : 0u),
                0,
                0,
                0,
                0,
                0,
                0};
            sink.put(flags.data(), flags.size());
            emit_u64(sink, record.range_begin);
            emit_u64(sink, record.range_end);
        }

        std::uint64_t serialized_record_bytes(const Record &record)
        {
            std::uint64_t result = minimum_record_bytes;
            result = checked_add(result, record.name.size(), "record size overflow");
            result = checked_add(result, record.sample.size(), "record size overflow");
            result = checked_add(result, record.locus.size(), "record size overflow");
            return result;
        }

        struct RecordValidation
        {
            std::uint64_t metadata_bytes = 0;
            std::uint64_t forward_steps = 0;
        };

        RecordValidation validate_records(const std::vector<Record> &records)
        {
            RecordValidation result;
            std::uint64_t expected_begin = 0;
            for (std::size_t index = 0; index != records.size(); ++index)
            {
                const Record &record = records[index];
                if (record.record_ordinal != index)
                {
                    build_fail("record ordinals must be dense and ordered");
                }
                if (record.sense > 2)
                    build_fail("record sense");
                if (record.range_begin != expected_begin || record.range_end <= record.range_begin)
                {
                    build_fail("record ranges must be nonempty and contiguous");
                }
                expected_begin = record.range_end;
                result.metadata_bytes =
                    checked_add(result.metadata_bytes, serialized_record_bytes(record),
                                "metadata size overflow");
            }
            result.forward_steps = expected_begin;
            return result;
        }

        bool same_counts(const embedded_gbwt::Counts &left,
                         const embedded_gbwt::Counts &right) noexcept
        {
            return left.simple_sds_elements == right.simple_sds_elements &&
                   left.index_size == right.index_size && left.sequences == right.sequences &&
                   left.paths == right.paths && left.alphabet_size == right.alphabet_size &&
                   left.first_node == right.first_node &&
                   left.effective_records == right.effective_records &&
                   left.da_samples == right.da_samples &&
                   left.metadata_paths == right.metadata_paths &&
                   left.metadata_samples == right.metadata_samples &&
                   left.metadata_haplotypes == right.metadata_haplotypes &&
                   left.metadata_contigs == right.metadata_contigs;
        }

        bool same_digests(const embedded_gbwt::Digests &left,
                          const embedded_gbwt::Digests &right) noexcept
        {
            return left.header_sha256 == right.header_sha256 &&
                   left.payload_sha256 == right.payload_sha256;
        }

        bool same_projection(const spqr_haplotype_projection::ProjectionReceipt &left,
                             const spqr_haplotype_projection::ProjectionReceipt &right) noexcept
        {
            return left.source == right.source && left.mode == right.mode &&
                   left.storage == right.storage && left.orientation == right.orientation &&
                   left.mapped_raw_nodes == right.mapped_raw_nodes &&
                   left.global_ordinal_count == right.global_ordinal_count &&
                   left.many_to_one_global_ordinals == right.many_to_one_global_ordinals &&
                   left.forward_continuations == right.forward_continuations &&
                   left.reverse_continuations == right.reverse_continuations &&
                   left.raw_id_min == right.raw_id_min && left.raw_id_max == right.raw_id_max &&
                   left.raw_id_span == right.raw_id_span &&
                   left.global_ordinal_min == right.global_ordinal_min &&
                   left.global_ordinal_max == right.global_ordinal_max &&
                   left.global_ordinal_span == right.global_ordinal_span &&
                   left.mapping_sha256 == right.mapping_sha256 &&
                   left.globnam_sha256 == right.globnam_sha256;
        }

        void validate_projection(const spqr_haplotype_projection::ProjectionReceipt &projection,
                                 std::uint64_t graph_nodes, bool building)
        {
            const auto reject = [&](const char *detail)
            {
                if (building)
                    build_fail(detail);
                fail(detail);
            };
            using namespace spqr_haplotype_projection;
            if (projection.source != ProjectionSource::Gbwt)
            {
                reject("projection source is not GBWT");
            }
            if (projection.mode != ProjectionMode::NodeOnly &&
                projection.mode != ProjectionMode::SegmentManyToOne)
            {
                reject("projection mode");
            }
            if (projection.storage != ProjectionStorage::Dense32 &&
                projection.storage != ProjectionStorage::Rank)
            {
                reject("projection storage");
            }
            if (projection.orientation !=
                OrientationPolicy::RawIdWithExplicitForwardReverseContinuation)
            {
                reject("projection orientation");
            }
            if (projection.global_ordinal_count != graph_nodes)
            {
                reject("projection global count");
            }
            if (is_zero_digest(projection.mapping_sha256) ||
                is_zero_digest(projection.globnam_sha256))
            {
                reject("missing projection digest");
            }
            if (projection.forward_continuations > projection.mapped_raw_nodes ||
                projection.reverse_continuations > projection.mapped_raw_nodes ||
                projection.many_to_one_global_ordinals > graph_nodes)
            {
                reject("projection counters");
            }
            if (projection.mapped_raw_nodes == 0)
            {
                if (projection.raw_id_min != 0 || projection.raw_id_max != 0 ||
                    projection.raw_id_span != 0 || graph_nodes != 0)
                {
                    reject("empty raw projection bounds");
                }
            }
            else
            {
                if (projection.raw_id_max < projection.raw_id_min ||
                    projection.raw_id_span != checked_incremental_span(projection.raw_id_min,
                                                                       projection.raw_id_max,
                                                                       "raw projection span") ||
                    projection.mapped_raw_nodes > projection.raw_id_span)
                {
                    reject("raw projection bounds");
                }
            }
            if (graph_nodes == 0)
            {
                if (projection.global_ordinal_min != 0 || projection.global_ordinal_max != 0 ||
                    projection.global_ordinal_span != 0)
                {
                    reject("empty global projection bounds");
                }
            }
            else if (projection.global_ordinal_min != 0 ||
                     projection.global_ordinal_max != graph_nodes - 1u ||
                     projection.global_ordinal_span != graph_nodes)
            {
                reject("global projection bounds");
            }
        }

        void validate_producer_binding(
            std::uint64_t graph_nodes, std::uint64_t record_count, std::uint64_t forward_step_count,
            const embedded_gbwt::Counts &counts, const embedded_gbwt::Digests &digests,
            const embedded_gbwt::ProjectionDigest &hapgbwt_projection,
            const spqr_haplotype_projection::ProjectionReceipt &projection, bool building)
        {
            const auto reject = [&](const char *detail)
            {
                if (building)
                    build_fail(detail);
                fail(detail);
            };
            if (record_count > std::numeric_limits<std::uint64_t>::max() / 2u)
            {
                reject("record count overflow");
            }
            if (forward_step_count > std::numeric_limits<std::uint64_t>::max() / 2u)
            {
                reject("forward step count overflow");
            }
            if (record_count > std::numeric_limits<std::uint64_t>::max() - forward_step_count ||
                record_count + forward_step_count > std::numeric_limits<std::uint64_t>::max() / 2u)
            {
                reject("HAPGBWT node-plus-endmarker count overflow");
            }
            const std::uint64_t expected_index_size = (forward_step_count + record_count) * 2u;
            if (counts.paths != record_count || counts.metadata_paths != record_count ||
                counts.sequences != record_count * 2u)
            {
                reject("HAPGBWT path counts");
            }
            if (counts.index_size != expected_index_size)
            {
                reject("HAPGBWT forward step count");
            }
            if (is_zero_digest(digests.header_sha256) || is_zero_digest(digests.payload_sha256) ||
                is_zero_digest(hapgbwt_projection.sha256))
            {
                reject("missing HAPGBWT digest");
            }
            validate_projection(projection, graph_nodes, building);
            if (hapgbwt_projection.sha256 != projection.mapping_sha256)
            {
                reject("HAPGBWT/projection digest mismatch");
            }
        }

        template <std::size_t Size>
        void encode_counts(std::array<std::uint8_t, Size> &header,
                           const embedded_gbwt::Counts &counts)
        {
            put_u64(header, off_simple_sds_elements, counts.simple_sds_elements);
            put_u64(header, off_index_size, counts.index_size);
            put_u64(header, off_sequences, counts.sequences);
            put_u64(header, off_paths, counts.paths);
            put_u64(header, off_alphabet_size, counts.alphabet_size);
            put_u64(header, off_first_node, counts.first_node);
            put_u64(header, off_effective_records, counts.effective_records);
            put_u64(header, off_da_samples, counts.da_samples);
            put_u64(header, off_metadata_paths, counts.metadata_paths);
            put_u64(header, off_metadata_samples, counts.metadata_samples);
            put_u64(header, off_metadata_haplotypes, counts.metadata_haplotypes);
            put_u64(header, off_metadata_contigs, counts.metadata_contigs);
        }

        embedded_gbwt::Counts
        decode_counts(const std::array<std::uint8_t, disk_header_bytes> &header)
        {
            embedded_gbwt::Counts result;
            result.simple_sds_elements = read_u64(header, off_simple_sds_elements);
            result.index_size = read_u64(header, off_index_size);
            result.sequences = read_u64(header, off_sequences);
            result.paths = read_u64(header, off_paths);
            result.alphabet_size = read_u64(header, off_alphabet_size);
            result.first_node = read_u64(header, off_first_node);
            result.effective_records = read_u64(header, off_effective_records);
            result.da_samples = read_u64(header, off_da_samples);
            result.metadata_paths = read_u64(header, off_metadata_paths);
            result.metadata_samples = read_u64(header, off_metadata_samples);
            result.metadata_haplotypes = read_u64(header, off_metadata_haplotypes);
            result.metadata_contigs = read_u64(header, off_metadata_contigs);
            return result;
        }

        template <std::size_t Size>
        void encode_projection(std::array<std::uint8_t, Size> &header,
                               const spqr_haplotype_projection::ProjectionReceipt &projection)
        {
            header[off_projection_source] = static_cast<std::uint8_t>(projection.source);
            header[off_projection_mode] = static_cast<std::uint8_t>(projection.mode);
            header[off_projection_storage] = static_cast<std::uint8_t>(projection.storage);
            header[off_projection_orientation] = static_cast<std::uint8_t>(projection.orientation);
            put_u64(header, off_mapped_raw_nodes, projection.mapped_raw_nodes);
            put_u64(header, off_global_ordinal_count, projection.global_ordinal_count);
            put_u64(header, off_many_to_one, projection.many_to_one_global_ordinals);
            put_u64(header, off_forward_continuations, projection.forward_continuations);
            put_u64(header, off_reverse_continuations, projection.reverse_continuations);
            put_u64(header, off_raw_id_min, projection.raw_id_min);
            put_u64(header, off_raw_id_max, projection.raw_id_max);
            put_u64(header, off_raw_id_span, projection.raw_id_span);
            put_u64(header, off_global_ordinal_min, projection.global_ordinal_min);
            put_u64(header, off_global_ordinal_max, projection.global_ordinal_max);
            put_u64(header, off_global_ordinal_span, projection.global_ordinal_span);
            put_digest(header, off_projection_mapping_sha256, projection.mapping_sha256);
            put_digest(header, off_projection_globnam_sha256, projection.globnam_sha256);
        }

        spqr_haplotype_projection::ProjectionReceipt
        decode_projection(const std::array<std::uint8_t, disk_header_bytes> &header)
        {
            using namespace spqr_haplotype_projection;
            ProjectionReceipt result;
            result.source = static_cast<ProjectionSource>(header[off_projection_source]);
            result.mode = static_cast<ProjectionMode>(header[off_projection_mode]);
            result.storage = static_cast<ProjectionStorage>(header[off_projection_storage]);
            result.orientation = static_cast<OrientationPolicy>(header[off_projection_orientation]);
            result.mapped_raw_nodes = read_u64(header, off_mapped_raw_nodes);
            result.global_ordinal_count = read_u64(header, off_global_ordinal_count);
            result.many_to_one_global_ordinals = read_u64(header, off_many_to_one);
            result.forward_continuations = read_u64(header, off_forward_continuations);
            result.reverse_continuations = read_u64(header, off_reverse_continuations);
            result.raw_id_min = read_u64(header, off_raw_id_min);
            result.raw_id_max = read_u64(header, off_raw_id_max);
            result.raw_id_span = read_u64(header, off_raw_id_span);
            result.global_ordinal_min = read_u64(header, off_global_ordinal_min);
            result.global_ordinal_max = read_u64(header, off_global_ordinal_max);
            result.global_ordinal_span = read_u64(header, off_global_ordinal_span);
            result.mapping_sha256 = read_digest(header, off_projection_mapping_sha256);
            result.globnam_sha256 = read_digest(header, off_projection_globnam_sha256);
            return result;
        }

        std::array<std::uint8_t, disk_header_bytes>
        make_header(std::uint64_t graph_nodes, std::uint64_t record_count,
                    const RecordValidation &record_validation,
                    const embedded_gbwt::Receipt &hapgbwt,
                    const spqr_haplotype_projection::ProjectionReceipt &projection,
                    const Sha256Digest &metadata_digest)
        {
            std::array<std::uint8_t, disk_header_bytes> header{};
            std::copy(magic.begin(), magic.end(), header.begin());
            put_u32(header, off_version, format_version);
            put_u32(header, off_header_bytes, disk_header_bytes);
            put_u32(header, off_evidence_kind,
                    static_cast<std::uint32_t>(EvidenceKind::embedded_hapgbwt));
            put_u32(header, off_flags, required_flags);
            put_u64(header, off_total_bytes,
                    checked_add(disk_header_bytes, record_validation.metadata_bytes,
                                "section size overflow"));
            put_u64(header, off_graph_nodes, graph_nodes);
            put_u64(header, off_record_count, record_count);
            put_u64(header, off_forward_steps, record_validation.forward_steps);
            put_u64(header, off_metadata_offset, disk_header_bytes);
            put_u64(header, off_metadata_bytes, record_validation.metadata_bytes);

            encode_counts(header, hapgbwt.counts());
            encode_projection(header, projection);
            put_digest(header, off_hapgbwt_header_sha256, hapgbwt.digests().header_sha256);
            put_digest(header, off_hapgbwt_payload_sha256, hapgbwt.digests().payload_sha256);
            put_digest(header, off_hapgbwt_projection_sha256, hapgbwt.projection_digest().sha256);
            put_digest(header, off_metadata_sha256, metadata_digest);

            const Sha256Digest header_digest = sha256(header.data(), header.size());
            put_digest(header, off_header_sha256, header_digest);
            return header;
        }

        void read_hashed(std::istream &in, void *data, std::size_t size, std::uint64_t &remaining,
                         Sha256 &digest)
        {
            if (size > remaining)
                fail("truncated metadata");
            read_bytes(in, data, size);
            digest.update(data, size);
            remaining -= size;
        }

        std::uint64_t read_hashed_u64(std::istream &in, std::uint64_t &remaining, Sha256 &digest)
        {
            std::array<std::uint8_t, 8> bytes{};
            read_hashed(in, bytes.data(), bytes.size(), remaining, digest);
            std::uint64_t value = 0;
            for (unsigned index = 0; index != bytes.size(); ++index)
            {
                value |= static_cast<std::uint64_t>(bytes[index]) << (index * 8u);
            }
            return value;
        }

        std::string read_hashed_string(std::istream &in, std::uint64_t &remaining, Sha256 &digest)
        {
            const std::uint64_t length = read_hashed_u64(in, remaining, digest);
            if (length > remaining)
                fail("string length");
            std::string result(as_size(length, "string size"), '\0');
            read_hashed(in, result.data(), result.size(), remaining, digest);
            return result;
        }

        Record read_record(std::istream &in, std::uint64_t &remaining, Sha256 &digest)
        {
            Record result;
            result.record_ordinal = read_hashed_u64(in, remaining, digest);
            result.name = read_hashed_string(in, remaining, digest);
            result.sample = read_hashed_string(in, remaining, digest);
            result.locus = read_hashed_string(in, remaining, digest);
            result.haplotype = read_hashed_u64(in, remaining, digest);
            result.phase_block = read_hashed_u64(in, remaining, digest);

            std::array<std::uint8_t, 8> flags{};
            read_hashed(in, flags.data(), flags.size(), remaining, digest);
            result.sense = flags[0];
            if (flags[1] > 1)
                fail("eligibility byte");
            result.eligible = flags[1] != 0;
            for (std::size_t index = 2; index != flags.size(); ++index)
            {
                if (flags[index] != 0)
                    fail("record reserved bytes");
            }

            result.range_begin = read_hashed_u64(in, remaining, digest);
            result.range_end = read_hashed_u64(in, remaining, digest);
            return result;
        }

        void validate_loaded_records(const std::vector<Record> &records,
                                     std::uint64_t forward_steps)
        {
            std::uint64_t expected_begin = 0;
            for (std::size_t index = 0; index != records.size(); ++index)
            {
                const Record &record = records[index];
                if (record.record_ordinal != index)
                    fail("record ordinal");
                if (record.sense > 2)
                    fail("record sense");
                if (record.range_begin != expected_begin || record.range_end <= record.range_begin)
                {
                    fail("record range");
                }
                expected_begin = record.range_end;
            }
            if (expected_begin != forward_steps)
                fail("forward step count");
        }

    }

    void Receipt::require_bound_sources(
        const embedded_gbwt::Receipt &hapgbwt,
        const spqr_haplotype_projection::ProjectionCapability &projection) const
    {
        if (evidence_kind_ != EvidenceKind::embedded_hapgbwt ||
            !same_counts(hapgbwt_counts_, hapgbwt.counts()) ||
            !same_digests(hapgbwt_digests_, hapgbwt.digests()) ||
            hapgbwt_projection_.sha256 != hapgbwt.projection_digest().sha256 ||
            !same_projection(projection_, projection.receipt()))
        {
            throw std::runtime_error("GLOBHAPS v3 producer receipt mismatch");
        }
        validate_producer_binding(graph_nodes_, record_count_, forward_step_count_,
                                  hapgbwt.counts(), hapgbwt.digests(), hapgbwt.projection_digest(),
                                  projection.receipt(), false);
    }

    void
    write_global_haplotypes_v3(std::ostream &out, std::uint64_t graph_nodes,
                               const std::vector<Record> &records,
                               const embedded_gbwt::Receipt &hapgbwt,
                               const spqr_haplotype_projection::ProjectionCapability &projection)
    {
        const std::uint64_t record_count = as_u64(records.size(), "record count");
        const RecordValidation validation = validate_records(records);
        validate_producer_binding(graph_nodes, record_count, validation.forward_steps,
                                  hapgbwt.counts(), hapgbwt.digests(), hapgbwt.projection_digest(),
                                  projection.receipt(), true);

        Sha256 metadata_hash;
        HashSink hash_sink(metadata_hash);
        for (const Record &record : records)
            emit_record(hash_sink, record);
        const Sha256Digest metadata_digest = metadata_hash.finish();

        const auto header = make_header(graph_nodes, record_count, validation, hapgbwt,
                                        projection.receipt(), metadata_digest);
        write_bytes(out, header.data(), header.size());

        StreamSink stream_sink(out);
        for (const Record &record : records)
            emit_record(stream_sink, record);
        if (!out)
            build_fail("finish output");
    }

    Metadata read_global_haplotypes_v3(std::istream &in)
    {
        return read_global_haplotypes_v3(in, detail::remaining_stream_size(in));
    }

    Metadata read_global_haplotypes_v3(std::istream &in, std::uint64_t size)
    {
        if (size < disk_header_bytes)
            fail("truncated header");
        std::array<std::uint8_t, disk_header_bytes> header{};
        read_bytes(in, header.data(), header.size());

        if (!std::equal(magic.begin(), magic.end(), header.begin()) ||
            read_u32(header, off_version) != format_version ||
            read_u32(header, off_header_bytes) != disk_header_bytes)
        {
            fail("magic or version");
        }
        if (read_u32(header, off_evidence_kind) !=
            static_cast<std::uint32_t>(EvidenceKind::embedded_hapgbwt))
        {
            fail("evidence kind");
        }
        if (read_u32(header, off_flags) != required_flags)
        {
            fail("flags");
        }
        require_zero(header, off_projection_reserved, projection_reserved_bytes,
                     "projection reserved bytes");
        require_zero(header, off_reserved_tail, reserved_tail_bytes, "reserved header bytes");

        const Sha256Digest stored_header_digest = read_digest(header, off_header_sha256);
        std::fill_n(header.begin() + off_header_sha256, stored_header_digest.size(),
                    std::uint8_t{0});
        if (stored_header_digest != sha256(header.data(), header.size()))
        {
            fail("header digest");
        }
        put_digest(header, off_header_sha256, stored_header_digest);

        const std::uint64_t total_bytes = read_u64(header, off_total_bytes);
        const std::uint64_t metadata_offset = read_u64(header, off_metadata_offset);
        const std::uint64_t metadata_bytes = read_u64(header, off_metadata_bytes);
        if (total_bytes != size || metadata_offset != disk_header_bytes ||
            metadata_bytes != size - disk_header_bytes)
        {
            fail("section size");
        }

        Receipt receipt;
        receipt.evidence_kind_ = EvidenceKind::embedded_hapgbwt;
        receipt.graph_nodes_ = read_u64(header, off_graph_nodes);
        receipt.record_count_ = read_u64(header, off_record_count);
        receipt.forward_step_count_ = read_u64(header, off_forward_steps);
        receipt.metadata_bytes_ = metadata_bytes;
        receipt.hapgbwt_counts_ = decode_counts(header);
        receipt.hapgbwt_digests_.header_sha256 = read_digest(header, off_hapgbwt_header_sha256);
        receipt.hapgbwt_digests_.payload_sha256 = read_digest(header, off_hapgbwt_payload_sha256);
        receipt.hapgbwt_projection_.sha256 = read_digest(header, off_hapgbwt_projection_sha256);
        receipt.projection_ = decode_projection(header);
        receipt.metadata_sha256_ = read_digest(header, off_metadata_sha256);
        receipt.header_sha256_ = stored_header_digest;

        if (is_zero_digest(receipt.metadata_sha256_) || is_zero_digest(receipt.header_sha256_))
        {
            fail("missing section digest");
        }
        validate_producer_binding(receipt.graph_nodes_, receipt.record_count_,
                                  receipt.forward_step_count_, receipt.hapgbwt_counts_,
                                  receipt.hapgbwt_digests_, receipt.hapgbwt_projection_,
                                  receipt.projection_, false);

        if (receipt.record_count_ > metadata_bytes / minimum_record_bytes)
        {
            fail("record count");
        }
        std::vector<Record> records;
        records.reserve(as_size(receipt.record_count_, "record count"));
        std::uint64_t remaining = metadata_bytes;
        Sha256 metadata_hash;
        for (std::uint64_t index = 0; index != receipt.record_count_; ++index)
        {
            records.push_back(read_record(in, remaining, metadata_hash));
        }
        if (remaining != 0)
            fail("trailing metadata bytes");
        if (metadata_hash.finish() != receipt.metadata_sha256_)
        {
            fail("metadata digest");
        }
        validate_loaded_records(records, receipt.forward_step_count_);
        return Metadata(std::move(records), std::move(receipt));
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

// Builds the haplotype presence bits for each graph edge, from a GBZ or GFA file.
namespace gbz_presence_profiles
{
    namespace
    {

        [[noreturn]] void fail(const std::string &message)
        {
            throw std::runtime_error("GBZ presence profiles: " + message);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *what)
        {
            if (right > std::numeric_limits<std::uint64_t>::max() - left)
                fail(what);
            return left + right;
        }

        std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char *what)
        {
            if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
            {
                fail(what);
            }
            return left * right;
        }

        std::size_t as_size(std::uint64_t value, const char *what)
        {
            if (value > std::numeric_limits<std::size_t>::max())
                fail(what);
            return static_cast<std::size_t>(value);
        }

        std::uint64_t words_for(std::uint64_t bits)
        {
            return bits / 64u + static_cast<std::uint64_t>((bits & 63u) != 0u);
        }

        std::uint64_t ceil_chunks(std::uint64_t units, std::uint64_t per_chunk)
        {
            return units / per_chunk + static_cast<std::uint64_t>((units % per_chunk) != 0u);
        }

        struct PhysicalEdgeKey
        {
            std::uint64_t first = 0;
            std::uint64_t second = 0;
        };

        bool operator<(const PhysicalEdgeKey &left, const PhysicalEdgeKey &right) noexcept
        {
            return left.first < right.first ||
                   (left.first == right.first && left.second < right.second);
        }

        bool operator==(const PhysicalEdgeKey &left, const PhysicalEdgeKey &right) noexcept
        {
            return left.first == right.first && left.second == right.second;
        }

        std::uint64_t endpoint_key(std::uint64_t node, bool right_side)
        {
            if (node > std::numeric_limits<std::uint64_t>::max() / 2u)
            {
                fail("topology endpoint overflow");
            }
            return node * 2u + static_cast<std::uint64_t>(right_side);
        }

        PhysicalEdgeKey canonical_edge_key(std::uint64_t left, bool left_right_side,
                                           std::uint64_t right, bool right_right_side)
        {
            PhysicalEdgeKey result{endpoint_key(left, left_right_side),
                                   endpoint_key(right, right_right_side)};
            if (result.second < result.first)
                std::swap(result.first, result.second);
            return result;
        }

        std::uint64_t available_bytes(const struct statvfs &info)
        {
            const std::uint64_t blocks = static_cast<std::uint64_t>(info.f_bavail);
            const std::uint64_t unit =
                static_cast<std::uint64_t>(info.f_frsize == 0 ? info.f_bsize : info.f_frsize);
            if (blocks != 0 && unit > std::numeric_limits<std::uint64_t>::max() / blocks)
            {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return blocks * unit;
        }

        class PlaneStorage
        {
          public:
            PlaneStorage() = default;
            PlaneStorage(const PlaneStorage &) = delete;
            PlaneStorage &operator=(const PlaneStorage &) = delete;

            PlaneStorage(PlaneStorage &&other) noexcept { move_from(std::move(other)); }

            PlaneStorage &operator=(PlaneStorage &&other) noexcept
            {
                if (this != &other)
                {
                    reset();
                    move_from(std::move(other));
                }
                return *this;
            }

            ~PlaneStorage() { reset(); }

            static PlaneStorage create(const Options &options, std::uint64_t words,
                                       BuildStatistics &statistics)
            {
                PlaneStorage result;
                const std::uint64_t bytes =
                    checked_mul(words, sizeof(std::uint64_t), "bit-plane byte size overflow");
                statistics.plane_bytes = bytes;

                if (options.scratch_storage == ScratchStorage::Memory)
                {
                    if (bytes > options.memory_limit_bytes)
                    {
                        fail("bit-plane exceeds explicit memory admission");
                    }
                    statistics.admitted_memory_bytes = bytes;
                    result.memory_.assign(
                        as_size(words, "bit-plane word count exceeds address space"), 0u);
                    result.data_ = result.memory_.empty() ? nullptr : result.memory_.data();
                    result.bytes_ = bytes;
                    return result;
                }

                if (options.scratch_storage != ScratchStorage::TemporaryFile)
                {
                    fail("unknown scratch storage");
                }
                if (bytes > options.disk_limit_bytes)
                {
                    fail("bit-plane exceeds explicit disk admission");
                }
                if (bytes == 0)
                {
                    statistics.admitted_disk_bytes = 0;
                    statistics.disk_reserve_bytes = options.disk_reserve_bytes;
                    return result;
                }
                if (options.scratch_directory.empty())
                {
                    fail("temporary-file scratch directory is empty");
                }

                struct statvfs info
                {
                };
                if (::statvfs(options.scratch_directory.c_str(), &info) != 0)
                {
                    fail("cannot inspect scratch capacity: " + std::string(std::strerror(errno)));
                }
                const std::uint64_t available = available_bytes(info);
                statistics.disk_available_bytes = available;
                statistics.disk_reserve_bytes = options.disk_reserve_bytes;
                if (options.disk_reserve_bytes > available ||
                    bytes > available - options.disk_reserve_bytes)
                {
                    fail("temporary bit-plane violates disk reserve");
                }
                if (bytes > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
                {
                    fail("temporary bit-plane exceeds off_t");
                }

                std::filesystem::path pattern =
                    options.scratch_directory / "gbz-presence-plane-XXXXXX";
                std::string mutable_pattern = pattern.string();
                mutable_pattern.push_back('\0');
                const int descriptor = ::mkstemp(mutable_pattern.data());
                if (descriptor < 0)
                {
                    fail("cannot create temporary bit-plane: " + std::string(std::strerror(errno)));
                }
                const std::string created_path(mutable_pattern.data());
                if (::unlink(created_path.c_str()) != 0)
                {
                    const int saved_errno = errno;
                    ::close(descriptor);
                    ::unlink(created_path.c_str());
                    fail("cannot unlink temporary bit-plane: " +
                         std::string(std::strerror(saved_errno)));
                }
                if (::ftruncate(descriptor, static_cast<off_t>(bytes)) != 0)
                {
                    const int saved_errno = errno;
                    ::close(descriptor);
                    fail("cannot size temporary bit-plane: " +
                         std::string(std::strerror(saved_errno)));
                }
                void *mapping =
                    ::mmap(nullptr, as_size(bytes, "mapping size exceeds address space"),
                           PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);
                const int mapping_errno = errno;
                if (::close(descriptor) != 0 && mapping != MAP_FAILED)
                {
                    ::munmap(mapping, as_size(bytes, "mapping size exceeds address space"));
                    fail("cannot close temporary bit-plane");
                }
                if (mapping == MAP_FAILED)
                {
                    fail("cannot map temporary bit-plane: " +
                         std::string(std::strerror(mapping_errno)));
                }
                result.mapping_ = mapping;
                result.data_ = static_cast<std::uint64_t *>(mapping);
                result.bytes_ = bytes;
                statistics.admitted_disk_bytes = bytes;
                result.temporary_owner_ = bfcore::temporary_space::track(bytes);
                return result;
            }

            std::uint64_t *data() noexcept { return data_; }
            const std::uint64_t *data() const noexcept { return data_; }

          private:
            void reset() noexcept
            {
                if (mapping_ != MAP_FAILED)
                {
                    ::munmap(mapping_, static_cast<std::size_t>(bytes_));
                }
                mapping_ = MAP_FAILED;
                temporary_owner_.reset();
                data_ = nullptr;
                bytes_ = 0;
                std::vector<std::uint64_t>().swap(memory_);
            }

            void move_from(PlaneStorage &&other) noexcept
            {
                memory_ = std::move(other.memory_);
                temporary_owner_ = std::move(other.temporary_owner_);
                mapping_ = other.mapping_;
                bytes_ = other.bytes_;
                if (mapping_ != MAP_FAILED)
                {
                    data_ = static_cast<std::uint64_t *>(mapping_);
                }
                else
                {
                    data_ = memory_.empty() ? nullptr : memory_.data();
                }
                other.mapping_ = MAP_FAILED;
                other.data_ = nullptr;
                other.bytes_ = 0;
            }

            std::vector<std::uint64_t> memory_;
            void *mapping_ = MAP_FAILED;
            bfcore::temporary_space::Owner temporary_owner_;
            std::uint64_t *data_ = nullptr;
            std::uint64_t bytes_ = 0;
        };

        class GbwtForwardSource
        {
          public:
            explicit GbwtForwardSource(const gbwt::GBWT &index) : index_(index)
            {
                if (!index_.bidirectional())
                    fail("GBWT is not bidirectional");
            }

            std::uint64_t sequence_domain_size() const
            {
                return static_cast<std::uint64_t>(index_.sequences());
            }

            std::string fingerprint() const
            {
                return "gbwt-lf-forward-v1:" + std::to_string(sequence_domain_size());
            }

            void validate_forward_sequence(std::uint64_t sequence) const
            {
                if (sequence >= sequence_domain_size())
                {
                    fail("forward GBWT sequence id is out of range");
                }
                const auto encoded = static_cast<gbwt::size_type>(sequence);
                if (gbwt::Path::is_reverse(encoded))
                {
                    fail("GBWT sequence id is a reverse mate");
                }
                if (gbwt::Path::reverse(encoded) >= index_.sequences())
                {
                    fail("GBWT sequence is missing its reverse mate");
                }
            }

            template <class Visit> std::uint64_t scan(std::uint64_t sequence, Visit &&visit) const
            {
                const auto encoded = static_cast<gbwt::size_type>(sequence);
                gbwt::edge_type position = index_.start(encoded);
                if (position == gbwt::invalid_edge() || !index_.contains(position))
                {
                    fail("forward GBWT sequence is empty or invalid");
                }
                std::uint64_t steps = 0;
                while (position.first != gbwt::ENDMARKER)
                {
                    visit(static_cast<std::uint64_t>(gbwt::Node::id(position.first)),
                          gbwt::Node::is_reverse(position.first));
                    ++steps;
                    position = index_.LF(position);
                    if (position == gbwt::invalid_edge())
                    {
                        fail("GBWT forward scan encountered an invalid LF edge");
                    }
                }
                if (steps == 0)
                    fail("forward GBWT sequence is empty");
                return steps;
            }

          private:
            const gbwt::GBWT &index_;
        };

        class GfaForwardSource
        {
          public:
            explicit GfaForwardSource(const GfaPathStepsView &paths) : paths_(paths)
            {
                if (paths_.path_offsets == nullptr || paths_.node_ids == nullptr)
                {
                    fail("GFA path-step view is null");
                }
                if (paths_.source_fingerprint.empty())
                {
                    fail("GFA path-step source fingerprint is empty");
                }
                const auto &offsets = *paths_.path_offsets;
                if (offsets.empty() || offsets.front() != 0u ||
                    offsets.back() != paths_.node_ids->size())
                {
                    fail("invalid GFA path-step CSR");
                }
                for (std::size_t path = 0; path + 1u < offsets.size(); ++path)
                {
                    if (offsets[path] >= offsets[path + 1u])
                    {
                        fail("GFA forward path is empty or offsets are not increasing");
                    }
                }
            }

            std::uint64_t sequence_domain_size() const { return paths_.path_offsets->size() - 1u; }

            const std::string &fingerprint() const { return paths_.source_fingerprint; }

            void validate_forward_sequence(std::uint64_t sequence) const
            {
                if (sequence >= sequence_domain_size())
                {
                    fail("forward GFA sequence id is out of range");
                }
            }

            template <class Visit> std::uint64_t scan(std::uint64_t sequence, Visit &&visit) const
            {
                const auto &offsets = *paths_.path_offsets;
                const auto &nodes = *paths_.node_ids;
                const std::size_t path = as_size(sequence, "GFA path id exceeds address space");
                const std::uint64_t begin = offsets[path];
                const std::uint64_t end = offsets[path + 1u];
                for (std::uint64_t step = begin; step != end; ++step)
                {
                    visit(nodes[as_size(step, "GFA step offset exceeds address space")], false);
                }
                return end - begin;
            }

          private:
            GfaPathStepsView paths_;
        };

        template <class Source>
        void validate_grouping(const Source &source, const LogicalGroupingView &grouping)
        {
            if (grouping.group_offsets == nullptr || grouping.forward_sequence_ids == nullptr)
            {
                fail("logical grouping view is null");
            }
            if (grouping.fingerprint.empty())
            {
                fail("logical grouping fingerprint is empty");
            }
            const auto &offsets = *grouping.group_offsets;
            const auto &sequences = *grouping.forward_sequence_ids;
            if (offsets.empty() || offsets.front() != 0u || offsets.back() != sequences.size())
            {
                fail("invalid logical grouping CSR");
            }
            std::vector<std::uint8_t> seen(as_size(source.sequence_domain_size(),
                                                   "source sequence count exceeds address space"),
                                           0u);
            for (std::size_t group = 0; group + 1u < offsets.size(); ++group)
            {
                if (offsets[group] >= offsets[group + 1u])
                {
                    fail("logical group has no physical forward fragment");
                }
                for (std::uint64_t at = offsets[group]; at != offsets[group + 1u]; ++at)
                {
                    const std::uint64_t sequence =
                        sequences[as_size(at, "grouping offset exceeds address space")];
                    source.validate_forward_sequence(sequence);
                    std::uint8_t &was_seen =
                        seen[as_size(sequence, "forward sequence id exceeds address space")];
                    if (was_seen != 0u)
                    {
                        fail("forward sequence occurs in more than one logical group");
                    }
                    was_seen = 1u;
                }
            }
        }

        void validate_complete_gbwt_grouping(const gbwt::GBWT &index,
                                             const LogicalGroupingView &grouping)
        {
            if (!index.bidirectional() || (index.sequences() & 1u) != 0u)
            {
                fail("source GBWT is not a complete bidirectional index");
            }
            const std::uint64_t records = static_cast<std::uint64_t>(index.sequences() / 2u);
            if (grouping.forward_sequence_ids == nullptr ||
                grouping.forward_sequence_ids->size() != records)
            {
                fail("source-bound grouping does not cover every physical record");
            }
            std::vector<std::uint8_t> seen(
                as_size(records, "physical record count exceeds address space"), 0u);
            for (const std::uint64_t sequence : *grouping.forward_sequence_ids)
            {
                const auto encoded = static_cast<gbwt::size_type>(sequence);
                if (gbwt::Path::is_reverse(encoded))
                {
                    fail("source-bound grouping contains a reverse mate");
                }
                const std::uint64_t record = static_cast<std::uint64_t>(gbwt::Path::id(encoded));
                if (record >= records)
                {
                    fail("source-bound grouping record id is out of range");
                }
                std::uint8_t &slot =
                    seen[as_size(record, "physical record id exceeds address space")];
                if (slot != 0u)
                {
                    fail("source-bound grouping repeats a physical record");
                }
                slot = 1u;
            }
            if (std::find(seen.begin(), seen.end(), std::uint8_t{0}) != seen.end())
            {
                fail("source-bound grouping omits a physical record");
            }
        }

        std::vector<PhysicalEdgeKey> build_graph_edge_keys(const gfa_wide::Graph &graph)
        {
            if (graph.edges.source.size() != graph.edges.target.size() ||
                graph.edges.source.size() != graph.edges.orientation.size())
            {
                fail("topology edge columns differ in length");
            }
            std::vector<PhysicalEdgeKey> result;
            result.reserve(
                as_size(graph.edge_count(), "topology edge count exceeds address space"));
            for (std::uint64_t edge = 0; edge != graph.edge_count(); ++edge)
            {
                const std::size_t index =
                    as_size(edge, "topology edge index exceeds address space");
                const std::uint64_t source = graph.edges.source[index];
                const std::uint64_t target = graph.edges.target[index];
                const std::uint8_t orientation = graph.edges.orientation[index];
                if (source >= graph.node_count() || target >= graph.node_count() ||
                    orientation > 3u)
                {
                    fail("invalid topology edge");
                }
                result.push_back(canonical_edge_key(source, (orientation & 1u) == 0u, target,
                                                    (orientation & 2u) != 0u));
            }
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end()), result.end());
            return result;
        }

        std::string hash_forward_path_lengths(const std::vector<std::uint64_t> &lengths,
                                              std::uint64_t forward_steps)
        {
            bfcore::Sha256 digest;
            digest.update_framed("spqr.hapgbwt.forward-path-lengths.v1");
            digest.update_u64_be(lengths.size());
            digest.update_u64_be(forward_steps);
            for (std::uint64_t record = 0; record != lengths.size(); ++record)
            {
                digest.update_u64_be(record);
                digest.update_u64_be(
                    lengths[as_size(record, "forward path-length index exceeds address space")]);
            }
            return digest.finish_hex();
        }

        struct TopologyScanContext
        {
            const std::vector<PhysicalEdgeKey> *graph_edges = nullptr;
            std::vector<std::uint64_t> *forward_path_lengths = nullptr;
            std::uint64_t physical_records = 0;
        };

        struct GroupStatistics
        {
            std::uint64_t scanned_steps = 0;
            std::uint64_t unique_bits = 0;
            std::uint64_t duplicate_visits = 0;
            std::uint64_t checked_transitions = 0;
        };

        struct BuildComponents
        {
            PlaneStorage storage;
            BuildStatistics statistics;
            std::uint64_t checked_transitions = 0;
        };

        template <class Source>
        BuildComponents
        build_for_source(const Source &source,
                         const spqr_haplotype_projection::ProjectionView &projection,
                         const LogicalGroupingView &grouping, const Options &options,
                         TopologyScanContext *topology = nullptr)
        {
            if (options.workers == 0)
                fail("worker count is zero");
            validate_grouping(source, grouping);

            BuildComponents result;
            BuildStatistics &statistics = result.statistics;
            statistics.scratch_storage = options.scratch_storage;
            statistics.workers_requested = options.workers;
            statistics.logical_groups = grouping.group_offsets->size() - 1u;
            statistics.forward_sequences = grouping.forward_sequence_ids->size();
            statistics.raw_nodes = projection.global_ordinal_count();
            statistics.row_words = words_for(statistics.raw_nodes);
            statistics.scan_chunks =
                ceil_chunks(statistics.logical_groups, logical_groups_per_scan_chunk);
            statistics.projection_mode = projection.mode();
            statistics.projection_fingerprint = projection.fingerprint();
            statistics.grouping_fingerprint = grouping.fingerprint;
            statistics.source_fingerprint = source.fingerprint();
            statistics.build_index_seconds = 0.0;

            const std::uint64_t plane_words = checked_mul(
                statistics.logical_groups, statistics.row_words, "bit-plane word count overflow");
            result.storage = PlaneStorage::create(options, plane_words, statistics);

            const std::size_t workers_used =
                statistics.scan_chunks == 0
                    ? 0u
                    : std::min<std::size_t>(options.workers,
                                            as_size(statistics.scan_chunks,
                                                    "scan chunk count exceeds address space"));
            statistics.workers_used = workers_used;
            std::vector<GroupStatistics> group_statistics(
                as_size(statistics.logical_groups, "logical group count exceeds address space"));
            std::vector<std::exception_ptr> chunk_errors(
                as_size(statistics.scan_chunks, "scan chunk count exceeds address space"));
            std::atomic<std::uint64_t> next_chunk{0u};
            std::vector<std::thread> workers;
            workers.reserve(workers_used);

            const auto scan_start = std::chrono::steady_clock::now();
            const auto worker_body = [&]()
            {
                while (true)
                {
                    const std::uint64_t chunk = next_chunk.fetch_add(1u, std::memory_order_relaxed);
                    if (chunk >= statistics.scan_chunks)
                        return;
                    try
                    {
                        const std::uint64_t first_group = checked_mul(
                            chunk, logical_groups_per_scan_chunk, "scan chunk offset overflow");
                        const std::uint64_t end_group =
                            std::min(statistics.logical_groups,
                                     checked_add(first_group, logical_groups_per_scan_chunk,
                                                 "scan chunk end overflow"));
                        for (std::uint64_t group = first_group; group != end_group; ++group)
                        {
                            GroupStatistics local;
                            std::uint64_t *row =
                                statistics.row_words == 0
                                    ? nullptr
                                    : result.storage.data() +
                                          as_size(checked_mul(group, statistics.row_words,
                                                              "bit-plane row offset overflow"),
                                                  "bit-plane row offset exceeds address space");
                            const std::uint64_t fragment_begin = (*grouping.group_offsets)[as_size(
                                group, "group id exceeds address space")];
                            const std::uint64_t fragment_end = (*grouping.group_offsets)[as_size(
                                group + 1u, "group id exceeds address space")];
                            for (std::uint64_t fragment = fragment_begin; fragment != fragment_end;
                                 ++fragment)
                            {
                                const std::uint64_t sequence =
                                    (*grouping.forward_sequence_ids)[as_size(
                                        fragment, "fragment id exceeds address space")];
                                spqr_haplotype_projection::ProjectionHit previous;
                                bool have_previous = false;
                                bool previous_reverse = false;
                                const std::uint64_t steps = source.scan(
                                    sequence,
                                    [&](std::uint64_t raw_node, bool reverse)
                                    {
                                        spqr_haplotype_projection::ProjectionHit hit;
                                        if (!projection.try_project(raw_node, hit))
                                        {
                                            fail("path contains a node unknown to "
                                                 "authoritative projection");
                                        }
                                        const std::uint64_t ordinal = hit.global_ordinal;
                                        if (topology != nullptr && have_previous)
                                        {
                                            const bool continuation =
                                                previous.global_ordinal == ordinal &&
                                                previous_reverse == reverse &&
                                                (reverse ? hit.continues_reverse()
                                                         : hit.continues_forward());
                                            if (!continuation)
                                            {
                                                const PhysicalEdgeKey key = canonical_edge_key(
                                                    previous.global_ordinal, !previous_reverse,
                                                    ordinal, reverse);
                                                if (!std::binary_search(
                                                        topology->graph_edges->begin(),
                                                        topology->graph_edges->end(), key))
                                                {
                                                    fail("projected GBWT transition "
                                                         "is absent from topology");
                                                }
                                                local.checked_transitions =
                                                    checked_add(local.checked_transitions, 1u,
                                                                "topology transition count "
                                                                "overflow");
                                            }
                                        }
                                        previous = hit;
                                        previous_reverse = reverse;
                                        have_previous = true;

                                        const std::size_t word =
                                            as_size(ordinal >> 6u,
                                                    "raw ordinal word exceeds address space");
                                        const std::uint64_t mask =
                                            std::uint64_t{1}
                                            << static_cast<unsigned>(ordinal & 63u);
                                        if ((row[word] & mask) == 0u)
                                        {
                                            row[word] |= mask;
                                            ++local.unique_bits;
                                        }
                                        else
                                        {
                                            ++local.duplicate_visits;
                                        }
                                    });
                                local.scanned_steps = checked_add(local.scanned_steps, steps,
                                                                  "group step count overflow");
                                if (topology != nullptr)
                                {
                                    const std::uint64_t record = static_cast<std::uint64_t>(
                                        gbwt::Path::id(static_cast<gbwt::size_type>(sequence)));
                                    if (record >= topology->physical_records)
                                    {
                                        fail("forward GBWT record id is out of range");
                                    }
                                    std::uint64_t &stored =
                                        (*topology->forward_path_lengths)[as_size(
                                            record, "forward GBWT record exceeds address space")];
                                    if (stored != 0u)
                                    {
                                        fail("forward GBWT record was scanned twice");
                                    }
                                    stored = steps;
                                }
                            }
                            group_statistics[as_size(group, "group id exceeds address space")] =
                                local;
                        }
                    }
                    catch (...)
                    {
                        chunk_errors[as_size(chunk, "scan chunk id exceeds address space")] =
                            std::current_exception();
                    }
                }
            };

            try
            {
                for (std::size_t worker = 0; worker != workers_used; ++worker)
                {
                    workers.emplace_back(worker_body);
                }
            }
            catch (...)
            {
                for (auto &worker : workers)
                {
                    if (worker.joinable())
                        worker.join();
                }
                throw;
            }
            for (auto &worker : workers)
                worker.join();
            statistics.scan_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - scan_start)
                    .count();

            for (const auto &error : chunk_errors)
            {
                if (error)
                    std::rethrow_exception(error);
            }
            for (const auto &group : group_statistics)
            {
                statistics.scanned_steps = checked_add(
                    statistics.scanned_steps, group.scanned_steps, "total step count overflow");
                statistics.unique_group_node_bits =
                    checked_add(statistics.unique_group_node_bits, group.unique_bits,
                                "unique presence bit count overflow");
                statistics.duplicate_group_node_visits =
                    checked_add(statistics.duplicate_group_node_visits, group.duplicate_visits,
                                "duplicate presence visit count overflow");
                result.checked_transitions =
                    checked_add(result.checked_transitions, group.checked_transitions,
                                "total topology transition count overflow");
            }
            return result;
        }

        struct TileResult
        {
            std::uint64_t first = 0;
            std::uint64_t count = 0;
            std::vector<std::uint64_t> profiles;
            std::vector<std::uint64_t> cardinalities;
        };

    }

    ForwardScanTopologyReceipt::ForwardScanTopologyReceipt(
        const gfa_wide::Graph *graph_identity, const gbwt::GBWT *gbwt_identity,
        spqr_haplotype_projection::ProjectionReceipt projection_receipt, std::uint64_t graph_nodes,
        std::uint64_t graph_edges, std::uint64_t physical_records, std::uint64_t forward_steps,
        std::uint64_t checked_transitions, std::vector<std::uint64_t> forward_path_lengths,
        std::string forward_path_lengths_sha256, std::string grouping_fingerprint)
        : graph_identity_(graph_identity), gbwt_identity_(gbwt_identity),
          projection_receipt_(std::move(projection_receipt)), graph_nodes_(graph_nodes),
          graph_edges_(graph_edges), physical_records_(physical_records),
          forward_steps_(forward_steps), checked_transitions_(checked_transitions),
          forward_path_lengths_(std::move(forward_path_lengths)),
          forward_path_lengths_sha256_(std::move(forward_path_lengths_sha256)),
          grouping_fingerprint_(std::move(grouping_fingerprint))
    {
        if (graph_identity_ == nullptr || gbwt_identity_ == nullptr)
        {
            fail("topology receipt has a null source identity");
        }
    }

    void ForwardScanTopologyReceipt::require_sources(
        const gfa_wide::Graph &graph, const gbwt::GBWT &index,
        const spqr_haplotype_projection::ProjectionCapability &projection) const
    {
        if (graph_identity_ != &graph || gbwt_identity_ != &index)
        {
            fail("topology receipt source identity mismatch");
        }
        projection.require_global_source(graph);
        projection.require_gbwt_source(index);
        if (projection.receipt().mapping_sha256 != projection_receipt_.mapping_sha256)
        {
            fail("topology receipt projection mismatch");
        }
    }

    struct PresenceBitPlane::Impl
    {
        Impl(PlaneStorage &&input_storage, BuildStatistics input_statistics,
             std::unique_ptr<ForwardScanTopologyReceipt> input_topology = nullptr)
            : storage(std::move(input_storage)), statistics(std::move(input_statistics)),
              topology(std::move(input_topology))
        {
        }

        PlaneStorage storage;
        BuildStatistics statistics;
        std::unique_ptr<ForwardScanTopologyReceipt> topology;
    };

    PresenceBitPlane::PresenceBitPlane(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

    PresenceBitPlane::PresenceBitPlane(PresenceBitPlane &&) noexcept = default;
    PresenceBitPlane &PresenceBitPlane::operator=(PresenceBitPlane &&) noexcept = default;
    PresenceBitPlane::~PresenceBitPlane() = default;

    const BuildStatistics &PresenceBitPlane::statistics() const noexcept
    {
        return impl_->statistics;
    }

    bool PresenceBitPlane::has_topology_receipt() const noexcept
    {
        return impl_ != nullptr && impl_->topology != nullptr;
    }

    const ForwardScanTopologyReceipt &PresenceBitPlane::topology_receipt() const
    {
        if (!has_topology_receipt())
        {
            fail("presence plane has no topology receipt");
        }
        return *impl_->topology;
    }

    TransposeStatistics PresenceBitPlane::transpose(ProfileSink &sink,
                                                    std::size_t workers_requested) const
    {
        if (workers_requested == 0)
            fail("transpose worker count is zero");
        const BuildStatistics &build = impl_->statistics;
        TransposeStatistics statistics;
        statistics.workers_requested = workers_requested;
        statistics.raw_profiles = build.raw_nodes;
        statistics.tiles = ceil_chunks(build.raw_nodes, raw_nodes_per_transpose_tile);
        statistics.workers_used =
            statistics.tiles == 0
                ? 0u
                : std::min<std::size_t>(
                      workers_requested,
                      as_size(statistics.tiles, "transpose tile count exceeds address space"));

        const std::uint64_t profile_words = words_for(build.logical_groups);
        std::vector<std::unique_ptr<TileResult>> completed(
            as_size(statistics.tiles, "transpose tile count exceeds address space"));
        std::vector<std::exception_ptr> errors(completed.size());
        std::atomic<std::uint64_t> next_tile{0u};
        std::mutex mutex;
        std::condition_variable changed;
        bool stop = false;
        std::vector<std::thread> workers;
        workers.reserve(statistics.workers_used);

        const auto transpose_start = std::chrono::steady_clock::now();
        const auto worker_body = [&]()
        {
            while (true)
            {
                const std::uint64_t tile = next_tile.fetch_add(1u, std::memory_order_relaxed);
                if (tile >= statistics.tiles)
                    return;
                auto result = std::make_unique<TileResult>();
                try
                {
                    result->first = checked_mul(tile, raw_nodes_per_transpose_tile,
                                                "transpose tile offset overflow");
                    result->count =
                        std::min(build.raw_nodes - result->first,
                                 static_cast<std::uint64_t>(raw_nodes_per_transpose_tile));
                    const std::uint64_t tile_words =
                        checked_mul(result->count, profile_words, "transpose tile buffer overflow");
                    result->profiles.assign(
                        as_size(tile_words, "transpose tile buffer exceeds address space"), 0u);
                    result->cardinalities.assign(
                        as_size(result->count, "transpose tile cardinalities exceed address space"),
                        0u);

                    for (std::uint64_t group = 0; group != build.logical_groups; ++group)
                    {
                        const std::uint64_t *row =
                            impl_->storage.data() +
                            as_size(checked_mul(group, build.row_words,
                                                "transpose row offset overflow"),
                                    "transpose row offset exceeds address space");
                        const std::uint64_t destination_word = group >> 6u;
                        const std::uint64_t destination_mask =
                            std::uint64_t{1} << static_cast<unsigned>(group & 63u);
                        for (std::uint64_t local = 0; local != result->count; ++local)
                        {
                            const std::uint64_t raw = result->first + local;
                            if ((row[as_size(raw >> 6u,
                                             "transpose source word exceeds address space")] &
                                 (std::uint64_t{1} << static_cast<unsigned>(raw & 63u))) == 0u)
                            {
                                continue;
                            }
                            result->profiles[as_size(
                                checked_add(checked_mul(local, profile_words,
                                                        "transpose destination overflow"),
                                            destination_word, "transpose destination overflow"),
                                "transpose destination exceeds address space")] |= destination_mask;
                            ++result->cardinalities[as_size(
                                local, "transpose local index exceeds address space")];
                        }
                    }
                }
                catch (...)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    errors[as_size(tile, "transpose tile id exceeds address space")] =
                        std::current_exception();
                    changed.notify_all();
                    return;
                }

                std::unique_lock<std::mutex> lock(mutex);
                if (stop)
                    return;
                completed[as_size(tile, "transpose tile id exceeds address space")] =
                    std::move(result);
                changed.notify_all();
                changed.wait(lock,
                             [&]() {
                                 return stop ||
                                        completed[as_size(
                                            tile, "transpose tile id exceeds address space")] ==
                                            nullptr;
                             });
                if (stop)
                    return;
            }
        };

        try
        {
            for (std::size_t worker = 0; worker != statistics.workers_used; ++worker)
            {
                workers.emplace_back(worker_body);
            }
        }
        catch (...)
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            changed.notify_all();
            for (auto &worker : workers)
            {
                if (worker.joinable())
                    worker.join();
            }
            throw;
        }

        bfcore::Sha256 digest;
        digest.update_framed("gbz-presence-profiles-v1");
        digest.update_framed(build.grouping_fingerprint);
        digest.update_u64_be(build.raw_nodes);
        digest.update_u64_be(build.logical_groups);

        std::exception_ptr commit_error;
        for (std::uint64_t tile = 0; tile != statistics.tiles && !commit_error; ++tile)
        {
            std::unique_ptr<TileResult> result;
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,
                             [&]()
                             {
                                 const std::size_t index =
                                     as_size(tile, "transpose tile id exceeds address space");
                                 return completed[index] != nullptr || errors[index] != nullptr;
                             });
                const std::size_t index = as_size(tile, "transpose tile id exceeds address space");
                if (errors[index])
                {
                    commit_error = errors[index];
                    stop = true;
                }
                else
                {
                    result = std::move(completed[index]);
                }
            }
            changed.notify_all();
            if (commit_error)
                break;

            try
            {
                for (std::uint64_t local = 0; local != result->count; ++local)
                {
                    const std::uint64_t raw_ordinal = result->first + local;
                    const std::uint64_t cardinality = result->cardinalities[as_size(
                        local, "transpose local index exceeds address space")];
                    const std::uint64_t *profile =
                        profile_words == 0
                            ? nullptr
                            : result->profiles.data() +
                                  as_size(checked_mul(local, profile_words,
                                                      "transpose profile offset overflow"),
                                          "transpose profile offset exceeds address space");
                    digest.update_u64_be(raw_ordinal);
                    digest.update_u64_be(profile_words);
                    for (std::uint64_t word = 0; word != profile_words; ++word)
                    {
                        digest.update_u64_be(
                            profile[as_size(word, "profile word exceeds address space")]);
                    }
                    sink.consume(raw_ordinal, profile,
                                 as_size(profile_words, "profile width exceeds address space"),
                                 cardinality);
                    if (cardinality != 0u)
                        ++statistics.nonempty_profiles;
                    statistics.profile_bits = checked_add(statistics.profile_bits, cardinality,
                                                          "transposed profile bit count overflow");
                }
            }
            catch (...)
            {
                commit_error = std::current_exception();
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    stop = true;
                }
                changed.notify_all();
            }
        }

        if (commit_error)
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            changed.notify_all();
        }
        for (auto &worker : workers)
            worker.join();
        if (commit_error)
            std::rethrow_exception(commit_error);
        if (statistics.profile_bits != build.unique_group_node_bits)
        {
            fail("transpose cardinality differs from bit-plane population");
        }
        statistics.profile_content_sha256 = digest.finish_hex();
        statistics.projection_receipt_sha256 = build.projection_fingerprint;
        statistics.transpose_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - transpose_start)
                .count();
        return statistics;
    }

    PresenceBitPlane
    build_forward_presence_bit_plane(const gbwt::GBWT &index,
                                     const spqr_haplotype_projection::ProjectionView &projection,
                                     const LogicalGroupingView &grouping, const Options &options)
    {
        projection.require_source(spqr_haplotype_projection::ProjectionSource::Gbwt);
        const GbwtForwardSource source(index);
        BuildComponents components = build_for_source(source, projection, grouping, options);
        return PresenceBitPlane(std::make_unique<PresenceBitPlane::Impl>(
            std::move(components.storage), std::move(components.statistics)));
    }

    PresenceBitPlane build_forward_presence_bit_plane(
        const gbwt::GBWT &index, const gfa_wide::Graph &graph,
        const spqr_haplotype_projection::ProjectionCapability &projection,
        const LogicalGroupingView &grouping, const Options &options)
    {
        projection.require_global_source(graph);
        projection.require_gbwt_source(index);
        const spqr_haplotype_projection::ProjectionView view = projection.view();
        view.require_source(spqr_haplotype_projection::ProjectionSource::Gbwt);
        if (graph.node_count() != view.global_ordinal_count())
        {
            fail("global graph node count differs from projection domain");
        }
        if (!index.bidirectional() || (index.sequences() & 1u) != 0u)
        {
            fail("source GBWT is not a complete bidirectional index");
        }
        const std::uint64_t records = static_cast<std::uint64_t>(index.sequences() / 2u);
        if (graph.haplotype_paths.size() != records)
        {
            fail("metadata-only graph path count differs from GBWT records");
        }
        if (!graph.haplotype_steps.nodes.empty() || !graph.haplotype_steps.reverse.empty())
        {
            fail("source-bound scan requires a metadata-only global graph");
        }
        for (const auto &path : graph.haplotype_paths)
        {
            if (path.step_begin != 0u || path.step_end != 0u)
            {
                fail("metadata-only graph path contains materialized steps");
            }
        }

        const GbwtForwardSource source(index);
        validate_complete_gbwt_grouping(index, grouping);
        std::vector<PhysicalEdgeKey> graph_edges = build_graph_edge_keys(graph);
        std::vector<std::uint64_t> forward_path_lengths(
            as_size(records, "physical record count exceeds address space"), 0u);
        TopologyScanContext topology{&graph_edges, &forward_path_lengths, records};
        BuildComponents components = build_for_source(source, view, grouping, options, &topology);

        const std::uint64_t expected_index_size =
            checked_mul(checked_add(components.statistics.scanned_steps, records,
                                    "GBWT node-plus-endmarker count overflow"),
                        2u, "bidirectional GBWT size overflow");
        if (expected_index_size != static_cast<std::uint64_t>(index.size()))
        {
            fail("fused forward scan does not cover the complete GBWT: forward=" +
                 std::to_string(components.statistics.scanned_steps) +
                 ", records=" + std::to_string(records) +
                 ", expected_index_size=" + std::to_string(expected_index_size) +
                 ", index_size=" + std::to_string(static_cast<std::uint64_t>(index.size())));
        }
        if (std::find(forward_path_lengths.begin(), forward_path_lengths.end(), std::uint64_t{0}) !=
            forward_path_lengths.end())
        {
            fail("fused forward scan omitted a physical record");
        }

        const std::string lengths_sha256 =
            hash_forward_path_lengths(forward_path_lengths, components.statistics.scanned_steps);
        auto receipt = std::unique_ptr<ForwardScanTopologyReceipt>(new ForwardScanTopologyReceipt(
            &graph, &index, projection.receipt(), graph.node_count(), graph.edge_count(), records,
            components.statistics.scanned_steps, components.checked_transitions,
            std::move(forward_path_lengths), lengths_sha256, grouping.fingerprint));
        return PresenceBitPlane(std::make_unique<PresenceBitPlane::Impl>(
            std::move(components.storage), std::move(components.statistics), std::move(receipt)));
    }

    PresenceBitPlane
    build_forward_presence_bit_plane(const GfaPathStepsView &paths,
                                     const spqr_haplotype_projection::ProjectionView &projection,
                                     const LogicalGroupingView &grouping, const Options &options)
    {
        projection.require_source(spqr_haplotype_projection::ProjectionSource::Gfa);
        const GfaForwardSource source(paths);
        BuildComponents components = build_for_source(source, projection, grouping, options);
        return PresenceBitPlane(std::make_unique<PresenceBitPlane::Impl>(
            std::move(components.storage), std::move(components.statistics)));
    }

}
