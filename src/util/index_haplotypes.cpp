// Builds and reads the haplotype tables of a .spqri index and which haplotypes visit each node.

#include <algorithm>
#include <array>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>

#include "util/index_haplotypes.hpp"

// Writes the global haplotype list of a partitioned index and reads it back.
namespace spqr_partition_index
{
    namespace
    {

        constexpr std::array<char, 8> magic = {'B', 'F', 'H', 'A', 'P', 'S', '\0', '\0'};
        constexpr std::uint32_t version = 1;
        constexpr std::uint64_t u40_max = (std::uint64_t(1) << 40) - 1;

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

        void write_string(std::ostream &out, const std::string &value)
        {
            write_number<std::uint64_t>(out, value.size());
            write_bytes(out, value.data(), value.size());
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
        if (!in || file_magic != magic || read_number<std::uint32_t>(in) != version)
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
            for (unsigned i = 0; i != 7; ++i)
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

    void write_global_haplotypes(std::ostream &out, const gfa_wide::Graph &graph)
    {
        validate_haplotype_data(graph.nodes, graph.haplotype_paths, graph.haplotype_steps);

        out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
        write_number<std::uint32_t>(out, version);
        out.put(graph.haplotype_steps.nodes.uses_u64() ? 8 : 5);
        for (unsigned i = 0; i != 3; ++i)
            out.put(0);
        write_number<std::uint64_t>(out, graph.nodes);
        write_number<std::uint64_t>(out, graph.haplotype_paths.size());
        write_number<std::uint64_t>(out, graph.haplotype_steps.size());
        for (const auto &path : graph.haplotype_paths)
        {
            write_string(out, path.name);
            write_string(out, path.sample);
            write_string(out, path.locus);
            write_number<std::uint64_t>(out, path.haplotype);
            write_number<std::uint64_t>(out, path.phase_block);
            out.put(static_cast<char>(path.sense));
            for (unsigned i = 0; i != 7; ++i)
                out.put(0);
            write_number<std::uint64_t>(out, path.step_begin);
            write_number<std::uint64_t>(out, path.step_end);
        }
        write_steps(out, graph.haplotype_steps);
        if (!out)
            throw std::runtime_error("cannot write global haplotypes");
    }

}
