// Small streaming format shared by the optional SPQR stats backends
#pragma once

#include "util/certificates.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/resource.h>
#include <unistd.h>
#include <fcntl.h>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace spqr_stats_io
{

    inline constexpr std::array<char, 8> block_magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'B', '\0'};
    inline constexpr std::array<char, 8> result_magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'S', '\0'};
    inline constexpr std::uint32_t block_version = 1;
    inline constexpr std::uint32_t result_version = 3;
    inline constexpr std::uint64_t rss_sample_interval_ms = 2;

    // Opt in per stream. The bytes are the same, only the transfer size changes
    // Never keep a reference to iword across another stream call
    inline int bulk_io_slot()
    {
        static const int slot = std::ios_base::xalloc();
        return slot;
    }
    inline void enable_bulk_io(std::ios_base &stream)
    {
        stream.iword(bulk_io_slot()) = 1;
    }
    template <class T> inline void write_bulk_integer(std::ostream &out, T value)
    {
        std::array<char, sizeof(T)> bytes;
        for (unsigned i = 0; i < sizeof(T); ++i)
            bytes[i] = static_cast<char>(value >> (8 * i));
        out.write(bytes.data(), bytes.size());
        if (!out)
            throw std::runtime_error("cannot write SPQR stats stream");
    }
    template <class T> inline T read_bulk_integer(std::istream &in)
    {
        std::array<unsigned char, sizeof(T)> bytes;
        in.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
        if (!in)
            throw std::runtime_error("truncated SPQR stats stream");
        T value = 0;
        for (unsigned i = 0; i < sizeof(T); ++i)
            value |= static_cast<T>(bytes[i]) << (8 * i);
        return value;
    }

    inline void write_u32(std::ostream &out, std::uint32_t value)
    {
        if (out.iword(bulk_io_slot()))
        {
            write_bulk_integer(out, value);
            return;
        }
        for (unsigned shift = 0; shift != 32; shift += 8)
            out.put(static_cast<char>(value >> shift));
        if (!out)
            throw std::runtime_error("cannot write SPQR stats stream");
    }

    inline void write_u64(std::ostream &out, std::uint64_t value)
    {
        if (out.iword(bulk_io_slot()))
        {
            write_bulk_integer(out, value);
            return;
        }
        for (unsigned shift = 0; shift != 64; shift += 8)
            out.put(static_cast<char>(value >> shift));
        if (!out)
            throw std::runtime_error("cannot write SPQR stats stream");
    }

    inline std::uint32_t read_u32(std::istream &in)
    {
        if (in.iword(bulk_io_slot()))
            return read_bulk_integer<std::uint32_t>(in);
        std::uint32_t value = 0;
        for (unsigned shift = 0; shift != 32; shift += 8)
        {
            const int byte = in.get();
            if (byte == std::char_traits<char>::eof())
                throw std::runtime_error("truncated SPQR stats stream");
            value |= static_cast<std::uint32_t>(static_cast<unsigned char>(byte)) << shift;
        }
        return value;
    }

    inline std::uint64_t read_u64(std::istream &in)
    {
        if (in.iword(bulk_io_slot()))
            return read_bulk_integer<std::uint64_t>(in);
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift != 64; shift += 8)
        {
            const int byte = in.get();
            if (byte == std::char_traits<char>::eof())
                throw std::runtime_error("truncated SPQR stats stream");
            value |= static_cast<std::uint64_t>(static_cast<unsigned char>(byte)) << shift;
        }
        return value;
    }

    inline void write_header(std::ostream &out, std::uint64_t blocks)
    {
        out.write(block_magic.data(), static_cast<std::streamsize>(block_magic.size()));
        write_u32(out, block_version);
        write_u64(out, blocks);
    }

    inline std::uint64_t read_header(std::istream &in)
    {
        std::array<char, block_magic.size()> magic{};
        in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
        if (!in || magic != block_magic || read_u32(in) != block_version)
            throw std::runtime_error("unsupported SPQR stats block stream");
        return read_u64(in);
    }

    inline void write_block_header(std::ostream &out, std::uint64_t nodes, std::uint64_t edges)
    {
        write_u64(out, nodes);
        write_u64(out, edges);
    }

    inline std::pair<std::uint64_t, std::uint64_t> read_block_header(std::istream &in)
    {
        return {read_u64(in), read_u64(in)};
    }

    inline bool eligible(std::uint64_t nodes, std::uint64_t edges) noexcept
    {
        return nodes >= 3 || (nodes == 2 && edges >= 3);
    }

    inline void skip_edges(std::istream &in, std::uint64_t edges)
    {
        if (edges > std::numeric_limits<std::uint64_t>::max() / 16u)
            throw std::overflow_error("SPQR stats block is too large");
        std::uint64_t bytes = edges * 16u;
        std::array<char, 1u << 15> buffer{};
        while (bytes != 0)
        {
            const auto chunk =
                static_cast<std::streamsize>(std::min<std::uint64_t>(bytes, buffer.size()));
            in.read(buffer.data(), chunk);
            if (in.gcount() != chunk)
                throw std::runtime_error("truncated SPQR stats block stream");
            bytes -= static_cast<std::uint64_t>(chunk);
        }
    }

    inline std::uint64_t process_peak_rss_bytes()
    {
        struct rusage usage
        {
        };
        if (::getrusage(RUSAGE_SELF, &usage) != 0)
            return 0;
#ifdef __APPLE__
        return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
        return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024u;
#endif
    }

    inline std::uint64_t current_rss_bytes()
    {
#ifdef __linux__
        std::ifstream in("/proc/self/statm");
        std::uint64_t ignored = 0, resident = 0;
        if (!(in >> ignored >> resident))
            return 0;
        const long page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0 ||
            resident > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(page))
            return 0;
        return resident * static_cast<std::uint64_t>(page);
#elif defined(__APPLE__)
        mach_task_basic_info info{};
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info),
                      &count) != KERN_SUCCESS)
            return 0;
        return static_cast<std::uint64_t>(info.resident_size);
#else
        return process_peak_rss_bytes();
#endif
    }

    inline void update_max(std::atomic<std::uint64_t> &target, std::uint64_t value)
    {
        auto old = target.load(std::memory_order_relaxed);
        while (old < value && !target.compare_exchange_weak(old, value, std::memory_order_relaxed))
        {
        }
    }

    // Call begin() after building the graph, end() right after the SPQR tree is made
    // Reads /proc by position, so the sampler and begin/end don't share a file cursor
    class RssReader
    {
        int fd_ = -1;
        long page_ = 0;

      public:
        explicit RssReader(bool enabled)
        {
#ifdef __linux__
            if (enabled)
            {
                page_ = ::sysconf(_SC_PAGESIZE);
                if (page_ > 0)
                    fd_ = ::open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
            }
#else
            (void)enabled;
#endif
        }
        RssReader(const RssReader &) = delete;
        RssReader &operator=(const RssReader &) = delete;
        ~RssReader()
        {
            if (fd_ >= 0)
                ::close(fd_);
        }
        std::uint64_t read() const
        {
            if (fd_ < 0)
                return current_rss_bytes();
            char buffer[96];
            ssize_t size;
            do
            {
                size = ::pread(fd_, buffer, sizeof(buffer), 0);
            } while (size < 0 && errno == EINTR);
            if (size <= 0)
                return current_rss_bytes();
            const char *end = buffer + size;
            std::uint64_t ignored = 0, resident = 0;
            const auto first = std::from_chars(buffer, end, ignored);
            if (first.ec != std::errc{})
                return current_rss_bytes();
            auto pos = first.ptr;
            while (pos != end && (*pos == ' ' || *pos == '\t'))
                ++pos;
            const auto second = std::from_chars(pos, end, resident);
            if (second.ec != std::errc{} || resident > std::numeric_limits<std::uint64_t>::max() /
                                                           static_cast<std::uint64_t>(page_))
                return current_rss_bytes();
            return resident * static_cast<std::uint64_t>(page_);
        }
    };

    class DecompositionMeter
    {
      public:
        explicit DecompositionMeter(bool reuseProcFd = false)
            : rss_(reuseProcFd), sampler_(
                                     [this]
                                     {
                                         while (!stop_.load(std::memory_order_relaxed))
                                         {
                                             if (active_.load(std::memory_order_acquire))
                                             {
                                                 sampling_.fetch_add(1, std::memory_order_acq_rel);
                                                 if (active_.load(std::memory_order_acquire))
                                                     sample();
                                                 sampling_.fetch_sub(1, std::memory_order_release);
                                             }
                                             std::this_thread::sleep_for(
                                                 std::chrono::milliseconds(rss_sample_interval_ms));
                                         }
                                     })
        {
        }

        DecompositionMeter(const DecompositionMeter &) = delete;
        DecompositionMeter &operator=(const DecompositionMeter &) = delete;

        ~DecompositionMeter()
        {
            active_.store(false, std::memory_order_release);
            stop_.store(true, std::memory_order_relaxed);
            if (sampler_.joinable())
                sampler_.join();
        }

        void begin()
        {
            baseline_ = rss_.read();
            process_peak_before_ = process_peak_rss_bytes();
            active_peak_.store(baseline_, std::memory_order_relaxed);
            active_.store(true, std::memory_order_release);
        }

        void end(std::chrono::steady_clock::duration elapsed)
        {
            active_.store(false, std::memory_order_release);
            while (sampling_.load(std::memory_order_acquire) != 0)
                std::this_thread::yield();
            sample();
            const std::uint64_t phase_peak = active_peak_.load(std::memory_order_relaxed);
            peak_rss_bytes_ = std::max(peak_rss_bytes_, phase_peak);
            const std::uint64_t sampled_delta = phase_peak > baseline_ ? phase_peak - baseline_ : 0;
            const std::uint64_t process_peak_after = process_peak_rss_bytes();
            const std::uint64_t process_delta = process_peak_after > process_peak_before_
                                                    ? process_peak_after - process_peak_before_
                                                    : 0;
            peak_rss_delta_bytes_ =
                std::max(peak_rss_delta_bytes_, std::max(sampled_delta, process_delta));

            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
            if (ns < 0 || static_cast<std::uint64_t>(ns) >
                              std::numeric_limits<std::uint64_t>::max() - elapsed_ns_)
                throw std::overflow_error("SPQR decomposition time overflow");
            elapsed_ns_ += static_cast<std::uint64_t>(ns);
        }

        std::uint64_t elapsed_ns() const noexcept { return elapsed_ns_; }
        std::uint64_t peak_rss_bytes() const noexcept { return peak_rss_bytes_; }
        std::uint64_t peak_rss_delta_bytes() const noexcept { return peak_rss_delta_bytes_; }

      private:
        void sample() { update_max(active_peak_, rss_.read()); }

        RssReader rss_; // Built before the sampler, and destroyed after its thread joins
        std::atomic<bool> stop_{false};
        std::atomic<bool> active_{false};
        std::atomic<unsigned> sampling_{0};
        std::atomic<std::uint64_t> active_peak_{0};
        std::thread sampler_;
        std::uint64_t baseline_ = 0;
        std::uint64_t process_peak_before_ = 0;
        std::uint64_t elapsed_ns_ = 0;
        std::uint64_t peak_rss_bytes_ = 0;
        std::uint64_t peak_rss_delta_bytes_ = 0;
    };

    struct BlockResult
    {
        std::uint64_t id = 0;
        std::uint64_t nodes = 0;
        std::uint64_t edges = 0;
        std::uint64_t s = 0;
        std::uint64_t p = 0;
        std::uint64_t r = 0;
        std::uint64_t tree_edges = 0;
    };

    struct ResultHeader
    {
        std::uint64_t decomposition_ns = 0;
        std::uint64_t peak_rss_bytes = 0;
        std::uint64_t peak_rss_delta_bytes = 0;
        std::uint64_t blocks = 0;
        std::uint64_t backend_conversion_ns = 0;
        bool conversion_measured = false;
    };

    inline void write_result_header(std::ostream &out, const ResultHeader &result)
    {
        out.write(result_magic.data(), static_cast<std::streamsize>(result_magic.size()));
        // Optional extension. The default solve only output stays version 3
        write_u32(out, result.conversion_measured ? 4u : result_version);
        write_u64(out, result.decomposition_ns);
        write_u64(out, result.peak_rss_bytes);
        write_u64(out, result.peak_rss_delta_bytes);
        write_u64(out, result.blocks);
        if (result.conversion_measured)
            write_u64(out, result.backend_conversion_ns);
    }

    inline ResultHeader read_result_header(std::istream &in)
    {
        std::array<char, result_magic.size()> magic{};
        in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
        if (!in || magic != result_magic)
            throw std::runtime_error("invalid SPQR stats backend result");
        const auto version = read_u32(in);
        if (version != result_version && version != 4u)
            throw std::runtime_error("invalid SPQR stats backend result version");
        ResultHeader result{read_u64(in), read_u64(in), read_u64(in), read_u64(in)};
        result.conversion_measured = version == 4u;
        if (result.conversion_measured)
            result.backend_conversion_ns = read_u64(in);
        return result;
    }

    inline void write_block_result(std::ostream &out, const BlockResult &block)
    {
        write_u64(out, block.id);
        write_u64(out, block.nodes);
        write_u64(out, block.edges);
        write_u64(out, block.s);
        write_u64(out, block.p);
        write_u64(out, block.r);
        write_u64(out, block.tree_edges);
    }

    inline BlockResult read_block_result(std::istream &in)
    {
        return {read_u64(in), read_u64(in), read_u64(in), read_u64(in),
                read_u64(in), read_u64(in), read_u64(in)};
    }

    inline void write_string(std::ostream &out, const std::string &value)
    {
        write_u64(out, value.size());
        out.write(value.data(), static_cast<std::streamsize>(value.size()));
        if (!out)
            throw std::runtime_error("cannot write SPQR stats string");
    }

    inline std::streamsize read_string_size(std::istream &in)
    {
        const std::uint64_t size = read_u64(in);
        if (size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
            size > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
            throw std::overflow_error("SPQR stats string is too large");
        return static_cast<std::streamsize>(size);
    }

    inline std::string read_string(std::istream &in)
    {
        const auto size = read_string_size(in);
        std::string value(static_cast<std::size_t>(size), '\0');
        in.read(value.data(), size);
        if (!in)
            throw std::runtime_error("truncated SPQR stats string");
        return value;
    }

    inline void write_semantic_divergence(std::ostream &out, const std::string &reason)
    {
        write_u32(out, 2);
        write_string(out, reason);
    }

    inline void validate_structural_block_for_write(const bfcore::spqr::Block &block)
    {
        for (const auto &node : block.tree_nodes)
        {
            for (const auto &edge : node.skeleton_edges)
            {
                const bool original = edge.original_edge_id.has_value() &&
                                      !edge.twin_node_id.has_value() &&
                                      !edge.twin_edge_index.has_value();
                const bool virtual_edge = !edge.original_edge_id.has_value() &&
                                          edge.twin_node_id.has_value() &&
                                          edge.twin_edge_index.has_value();
                if (!original && !virtual_edge)
                {
                    throw std::runtime_error("semantic_divergence: incomplete SPQR skeleton edge");
                }
            }
        }
    }

    template <class Materializer>
    inline bool try_materialize_structural_block(Materializer &materializer,
                                                 bfcore::spqr::Block &block,
                                                 std::string &semantic_divergence)
    {
        try
        {
            bfcore::spqr::Block materialized = materializer();
            validate_structural_block_for_write(materialized);
            block = std::move(materialized);
        }
        catch (const std::exception &error)
        {
            semantic_divergence = error.what();
            return false;
        }
        semantic_divergence.clear();
        return true;
    }

    inline void write_structural_block(std::ostream &out, const bfcore::spqr::Block &block)
    {
        validate_structural_block_for_write(block);
        write_u32(out, 1);
        write_string(out, block.block_id);
        write_u64(out, block.original_edges.size());
        for (const auto &edge : block.original_edges)
        {
            write_u64(out, edge.id);
            write_string(out, edge.first);
            write_string(out, edge.second);
        }
        write_u64(out, block.tree_nodes.size());
        for (const auto &node : block.tree_nodes)
        {
            write_u64(out, node.backend_id);
            write_u32(out, static_cast<std::uint32_t>(node.kind));
            write_u64(out, node.original_vertices.size());
            for (const auto &vertex : node.original_vertices)
                write_string(out, vertex);
            write_u64(out, node.skeleton_edges.size());
            for (const auto &edge : node.skeleton_edges)
            {
                write_string(out, edge.first);
                write_string(out, edge.second);
                if (edge.original_edge_id.has_value() && !edge.twin_node_id.has_value() &&
                    !edge.twin_edge_index.has_value())
                {
                    write_u32(out, 0);
                    write_u64(out, *edge.original_edge_id);
                }
                else if (!edge.original_edge_id.has_value() && edge.twin_node_id.has_value() &&
                         edge.twin_edge_index.has_value())
                {
                    write_u32(out, 1);
                    write_u64(out, *edge.twin_node_id);
                    write_u64(out, *edge.twin_edge_index);
                }
                else
                {
                    throw std::runtime_error("semantic_divergence: incomplete SPQR skeleton edge");
                }
            }
        }
    }

    inline std::uint64_t read_count(std::istream &in, const char *what)
    {
        const std::uint64_t value = read_u64(in);
        if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            throw std::overflow_error(std::string("too many ") + what);
        return value;
    }

    inline void read_structural_status(std::istream &in)
    {
        const std::uint32_t status = read_u32(in);
        if (status == 2)
            throw std::runtime_error("semantic_divergence: " + read_string(in));
        if (status != 1)
            throw std::runtime_error("semantic_divergence: invalid structural status");
    }

    inline bfcore::spqr::NodeKind read_node_kind(std::istream &in)
    {
        const auto kind = read_u32(in);
        if (kind > static_cast<std::uint32_t>(bfcore::spqr::NodeKind::R))
            throw std::runtime_error("semantic_divergence: invalid SPQR node kind");
        return static_cast<bfcore::spqr::NodeKind>(kind);
    }

    inline bool read_virtual_edge_flag(std::istream &in)
    {
        const auto kind = read_u32(in);
        if (kind > 1)
            throw std::runtime_error("semantic_divergence: invalid skeleton edge kind");
        return kind == 1;
    }

    inline bfcore::spqr::Block read_structural_block(std::istream &in)
    {
        read_structural_status(in);
        bfcore::spqr::Block block;
        block.block_id = read_string(in);
        const auto original_edges = read_count(in, "SPQR original edges");
        block.original_edges.reserve(static_cast<std::size_t>(original_edges));
        for (std::uint64_t index = 0; index < original_edges; ++index)
        {
            block.original_edges.push_back({read_u64(in), read_string(in), read_string(in)});
        }
        const auto tree_nodes = read_count(in, "SPQR tree nodes");
        block.tree_nodes.reserve(static_cast<std::size_t>(tree_nodes));
        for (std::uint64_t index = 0; index < tree_nodes; ++index)
        {
            bfcore::spqr::TreeNode node;
            node.backend_id = read_u64(in);
            node.kind = read_node_kind(in);
            const auto vertices = read_count(in, "SPQR skeleton vertices");
            node.original_vertices.reserve(static_cast<std::size_t>(vertices));
            for (std::uint64_t vertex = 0; vertex < vertices; ++vertex)
                node.original_vertices.push_back(read_string(in));
            const auto skeleton_edges = read_count(in, "SPQR skeleton edges");
            node.skeleton_edges.reserve(static_cast<std::size_t>(skeleton_edges));
            for (std::uint64_t edge = 0; edge < skeleton_edges; ++edge)
            {
                bfcore::spqr::SkeletonEdge item;
                item.first = read_string(in);
                item.second = read_string(in);
                if (read_virtual_edge_flag(in))
                {
                    item.twin_node_id = read_u64(in);
                    item.twin_edge_index = read_u64(in);
                }
                else
                {
                    item.original_edge_id = read_u64(in);
                }
                node.skeleton_edges.push_back(std::move(item));
            }
            block.tree_nodes.push_back(std::move(node));
        }
        return block;
    }

    inline void skip_structural_block(std::istream &in)
    {
        // Already checked, so just skip to the next record, but still catch truncated data
        char buffer[4096];
        const auto skip_string = [&]
        {
            auto remaining = read_string_size(in);
            while (remaining > 0)
            {
                const auto count =
                    std::min(remaining, static_cast<std::streamsize>(sizeof(buffer)));
                in.read(buffer, count);
                if (!in)
                    throw std::runtime_error("truncated SPQR stats string");
                remaining -= count;
            }
        };
        read_structural_status(in);
        skip_string();
        const auto original_edges = read_count(in, "SPQR original edges");
        for (std::uint64_t edge = 0; edge < original_edges; ++edge)
        {
            (void)read_u64(in);
            skip_string();
            skip_string();
        }
        const auto tree_nodes = read_count(in, "SPQR tree nodes");
        for (std::uint64_t node = 0; node < tree_nodes; ++node)
        {
            (void)read_u64(in);
            (void)read_node_kind(in);
            const auto vertices = read_count(in, "SPQR skeleton vertices");
            for (std::uint64_t vertex = 0; vertex < vertices; ++vertex)
                skip_string();
            const auto edges = read_count(in, "SPQR skeleton edges");
            for (std::uint64_t edge = 0; edge < edges; ++edge)
            {
                skip_string();
                skip_string();
                const bool virtual_edge = read_virtual_edge_flag(in);
                (void)read_u64(in);
                if (virtual_edge)
                    (void)read_u64(in);
            }
        }
    }

    inline void add(std::uint64_t &target, std::uint64_t value, const char *what)
    {
        if (value > std::numeric_limits<std::uint64_t>::max() - target)
            throw std::overflow_error(std::string("too many ") + what);
        target += value;
    }

}
