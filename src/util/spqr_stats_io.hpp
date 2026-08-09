// Small streaming format shared by the optional SPQR stats backends
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include <sys/resource.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace spqr_stats_io
{

    inline constexpr std::array<char, 8> block_magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'B', '\0'};
    inline constexpr std::array<char, 8> result_magic = {'B', 'F', 'S', 'P', 'Q', 'R', 'S', '\0'};
    inline constexpr std::uint32_t block_version = 1;
    inline constexpr std::uint32_t result_version = 2;
    inline constexpr std::uint64_t rss_sample_interval_ms = 2;

    inline void write_u32(std::ostream &out, std::uint32_t value)
    {
        for (unsigned shift = 0; shift != 32; shift += 8)
            out.put(static_cast<char>(value >> shift));
        if (!out)
            throw std::runtime_error("cannot write SPQR stats stream");
    }

    inline void write_u64(std::ostream &out, std::uint64_t value)
    {
        for (unsigned shift = 0; shift != 64; shift += 8)
            out.put(static_cast<char>(value >> shift));
        if (!out)
            throw std::runtime_error("cannot write SPQR stats stream");
    }

    inline std::uint32_t read_u32(std::istream &in)
    {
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

    // start it after the graph is built, stop it right after the SPQR tree is done
    class DecompositionMeter
    {
      public:
        DecompositionMeter()
            : sampler_(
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
            baseline_ = current_rss_bytes();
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
        void sample() { update_max(active_peak_, current_rss_bytes()); }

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
    };

    inline void write_result_header(std::ostream &out, const ResultHeader &result)
    {
        out.write(result_magic.data(), static_cast<std::streamsize>(result_magic.size()));
        write_u32(out, result_version);
        write_u64(out, result.decomposition_ns);
        write_u64(out, result.peak_rss_bytes);
        write_u64(out, result.peak_rss_delta_bytes);
        write_u64(out, result.blocks);
    }

    inline ResultHeader read_result_header(std::istream &in)
    {
        std::array<char, result_magic.size()> magic{};
        in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
        if (!in || magic != result_magic || read_u32(in) != result_version)
            throw std::runtime_error("invalid SPQR stats backend result");
        return {read_u64(in), read_u64(in), read_u64(in), read_u64(in)};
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

    inline void add(std::uint64_t &target, std::uint64_t value, const char *what)
    {
        if (value > std::numeric_limits<std::uint64_t>::max() - target)
            throw std::overflow_error(std::string("too many ") + what);
        target += value;
    }

}
