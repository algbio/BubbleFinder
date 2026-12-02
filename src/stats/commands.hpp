// Entry points of the stats commands, which read a .spqri index and report on it.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iosfwd>
#include <limits>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

// Prepares the backend for a stats run and writes a short JSON report.
namespace bubblefinder::stats
{

    // Only prepares the SPQR backend input and never solves.
    // Its report is JSON, not the solver result format
    struct BackendPreparationRequest
    {
        std::string backend = "rust";
        std::string blocks_path;
        std::uint32_t threads = 1;
        std::string program_path;
    };

    struct BackendPreparationResult
    {
        std::uint64_t input_blocks = 0;
        std::uint64_t prepared_blocks = 0;
        std::uint64_t skipped_blocks = 0;
        std::uint64_t native_u32_blocks = 0;
        std::uint64_t wide_u64_blocks = 0;
        std::uint64_t backend_conversion_ns = 0;
        bool completed = false;
        std::string backend = "rust";
    };

    // Reads a file of blocks and builds each block's graph, then frees it without solving
    // The timer counts only the graph build and the change from 64 bit to 32 bit ids
    BackendPreparationResult
    prepare_backend(const BackendPreparationRequest &request,
                    const std::function<void(const BackendPreparationResult &)> &progress = {});

    // Writes the report as JSON. Nothing was solved, so solve_calls is 0
    void write_backend_preparation_json(std::ostream &output,
                                        const BackendPreparationResult &result);

    // Command line entry for the stats commands.
    using SpqrRunner = std::function<void(const std::string &, const std::string &, std::uint32_t,
                                          const std::string &, bool)>;
    int maybe_run(int argc, char **argv, const SpqrRunner &spqr);

    // Command line entry for the stats index and export commands.
    // Returns -1 for commands other than stats index/export. Never runs the solver
    int maybe_run_index_cli(int argc, char **argv);

    // Command line entry to run several analyses on one mapped file.
    // Runs several analyses on one mapped file. Returns -1 if argv is for another command
    int maybe_run_retained_cli(int argc, char **argv);
}

// Waits for a worker process to exit, and wakes up every second to let the watchdog run.
#ifdef __linux__
#include <sys/syscall.h>
#endif

namespace bubblefinder::stats
{
    // wake when the worker exits, but still tick each second for the watchdog
    class ChildWait
    {
        int fd_ = -1;

      public:
        explicit ChildWait(pid_t pid)
        {
#if defined(__linux__) && defined(SYS_pidfd_open)
            fd_ = static_cast<int>(::syscall(SYS_pidfd_open, pid, 0));
#else
            (void)pid;
#endif
        }
        ChildWait(const ChildWait &) = delete;
        ChildWait &operator=(const ChildWait &) = delete;
        ~ChildWait()
        {
            if (fd_ >= 0)
                ::close(fd_);
        }
        void wait() const
        {
            if (fd_ >= 0)
            {
                pollfd event{fd_, POLLIN, 0};
                (void)::poll(&event, 1, 1000);
            }
            else
            {
                // No pidfd (old kernel, not Linux, or out of file descriptors), so check once a second
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }
    };

    // Reads the blocks file one block at a time.
    // Reads blocks in order (little endian), checking file size before any big allocation
    class BlockReader
    {
        std::ifstream in_;
        std::array<unsigned char, 65536> buffer_;
        std::size_t pos_ = 0, end_ = 0;
        std::uint64_t remaining_;
        const std::uint64_t file_bytes_;
        static std::uint64_t decode(const unsigned char *p)
        {
            std::uint64_t value;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            std::memcpy(&value, p, 8);
#else
            value = 0;
            for (unsigned i = 0; i < 8; ++i)
                value |= std::uint64_t(p[i]) << (8 * i);
#endif
            return value;
        }
        void ensure(std::size_t n)
        {
            if (n > remaining_)
                throw std::runtime_error("truncated SPQR stats block stream");
            if (end_ - pos_ >= n)
                return;
            const auto retained = end_ - pos_;
            std::memmove(buffer_.data(), buffer_.data() + pos_, retained);
            const auto wanted = static_cast<std::streamsize>(
                std::min<std::uint64_t>(buffer_.size() - retained, remaining_ - retained));
            in_.read(reinterpret_cast<char *>(buffer_.data() + retained), wanted);
            const auto got = in_.gcount();
            if (got != wanted)
                throw std::runtime_error("truncated SPQR stats block stream");
            pos_ = 0;
            end_ = retained + static_cast<std::size_t>(got);
        }

      public:
        explicit BlockReader(const std::string &path)
            : remaining_(std::filesystem::file_size(path)), file_bytes_(remaining_)
        {
            in_.rdbuf()->pubsetbuf(nullptr, 0);
            in_.open(path, std::ios::binary);
            if (!in_)
                throw std::runtime_error("cannot open stats block stream");
        }
        std::uint64_t position() const noexcept { return file_bytes_ - remaining_; }
        void seek_block(std::uint64_t offset)
        {
            if (offset > file_bytes_ ||
                offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
                throw std::runtime_error("stats block offset out of range");
            in_.clear();
            in_.seekg(static_cast<std::streamoff>(offset));
            if (!in_)
                throw std::runtime_error("cannot seek selected stats block");
            pos_ = end_ = 0;
            remaining_ = file_bytes_ - offset;
        }
        std::uint64_t u64()
        {
            ensure(8);
            std::uint64_t value;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
            std::memcpy(&value, buffer_.data() + pos_, 8);
#else
            value = 0;
            for (unsigned i = 0; i < 8; ++i)
                value |= std::uint64_t(buffer_[pos_ + i]) << (8 * i);
#endif
            pos_ += 8;
            remaining_ -= 8;
            return value;
        }
        std::uint64_t header()
        {
            ensure(12);
            if (std::memcmp(buffer_.data() + pos_, "BFSPQRB\0", 8) != 0 || buffer_[pos_ + 8] != 1 ||
                buffer_[pos_ + 9] || buffer_[pos_ + 10] || buffer_[pos_ + 11])
                throw std::runtime_error("unsupported SPQR stats block stream");
            pos_ += 12;
            remaining_ -= 12;
            const auto blocks = u64();
            if (blocks > remaining_ / 16)
                throw std::runtime_error("truncated SPQR stats block headers");
            return blocks;
        }
        std::pair<std::uint64_t, std::uint64_t> block_header()
        {
            const auto n = u64(), e = u64();
            if (e > remaining_ / 16)
                throw std::runtime_error("truncated SPQR stats block edges");
            return {n, e};
        }
        template <class Consume> void edges(std::uint64_t n, std::uint64_t e, Consume consume)
        {
            if (e > remaining_ / 16)
                throw std::runtime_error("truncated SPQR stats block edges");
            for (std::uint64_t i = 0; i < e;)
            {
                ensure(16);
                const auto count = std::min<std::uint64_t>(e - i, (end_ - pos_) / 16);
                const auto *data = buffer_.data() + pos_;
                bool invalid = false;
                // One check per chunk, not per edge, and no graph is built until all edges pass
                for (std::uint64_t j = 0; j < count; ++j)
                {
                    const auto u = decode(data + 16 * j), v = decode(data + 16 * j + 8);
                    invalid |= (u >= n) | (v >= n) | (u == v);
                    consume(i + j, u, v);
                }
                if (invalid)
                    throw std::runtime_error("invalid edge in SPQR stats block stream");
                pos_ += count * 16;
                remaining_ -= count * 16;
                i += count;
            }
        }
        template <class Consume>
        void replay_edges(std::uint64_t offset, std::uint64_t n, std::uint64_t e, Consume consume)
        {
            const auto resume = position();
            if (offset > resume || e > (resume - offset) / 16 || resume - offset != e * 16)
                throw std::runtime_error("invalid SPQR stats edge replay range");
            const auto bytes = resume - offset;
            if (bytes <= pos_)
            {
                // Small blocks are reread from the buffer, no seek
                pos_ -= static_cast<std::size_t>(bytes);
                remaining_ += bytes;
            }
            else
            {
                seek_block(offset);
            }
            edges(n, e, consume);
        }
        // Skips edges without checking them. The worker checks every endpoint later
        void skip_edges(std::uint64_t e)
        {
            if (e > remaining_ / 16)
                throw std::runtime_error("truncated SPQR stats block edges");
            const auto bytes = e * 16;
            const auto buffered = end_ - pos_;
            if (bytes <= buffered)
                pos_ += static_cast<std::size_t>(bytes);
            else
            {
                const auto seek = bytes - buffered;
                if (seek > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
                    throw std::overflow_error("SPQR stats block seek is too large");
                in_.seekg(static_cast<std::streamoff>(seek), std::ios::cur);
                if (!in_)
                    throw std::runtime_error("cannot seek SPQR stats block stream");
                pos_ = end_ = 0;
            }
            remaining_ -= bytes;
        }
        void validate_edges(std::uint64_t n, std::uint64_t e)
        {
            edges(n, e, [](auto, auto, auto) {});
        }
        template <class T>
        void arrays(std::uint64_t n, std::uint64_t e, std::vector<T> &sources,
                    std::vector<T> &targets)
        {
            if (e > sources.max_size() || e > remaining_ / 16)
                throw std::runtime_error(
                    "SPQR stats edge arrays exceed available input/address space");
            sources.resize(static_cast<std::size_t>(e));
            targets.resize(static_cast<std::size_t>(e));
            edges(n, e,
                  [&](auto i, auto u, auto v)
                  {
                      if (u > std::numeric_limits<T>::max() || v > std::numeric_limits<T>::max())
                          throw std::runtime_error(
                              "SPQR stats endpoint cannot fit selected array type");
                      sources[i] = static_cast<T>(u);
                      targets[i] = static_cast<T>(v);
                  });
        }
        void finish()
        {
            if (remaining_ || in_.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("trailing data in SPQR stats block stream");
        }
    };
}
