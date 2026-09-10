// Entry points of the stats commands, which read a .spqri index and report on it.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <poll.h>
#include <string>
#include <thread>
#include <unistd.h>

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
    // gets only a stream of blocks, never the graph or index
    using SpqrRunner = std::function<void(const std::string &, const std::string &, std::uint32_t)>;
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
}
