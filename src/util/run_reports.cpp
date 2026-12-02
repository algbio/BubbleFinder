// Files that describe a run, written next to its output. Live progress, time and memory of each step, and the
// bubble metrics counted while solving.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <openssl/evp.h>
#include <ostream>
#include <queue>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "util/run_reports.hpp"
#include "util/safe_files.hpp"
#include "util/mem_time.hpp"
#include "io/gfa_parser.hpp"
#include "io/partitioned_input.hpp"

// Writes live progress of a run to a file, with time and memory samples, and reads it back.
#ifdef __linux__
#include <linux/fs.h>
#include <sys/syscall.h>
#endif

namespace bfcore::spqr_live
{
    namespace
    {

        std::uint64_t monotonic_ns()
        {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
        }

        std::uint64_t unix_ns()
        {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch())
                    .count());
        }

        std::string json_escape(const std::string &value)
        {
            std::ostringstream out;
            for (const unsigned char ch : value)
            {
                switch (ch)
                {
                case '\\':
                    out << "\\\\";
                    break;
                case '"':
                    out << "\\\"";
                    break;
                case '\n':
                    out << "\\n";
                    break;
                case '\r':
                    out << "\\r";
                    break;
                case '\t':
                    out << "\\t";
                    break;
                default:
                    if (ch < 0x20)
                    {
                        out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                            << static_cast<unsigned>(ch) << std::dec;
                    }
                    else
                    {
                        out << static_cast<char>(ch);
                    }
                }
            }
            return out.str();
        }

        void checked_add(std::uint64_t &destination, std::uint64_t value, const char *label)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - destination)
                throw std::overflow_error(std::string("SPQR live counter overflow: ") + label);
            destination += value;
        }

        std::uint64_t timeval_ns(const timeval &value)
        {
            return static_cast<std::uint64_t>(value.tv_sec) * 1000000000ull +
                   static_cast<std::uint64_t>(value.tv_usec) * 1000ull;
        }

        std::uint64_t current_rss_bytes()
        {
#ifdef __linux__
            std::ifstream in("/proc/self/statm");
            std::uint64_t pages = 0, resident = 0;
            if (in >> pages >> resident)
            {
                const long page_size = ::sysconf(_SC_PAGESIZE);
                if (page_size > 0 && resident <= std::numeric_limits<std::uint64_t>::max() /
                                                     static_cast<std::uint64_t>(page_size))
                    return resident * static_cast<std::uint64_t>(page_size);
            }
#endif
            rusage usage{};
            if (::getrusage(RUSAGE_SELF, &usage) != 0)
                return 0;
#ifdef __APPLE__
            return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
            return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024ull;
#endif
        }

        void write_all(int fd, const std::string &payload)
        {
            std::size_t offset = 0;
            while (offset < payload.size())
            {
                const ssize_t written =
                    ::write(fd, payload.data() + offset, payload.size() - offset);
                if (written < 0 && errno == EINTR)
                    continue;
                if (written <= 0)
                    throw std::runtime_error("cannot write SPQR live sidecar");
                offset += static_cast<std::size_t>(written);
            }
        }

        std::string extract_string(const std::string &json, const char *key)
        {
            const std::regex pattern(std::string("\\\"") + key + "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
            std::smatch match;
            if (!std::regex_search(json, match, pattern))
                throw std::runtime_error(std::string("SPQR live sidecar omitted ") + key);
            return match[1].str();
        }

        std::uint64_t extract_u64(const std::string &json, const char *key)
        {
            const std::regex pattern(std::string("\\\"") + key + "\\\"\\s*:\\s*([0-9]+)");
            std::smatch match;
            if (!std::regex_search(json, match, pattern))
                throw std::runtime_error(std::string("SPQR live sidecar omitted ") + key);
            std::size_t consumed = 0;
            const auto value = std::stoull(match[1].str(), &consumed);
            if (consumed != match[1].str().size())
                throw std::runtime_error(std::string("invalid SPQR live field ") + key);
            return value;
        }

        bool extract_bool(const std::string &json, const char *key)
        {
            const std::regex pattern(std::string("\\\"") + key + "\\\"\\s*:\\s*(true|false)");
            std::smatch match;
            if (!std::regex_search(json, match, pattern))
                throw std::runtime_error(std::string("SPQR live sidecar omitted ") + key);
            return match[1].str() == "true";
        }

    }

    std::string canonical_argv_sha256(const std::vector<std::string> &argv)
    {
        std::string framed;
        for (const auto &argument : argv)
            bfcore::append_framed(framed, argument);
        return bfcore::sha256_hex(framed);
    }

    std::string watchdog_policy_sha256(std::uint64_t ceiling_seconds)
    {
        return bfcore::sha256_hex(
            "bubblefinder-spqr-watchdog/1.0.0\nheartbeat_timeout_seconds=120\n"
            "stagnant_heartbeat_limit=3\nceiling_seconds=" +
            std::to_string(ceiling_seconds) + "\n");
    }

    struct Writer::Impl
    {
        std::string path;
        Metadata metadata;
        std::optional<std::uint64_t> blocks_total;
        std::chrono::seconds interval;
        bool coalesce_work_samples = false;
        std::uint64_t started_ns = monotonic_ns();
        std::uint64_t heartbeat_sequence = 0;
        std::uint64_t progress_sequence = 0;
        std::uint64_t last_progress_ns = started_ns;
        std::uint64_t blocks_processed = 0;
        std::uint64_t nodes_processed = 0;
        std::uint64_t edges_processed = 0;
        std::uint64_t native_u32_blocks = 0;
        std::uint64_t wide_u64_blocks = 0;
        std::uint64_t worker_cpu_user_ns = 0;
        std::uint64_t worker_cpu_system_ns = 0;
        std::uint64_t worker_rss_bytes = 0;
        std::uint64_t worker_heartbeat_sequence = 0;
        std::uint64_t worker_progress_sequence = 0;
        bool have_worker_resources = false;
        std::map<std::string, std::uint64_t> timings;
        std::string phase = "starting";
        struct PhaseInterval
        {
            std::string phase;
            std::uint64_t begin, end;
        };
        std::vector<PhaseInterval> phase_intervals;
        std::vector<PhaseInterval> reduction_intervals;
        std::uint64_t active_reducers = 0, reduction_begin_ns = 0;
        std::uint64_t phase_begin_ns = started_ns;
        bool work_enabled = false;
        std::string work_scope;
        std::string work_unit;
        std::uint64_t work_completed = 0;
        std::optional<std::uint64_t> work_total;
        bool completed = false;
        bool stopped = false;
        bool external_harness_durability = false;
        bool first_publication = true;
        std::uint64_t published_sequence = 0;
        std::mutex state_mutex;
        std::mutex io_mutex;
        std::condition_variable condition;
        std::thread thread;

        Impl(std::string output, Metadata values, std::optional<std::uint64_t> total,
             std::chrono::seconds heartbeat, bool coalesce)
            : path(std::move(output)), metadata(std::move(values)), blocks_total(total),
              interval(heartbeat), coalesce_work_samples(coalesce)
        {
            if (path.empty() || metadata.operation.empty() || interval.count() <= 0)
                throw std::invalid_argument("invalid SPQR live progress configuration");
            if (std::filesystem::exists(path))
                throw std::runtime_error("SPQR live sidecar already exists: " + path);
            const char *const durability = ::getenv("BF_SPQR_PROGRESS_DURABILITY");
            if (durability != nullptr && *durability != '\0')
            {
                if (std::strcmp(durability, "external") != 0)
                    throw std::invalid_argument(
                        "BF_SPQR_PROGRESS_DURABILITY must be unset or 'external'");
                if (metadata.operation != "spqri-create" || metadata.watchdog_mode != "measured")
                    throw std::invalid_argument(
                        "external live-progress durability is only valid for measured spqri-create");
                external_harness_durability = true;
                metadata.durability_owner = "external_harness";
            }
            progress_sequence = 1;
            if (metadata.operation == "spqri-create" && coalesce_work_samples)
                temporary_space::begin();
            publish();
            thread = std::thread([this] { run(); });
        }

        ~Impl() { stop_thread(); }

        void change_phase(const std::string &next)
        {
            if (phase == next)
                return;
            if (metadata.operation == "spqri-create" && coalesce_work_samples)
            {
                const auto now = monotonic_ns();
                phase_intervals.push_back({phase, phase_begin_ns, now});
                phase_begin_ns = now;
            }
            phase = next;
        }

        std::string serialize()
        {
            const std::uint64_t now = monotonic_ns();
            rusage usage{};
            (void)::getrusage(RUSAGE_SELF, &usage);
            const std::uint64_t ownUser = timeval_ns(usage.ru_utime);
            const std::uint64_t ownSystem = timeval_ns(usage.ru_stime);
            const std::uint64_t ownRss = current_rss_bytes();
            std::ostringstream out;
            out << "{\n"
                << "  \"schema\": \"bubblefinder-spqr-live-progress/1.0.0\",\n"
                << "  \"operation\": \"" << json_escape(metadata.operation) << "\",\n"
                << "  \"phase\": \"" << json_escape(phase) << "\",\n"
                << "  \"pid\": " << static_cast<unsigned long long>(::getpid()) << ",\n"
                << "  \"argv_sha256\": \"" << canonical_argv_sha256(metadata.argv) << "\",\n"
                << "  \"argv\": [";
            for (std::size_t i = 0; i < metadata.argv.size(); ++i)
            {
                if (i)
                    out << ',';
                out << "\"" << json_escape(metadata.argv[i]) << "\"";
            }
            out << "],\n"
                << "  \"watchdog_mode\": \"" << json_escape(metadata.watchdog_mode) << "\",\n"
                << "  \"watchdog_ceiling_seconds\": " << metadata.watchdog_ceiling_seconds << ",\n"
                << "  \"watchdog_policy_sha256\": \""
                << watchdog_policy_sha256(metadata.watchdog_ceiling_seconds) << "\",\n"
                << "  \"pilot_policy_sha256\": "
                << (metadata.pilot_policy_sha256.empty()
                        ? "null"
                        : "\"" + json_escape(metadata.pilot_policy_sha256) + "\"")
                << ",\n"
                << "  \"heartbeat_sequence\": " << heartbeat_sequence << ",\n"
                << "  \"phase_activity_sequence\": " << heartbeat_sequence << ",\n"
                << "  \"progress_sequence\": " << progress_sequence << ",\n"
                << "  \"heartbeat_unix_ns\": " << unix_ns() << ",\n"
                << "  \"elapsed_monotonic_ns\": " << (now - started_ns) << ",\n"
                << "  \"last_progress_elapsed_ns\": " << (last_progress_ns - started_ns) << ",\n"
                << "  \"progress\": {\"blocks_processed\": " << blocks_processed
                << ", \"blocks_total\": ";
            if (blocks_total)
                out << *blocks_total;
            else
                out << "null";
            out << ", \"nodes_processed\": " << nodes_processed
                << ", \"edges_processed\": " << edges_processed << "},\n";
            if (work_enabled)
            {
                out << "  \"progress_scope\": \"" << json_escape(work_scope) << "\",\n"
                    << "  \"progress_unit\": \"" << json_escape(work_unit) << "\",\n"
                    << "  \"progress_completed_units\": " << work_completed << ",\n"
                    << "  \"progress_total_units\": ";
                if (work_total)
                    out << *work_total;
                else
                    out << "null";
                out << ",\n";
            }
            if (metadata.operation == "spqri-create" && coalesce_work_samples)
            {
                const auto temporary = temporary_space::snapshot();
                out << "  \"tmp_current_bytes\": " << temporary.disk << ",\n"
                    << "  \"tmp_peak_bytes\": " << temporary.disk_peak << ",\n"
                    << "  \"tmp_ram_current_bytes\": " << temporary.ram << ",\n"
                    << "  \"tmp_ram_peak_bytes\": " << temporary.ram_peak << ",\n"
                    << "  \"tmp_accounting_valid\": " << (temporary.valid ? "true" : "false")
                    << ",\n"
                    << "  \"tmp_accounting_basis\": \"owned_scratch_logical_extents_excluding_final_output\",\n";
                // Write the full history once, after success. Each second would be too slow
                if (completed)
                {
                    out << "  \"reduction_interval_basis\": \"union_of_actual_backend_reducer_wall_intervals_may_overlap_primary_phases\",\n"
                        << "  \"reduction_intervals_monotonic_ns\": [";
                    bool first_reduction = true;
                    for (const auto &interval : reduction_intervals)
                    {
                        if (!first_reduction)
                            out << ',';
                        first_reduction = false;
                        out << "{\"phase\":\"reduce_graph\",\"begin\":" << interval.begin
                            << ",\"end\":" << interval.end << '}';
                    }
                    if (active_reducers)
                    {
                        if (!first_reduction)
                            out << ',';
                        out << "{\"phase\":\"reduce_graph\",\"begin\":" << reduction_begin_ns
                            << ",\"end\":" << now << '}';
                    }
                    out << "],\n";
                    out << "  \"phase_interval_basis\": \"primary_control_flow_not_exclusive_cpu_cost\",\n"
                        << "  \"phase_intervals_monotonic_ns\": [";
                    for (const auto &interval : phase_intervals)
                    {
                        out << "{\"phase\":\"" << json_escape(interval.phase)
                            << "\",\"begin\":" << interval.begin << ",\"end\":" << interval.end
                            << "},";
                    }
                    out << "{\"phase\":\"" << json_escape(phase)
                        << "\",\"begin\":" << phase_begin_ns << ",\"end\":" << now << "}],\n";
                }
            }
            out << "  \"path_counters\": {\"native_u32_blocks\": " << native_u32_blocks
                << ", \"wide_u64_blocks\": " << wide_u64_blocks << "},\n"
                << "  \"phase_timings_ns\": {";
            bool first = true;
            for (const auto &[name, elapsed] : timings)
            {
                if (!first)
                    out << ',';
                first = false;
                out << "\"" << json_escape(name) << "\":" << elapsed;
            }
            out << "},\n"
                << "  \"resources\": {\"cpu_user_ns\": "
                << (have_worker_resources ? worker_cpu_user_ns : ownUser) << ", \"cpu_system_ns\": "
                << (have_worker_resources ? worker_cpu_system_ns : ownSystem)
                << ", \"rss_bytes\": " << (have_worker_resources ? worker_rss_bytes : ownRss)
                << ", \"scope\": \""
                << (have_worker_resources ? "active_helper" : "command_process") << "\"},\n"
                << "  \"source_sha256\": "
                << (metadata.source_sha256.empty()
                        ? "null"
                        : "\"" + json_escape(metadata.source_sha256) + "\"")
                << ",\n"
                << "  \"artifact_magic_hex\": "
                << (metadata.artifact_magic_hex.empty()
                        ? "null"
                        : "\"" + json_escape(metadata.artifact_magic_hex) + "\"")
                << ",\n"
                << "  \"artifact_version\": ";
            if (metadata.artifact_version)
                out << *metadata.artifact_version;
            else
                out << "null";
            out << ",\n  \"durability_owner\": "
                << (metadata.durability_owner.empty()
                        ? "null"
                        : "\"" + json_escape(metadata.durability_owner) + "\"")
                << ",\n"
                << "  \"intermediate_updates_durable\": "
                << (external_harness_durability ? "false" : "true") << ",\n"
                << "  \"completed\": " << (completed ? "true" : "false") << "\n}\n";
            return out.str();
        }

        void publish()
        {
            std::string payload;
            std::uint64_t sequence = 0;
            {
                std::lock_guard<std::mutex> lock(state_mutex);
                ++heartbeat_sequence;
                sequence = heartbeat_sequence;
                payload = serialize();
            }
            std::lock_guard<std::mutex> io_lock(io_mutex);
            if (sequence <= published_sequence)
                return;
            const std::filesystem::path destination(path);
            const auto directory = destination.parent_path().empty() ? std::filesystem::path(".")
                                                                     : destination.parent_path();
            const std::string temporary =
                path + ".tmp." + std::to_string(static_cast<unsigned long long>(::getpid())) + "." +
                std::to_string(sequence);
            const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
            if (fd < 0)
                throw std::runtime_error("cannot create SPQR live sidecar temporary");
            try
            {
                write_all(fd, payload);
                if (!external_harness_durability && ::fsync(fd) != 0)
                    throw std::runtime_error("cannot fsync SPQR live sidecar");
                if (::close(fd) != 0)
                    throw std::runtime_error("cannot close SPQR live sidecar");
            }
            catch (...)
            {
                (void)::close(fd);
                (void)::unlink(temporary.c_str());
                throw;
            }
            int renamed = 0;
            if (first_publication)
            {
                renamed = bfcore::publish_regular_file_noreplace(temporary.c_str(), path.c_str());
            }
            else
            {
                renamed = ::rename(temporary.c_str(), path.c_str());
            }
            if (renamed != 0)
            {
                const int error = errno;
                (void)::unlink(temporary.c_str());
                throw std::runtime_error(
                    std::string("cannot atomically publish SPQR live sidecar: ") +
                    std::strerror(error));
            }
            first_publication = false;
            published_sequence = sequence;
            if (!external_harness_durability)
            {
                const int directory_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY);
                if (directory_fd < 0 || ::fsync(directory_fd) != 0)
                {
                    if (directory_fd >= 0)
                        (void)::close(directory_fd);
                    throw std::runtime_error("cannot fsync SPQR live sidecar directory");
                }
                (void)::close(directory_fd);
            }
        }

        void mark_progress()
        {
            ++progress_sequence;
            last_progress_ns = monotonic_ns();
        }

        void run() noexcept
        {
            std::unique_lock<std::mutex> lock(state_mutex);
            std::uint64_t sampled_progress = 0;
            std::uint64_t sampled_temporary = 0;
            auto next_heartbeat = std::chrono::steady_clock::now();
            while (!stopped)
            {
                if (condition.wait_for(lock, interval, [this] { return stopped; }))
                    break;
                // Skip rewriting an unchanged file, but still write a heartbeat every 60 seconds
                const auto temporary_sequence =
                    metadata.operation == "spqri-create" && coalesce_work_samples
                        ? temporary_space::snapshot().sequence
                        : 0;
                if (coalesce_work_samples && sampled_progress == progress_sequence &&
                    sampled_temporary == temporary_sequence &&
                    std::chrono::steady_clock::now() < next_heartbeat)
                    continue;
                const auto observed_progress = progress_sequence;
                lock.unlock();
                bool success = false;
                try
                {
                    publish();
                    success = true;
                }
                catch (...)
                {
                }
                lock.lock();
                if (success)
                {
                    sampled_progress = observed_progress;
                    sampled_temporary = temporary_sequence;
                    next_heartbeat = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                }
            }
        }

        void stop_thread() noexcept
        {
            {
                std::lock_guard<std::mutex> lock(state_mutex);
                if (stopped)
                    return;
                stopped = true;
            }
            condition.notify_all();
            if (thread.joinable())
                thread.join();
        }
    };

    Writer::Writer(std::string path, Metadata metadata, std::optional<std::uint64_t> blocks_total,
                   std::chrono::seconds heartbeat_interval, bool coalesce_work_samples)
        : impl_(std::make_unique<Impl>(std::move(path), std::move(metadata), blocks_total,
                                       heartbeat_interval, coalesce_work_samples))
    {
    }

    Writer::~Writer()
    {
        if (!impl_)
            return;
        try
        {
            {
                std::lock_guard<std::mutex> lock(impl_->state_mutex);
                if (!impl_->completed)
                {
                    impl_->change_phase("failed");
                    impl_->mark_progress();
                }
            }
            impl_->publish();
        }
        catch (...)
        {
        }
        impl_->stop_thread();
        if (impl_->metadata.operation == "spqri-create" && impl_->coalesce_work_samples)
            temporary_space::enabled.store(false, std::memory_order_relaxed);
    }

    bool Writer::records_work_intervals() const noexcept
    {
        return impl_->coalesce_work_samples && impl_->metadata.operation == "spqri-create";
    }

    void Writer::reduction_activity(bool entering)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        const auto now = monotonic_ns();
        if (entering)
        {
            if (impl_->active_reducers++ == 0)
                impl_->reduction_begin_ns = now;
        }
        else
        {
            if (impl_->active_reducers == 0)
                std::terminate();
            if (--impl_->active_reducers == 0)
                impl_->reduction_intervals.push_back(
                    {"reduce_graph", impl_->reduction_begin_ns, now});
        }
    }

    void Writer::set_phase(const std::string &phase)
    {
        if (phase.empty())
            throw std::invalid_argument("empty SPQR live phase");
        {
            std::lock_guard<std::mutex> lock(impl_->state_mutex);
            impl_->change_phase(phase);
            if (impl_->work_enabled)
            {
                impl_->work_scope.clear();
                impl_->work_unit.clear();
                impl_->work_completed = 0;
                impl_->work_total.reset();
            }
            impl_->mark_progress();
        }
        impl_->publish();
    }

    void Writer::set_phase_deferred(const std::string &phase)
    {
        if (phase.empty())
            throw std::invalid_argument("empty SPQR live phase");
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        impl_->change_phase(phase);
        if (impl_->work_enabled)
        {
            impl_->work_scope.clear();
            impl_->work_unit.clear();
            impl_->work_completed = 0;
            impl_->work_total.reset();
        }
        impl_->mark_progress();
    }

    void Writer::set_work_deferred(const std::string &phase, const std::string &scope,
                                   const std::string &unit, std::uint64_t completed,
                                   std::uint64_t total)
    {
        if (phase.empty() || scope.empty() || unit.empty() || completed > total)
            throw std::invalid_argument("invalid SPQR work progress scope/counts");
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        impl_->work_enabled = true;
        impl_->change_phase(phase);
        impl_->work_scope = scope;
        impl_->work_unit = unit;
        impl_->work_completed = completed;
        impl_->work_total = total;
        impl_->mark_progress();
    }

    void Writer::advance_work_deferred(std::uint64_t amount)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (!impl_->work_total || amount > *impl_->work_total - impl_->work_completed)
            throw std::logic_error("SPQR work progress exceeds its declared scope");
        impl_->work_completed += amount;
        impl_->mark_progress();
    }

    void Writer::add_phase_time(const std::string &phase, std::uint64_t elapsed_ns)
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        checked_add(impl_->timings[phase], elapsed_ns, "phase timing");
    }

    void Writer::advance(std::uint64_t blocks, std::uint64_t nodes, std::uint64_t edges)
    {
        {
            std::lock_guard<std::mutex> lock(impl_->state_mutex);
            checked_add(impl_->blocks_processed, blocks, "blocks");
            checked_add(impl_->nodes_processed, nodes, "nodes");
            checked_add(impl_->edges_processed, edges, "edges");
            impl_->mark_progress();
        }
        impl_->publish();
    }

    void Writer::record_native_u32_block()
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        checked_add(impl_->native_u32_blocks, 1, "native u32 blocks");
    }

    void Writer::record_wide_u64_block()
    {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        checked_add(impl_->wide_u64_blocks, 1, "wide u64 blocks");
    }

    void Writer::mirror_worker_snapshot(const Snapshot &snapshot)
    {
        if (snapshot.operation != "spqr-rust-stats" || snapshot.phase.empty())
            throw std::runtime_error("cannot mirror an unrelated SPQR helper snapshot");
        {
            std::lock_guard<std::mutex> lock(impl_->state_mutex);
            if (snapshot.heartbeat_sequence < impl_->worker_heartbeat_sequence ||
                snapshot.progress_sequence < impl_->worker_progress_sequence ||
                snapshot.blocks_processed < impl_->blocks_processed ||
                snapshot.nodes_processed < impl_->nodes_processed ||
                snapshot.edges_processed < impl_->edges_processed ||
                snapshot.native_u32_blocks < impl_->native_u32_blocks ||
                snapshot.wide_u64_blocks < impl_->wide_u64_blocks)
                throw std::runtime_error("SPQR helper progress is non-monotone");
            const bool changed = snapshot.phase != impl_->phase ||
                                 snapshot.progress_sequence != impl_->worker_progress_sequence ||
                                 snapshot.cpu_user_ns > impl_->worker_cpu_user_ns ||
                                 snapshot.cpu_system_ns > impl_->worker_cpu_system_ns;
            impl_->worker_heartbeat_sequence = snapshot.heartbeat_sequence;
            impl_->worker_progress_sequence = snapshot.progress_sequence;
            impl_->phase = snapshot.phase;
            impl_->blocks_total = snapshot.blocks_total;
            impl_->blocks_processed = snapshot.blocks_processed;
            impl_->nodes_processed = snapshot.nodes_processed;
            impl_->edges_processed = snapshot.edges_processed;
            impl_->native_u32_blocks = snapshot.native_u32_blocks;
            impl_->wide_u64_blocks = snapshot.wide_u64_blocks;
            impl_->timings = snapshot.phase_timings_ns;
            impl_->worker_cpu_user_ns = snapshot.cpu_user_ns;
            impl_->worker_cpu_system_ns = snapshot.cpu_system_ns;
            impl_->worker_rss_bytes = snapshot.rss_bytes;
            impl_->have_worker_resources = true;
            if (changed)
                impl_->mark_progress();
        }
        impl_->publish();
    }

    void Writer::finish()
    {
        {
            std::lock_guard<std::mutex> lock(impl_->state_mutex);
            impl_->change_phase("complete");
            if (impl_->work_enabled)
            {
                impl_->work_scope = "command_completion";
                impl_->work_unit = "commands";
                impl_->work_completed = 1;
                impl_->work_total = 1;
            }
            impl_->completed = true;
            impl_->mark_progress();
        }
        impl_->publish();
        impl_->stop_thread();
    }

    Snapshot read_snapshot(const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open SPQR live sidecar: " + path);
        const std::string json((std::istreambuf_iterator<char>(in)),
                               std::istreambuf_iterator<char>());
        if (json.find("\"schema\": \"bubblefinder-spqr-live-progress/1.0.0\"") == std::string::npos)
            throw std::runtime_error("unsupported SPQR live sidecar schema");
        Snapshot snapshot;
        snapshot.operation = extract_string(json, "operation");
        snapshot.phase = extract_string(json, "phase");
        snapshot.argv_sha256 = extract_string(json, "argv_sha256");
        snapshot.heartbeat_sequence = extract_u64(json, "heartbeat_sequence");
        snapshot.phase_activity_sequence = extract_u64(json, "phase_activity_sequence");
        snapshot.progress_sequence = extract_u64(json, "progress_sequence");
        snapshot.heartbeat_unix_ns = extract_u64(json, "heartbeat_unix_ns");
        snapshot.elapsed_monotonic_ns = extract_u64(json, "elapsed_monotonic_ns");
        snapshot.last_progress_elapsed_ns = extract_u64(json, "last_progress_elapsed_ns");
        snapshot.blocks_processed = extract_u64(json, "blocks_processed");
        snapshot.nodes_processed = extract_u64(json, "nodes_processed");
        snapshot.edges_processed = extract_u64(json, "edges_processed");
        snapshot.native_u32_blocks = extract_u64(json, "native_u32_blocks");
        snapshot.wide_u64_blocks = extract_u64(json, "wide_u64_blocks");
        snapshot.cpu_user_ns = extract_u64(json, "cpu_user_ns");
        snapshot.cpu_system_ns = extract_u64(json, "cpu_system_ns");
        snapshot.rss_bytes = extract_u64(json, "rss_bytes");
        snapshot.completed = extract_bool(json, "completed");
        const std::regex total_pattern("\\\"blocks_total\\\"\\s*:\\s*([0-9]+|null)");
        std::smatch total_match;
        if (!std::regex_search(json, total_match, total_pattern))
            throw std::runtime_error("SPQR live sidecar omitted blocks_total");
        if (total_match[1].str() != "null")
            snapshot.blocks_total = std::stoull(total_match[1].str());
        static constexpr const char *timers[] = {
            "graph_materialization",       "decomposition_build", "normalize",   "compact",
            "certificate_materialization", "index_finalization",  "binary_write"};
        const auto readTimer = [&](const char *timer)
        {
            const std::regex pattern(std::string("\\\"") + timer + "\\\"\\s*:\\s*([0-9]+)");
            std::smatch match;
            if (std::regex_search(json, match, pattern))
                snapshot.phase_timings_ns[timer] = std::stoull(match[1].str());
        };
        for (const char *timer : timers)
            readTimer(timer);
        // Worker snapshots have no parent timers, so skip the regex work for them
        if (json.find("\"parent_input_metadata\"") != std::string::npos)
        {
            static constexpr const char *parentTimers[] = {
                "parent_input_metadata",
                "parent_worker_dispatch_wait",
                "parent_worker_reported_elapsed",
                "parent_result_reread_validate_total",
                "parent_certificate_read_validate_prepare",
                "parent_certificate_block_canonicalization",
                "parent_certificate_corpus_canonicalization",
                "parent_result_receipt_validation",
                "parent_report_generation_write",
                "parent_report_atomic_output_total",
                "parent_report_atomic_output_setup_flush_publish",
                "parent_elapsed_through_report_publication"};
            for (const char *timer : parentTimers)
                readTimer(timer);
        }
        return snapshot;
    }

    std::string snapshot_json_value(const Snapshot &snapshot)
    {
        std::ostringstream out;
        out << "{\"schema\":\"bubblefinder-spqr-live-progress-summary/1.0.0\","
            << "\"operation\":\"" << json_escape(snapshot.operation) << "\","
            << "\"phase\":\"" << json_escape(snapshot.phase) << "\","
            << "\"argv_sha256\":\"" << json_escape(snapshot.argv_sha256) << "\","
            << "\"heartbeat_sequence\":" << snapshot.heartbeat_sequence << ','
            << "\"phase_activity_sequence\":" << snapshot.phase_activity_sequence << ','
            << "\"progress_sequence\":" << snapshot.progress_sequence << ','
            << "\"blocks_processed\":" << snapshot.blocks_processed << ','
            << "\"blocks_total\":" << snapshot.blocks_total << ','
            << "\"nodes_processed\":" << snapshot.nodes_processed << ','
            << "\"edges_processed\":" << snapshot.edges_processed << ','
            << "\"native_u32_blocks\":" << snapshot.native_u32_blocks << ','
            << "\"wide_u64_blocks\":" << snapshot.wide_u64_blocks << ','
            << "\"cpu_user_ns\":" << snapshot.cpu_user_ns << ','
            << "\"cpu_system_ns\":" << snapshot.cpu_system_ns << ','
            << "\"rss_bytes\":" << snapshot.rss_bytes << ',' << "\"phase_timings_ns\":{";
        bool first = true;
        for (const auto &[name, elapsed] : snapshot.phase_timings_ns)
        {
            if (!first)
                out << ',';
            first = false;
            out << "\"" << json_escape(name) << "\":" << elapsed;
        }
        out << "},\"completed\":" << (snapshot.completed ? "true" : "false") << '}';
        return out.str();
    }

}

// Copies an input file, hashes it with SHA256 and writes a small JSON record, so a run keeps the input it used.
namespace bfcore::spqr_raw_evidence
{
    namespace
    {

        class ScopedFd
        {
          public:
            explicit ScopedFd(int fd = -1) : fd_(fd) {}
            ~ScopedFd()
            {
                if (fd_ >= 0)
                    ::close(fd_);
            }
            ScopedFd(const ScopedFd &) = delete;
            ScopedFd &operator=(const ScopedFd &) = delete;
            int get() const { return fd_; }
            int release() { return std::exchange(fd_, -1); }

          private:
            int fd_;
        };

        using DigestContext = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;

        class Digest
        {
          public:
            Digest() : context_(EVP_MD_CTX_new(), EVP_MD_CTX_free)
            {
                if (!context_ || EVP_DigestInit_ex(context_.get(), EVP_sha256(), nullptr) != 1)
                    throw std::runtime_error("cannot initialize raw-evidence SHA-256");
            }

            void update(const char *bytes, std::size_t size)
            {
                if (EVP_DigestUpdate(context_.get(), bytes, size) != 1)
                    throw std::runtime_error("cannot update raw-evidence SHA-256");
            }

            std::string finish()
            {
                std::array<unsigned char, EVP_MAX_MD_SIZE> bytes{};
                unsigned int size = 0;
                if (EVP_DigestFinal_ex(context_.get(), bytes.data(), &size) != 1 || size != 32u)
                    throw std::runtime_error("cannot finish raw-evidence SHA-256");
                std::ostringstream out;
                out << std::hex << std::setfill('0');
                for (unsigned int i = 0; i < size; ++i)
                    out << std::setw(2) << static_cast<unsigned int>(bytes[i]);
                return out.str();
            }

          private:
            DigestContext context_;
        };

        void record_error(CopyResult &result, const std::string &stage, int error,
                          const std::string &detail)
        {
            if (!result.error_stage.empty())
                return;
            result.error_stage = stage;
            result.error_number = error;
            result.error_message = detail;
            if (error != 0)
            {
                result.error_message += ": ";
                result.error_message += std::strerror(error);
            }
        }

        std::runtime_error system_error(const std::string &action, const std::string &path,
                                        int error)
        {
            return std::runtime_error(action + " '" + path + "': " + std::strerror(error));
        }

        bool write_all(int fd, const char *bytes, std::size_t size, std::uint64_t &written,
                       int &error)
        {
            std::size_t offset = 0;
            while (offset < size)
            {
                const ssize_t count = ::write(fd, bytes + offset, size - offset);
                if (count > 0)
                {
                    offset += static_cast<std::size_t>(count);
                    written += static_cast<std::uint64_t>(count);
                    continue;
                }
                if (count < 0 && errno == EINTR)
                    continue;
                error = count == 0 ? EIO : errno;
                return false;
            }
            return true;
        }

        struct HashProbe
        {
            bool complete = false;
            std::uint64_t bytes = 0;
            std::string sha256;
            int error = 0;
        };

        HashProbe hash_open_file(int fd)
        {
            HashProbe probe;
            if (::lseek(fd, 0, SEEK_SET) < 0)
            {
                probe.error = errno;
                return probe;
            }
            Digest digest;
            std::array<char, 1024u * 1024u> buffer{};
            while (true)
            {
                const ssize_t count = ::read(fd, buffer.data(), buffer.size());
                if (count > 0)
                {
                    digest.update(buffer.data(), static_cast<std::size_t>(count));
                    probe.bytes += static_cast<std::uint64_t>(count);
                    continue;
                }
                if (count == 0)
                {
                    probe.complete = true;
                    probe.sha256 = digest.finish();
                    return probe;
                }
                if (errno == EINTR)
                    continue;
                probe.error = errno;
                probe.sha256 = digest.finish();
                return probe;
            }
        }

        void append_json_string(std::ostream &out, const std::string &value)
        {
            static constexpr char hex[] = "0123456789abcdef";
            out << '"';
            for (const unsigned char ch : value)
            {
                switch (ch)
                {
                case '"':
                    out << "\\\"";
                    break;
                case '\\':
                    out << "\\\\";
                    break;
                case '\b':
                    out << "\\b";
                    break;
                case '\f':
                    out << "\\f";
                    break;
                case '\n':
                    out << "\\n";
                    break;
                case '\r':
                    out << "\\r";
                    break;
                case '\t':
                    out << "\\t";
                    break;
                default:
                    if (ch < 0x20u)
                        out << "\\u00" << hex[ch >> 4u] << hex[ch & 0x0fu];
                    else
                        out << static_cast<char>(ch);
                }
            }
            out << '"';
        }

        void close_checked(ScopedFd &fd, const std::string &path)
        {
            const int raw = fd.release();
            if (raw >= 0 && ::close(raw) != 0)
                throw system_error("cannot close raw-evidence file", path, errno);
        }

    }

    CopyResult preserve(const std::string &source_path, const std::string &evidence_directory,
                        const std::string &destination_name, const CopyOptions &options)
    {
        CopyResult result;
        result.source_path = source_path;
        result.requested_name = destination_name;
        result.partial_name = destination_name + ".partial";

        secure_temp::PrivateDirectory directory(evidence_directory, "SPQR raw-evidence output");

        int source_flags = O_RDONLY;
#ifdef O_CLOEXEC
        source_flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
        source_flags |= O_NOFOLLOW;
#endif
        ScopedFd source(::open(source_path.c_str(), source_flags));
        if (source.get() < 0)
        {
            record_error(result, "open_source", errno, "cannot open raw backend result");
            return result;
        }
        result.source_opened = true;

        struct stat source_before
        {
        };
        if (::fstat(source.get(), &source_before) != 0)
        {
            record_error(result, "stat_source_before", errno, "cannot inspect raw backend result");
            return result;
        }
        result.source_regular = S_ISREG(source_before.st_mode);
        if (!result.source_regular)
        {
            record_error(result, "validate_source", EINVAL,
                         "raw backend result is not a regular file");
            return result;
        }
        result.source_size_before = static_cast<std::uint64_t>(source_before.st_size);

        ScopedFd destination(directory.open_named_exclusive(result.partial_name, 0600));
        if (destination.get() < 0)
        {
            record_error(result, "create_destination", errno,
                         "cannot create no-clobber raw-evidence destination");
        }
        else
        {
            result.destination_created = true;
        }

        Digest source_digest;
        std::array<char, 1024u * 1024u> buffer{};
        bool destination_usable = destination.get() >= 0;
        while (true)
        {
            const ssize_t count = ::read(source.get(), buffer.data(), buffer.size());
            if (count > 0)
            {
                const std::size_t size = static_cast<std::size_t>(count);
                source_digest.update(buffer.data(), size);
                result.bytes_read += static_cast<std::uint64_t>(size);

                if (destination_usable)
                {
                    std::size_t allowed = size;
                    if (options.fail_after_bytes != std::numeric_limits<std::uint64_t>::max())
                    {
                        const std::uint64_t remaining =
                            result.bytes_written < options.fail_after_bytes
                                ? options.fail_after_bytes - result.bytes_written
                                : 0;
                        if (remaining < allowed)
                            allowed = static_cast<std::size_t>(remaining);
                    }
                    int write_error = 0;
                    if (allowed != 0 && !write_all(destination.get(), buffer.data(), allowed,
                                                   result.bytes_written, write_error))
                    {
                        record_error(result, "write_destination", write_error,
                                     "cannot copy raw backend result");
                        destination_usable = false;
                    }
                    if (destination_usable && allowed != size)
                    {
                        record_error(result, "injected_copy_failure", EIO,
                                     "injected raw-evidence copy failure");
                        destination_usable = false;
                    }
                }
                continue;
            }
            if (count == 0)
            {
                result.source_eof = true;
                break;
            }
            if (errno == EINTR)
                continue;
            record_error(result, "read_source", errno, "cannot read raw backend result");
            break;
        }
        result.source_sha256 = source_digest.finish();
        result.source_hash_complete = result.source_eof;

        struct stat source_after
        {
        };
        if (::fstat(source.get(), &source_after) != 0)
        {
            record_error(result, "stat_source_after", errno, "cannot reinspect raw backend result");
        }
        else
        {
            result.source_size_after = static_cast<std::uint64_t>(source_after.st_size);
            result.source_stable = result.source_eof &&
                                   source_before.st_dev == source_after.st_dev &&
                                   source_before.st_ino == source_after.st_ino &&
                                   source_before.st_size == source_after.st_size &&
                                   source_before.st_mtime == source_after.st_mtime &&
                                   result.bytes_read == result.source_size_before;
            if (!result.source_stable)
                record_error(result, "verify_source", EIO,
                             "raw backend result changed or was truncated during copy");
        }

        if (destination.get() >= 0)
        {
            if (::fsync(destination.get()) != 0)
            {
                record_error(result, "sync_destination", errno,
                             "cannot fsync raw-evidence destination");
            }
            else
            {
                result.destination_synced = true;
            }

            struct stat destination_status
            {
            };
            if (::fstat(destination.get(), &destination_status) != 0)
            {
                record_error(result, "stat_destination", errno,
                             "cannot inspect raw-evidence destination");
            }
            else
            {
                result.destination_size = static_cast<std::uint64_t>(destination_status.st_size);
            }

            const HashProbe destination_hash = hash_open_file(destination.get());
            result.destination_hash_complete = destination_hash.complete;
            result.destination_sha256 = destination_hash.sha256;
            if (!destination_hash.complete)
            {
                record_error(result, "hash_destination", destination_hash.error,
                             "cannot hash raw-evidence destination");
            }
        }

        if (result.error_stage.empty() &&
            (!result.source_hash_complete || !result.destination_hash_complete ||
             result.bytes_written != result.source_size_before ||
             result.destination_size != result.source_size_before ||
             result.source_sha256 != result.destination_sha256))
        {
            record_error(result, "verify_copy", EIO, "raw-evidence size or SHA-256 mismatch");
        }

        if (result.error_stage.empty())
        {
            if (::linkat(directory.fd(), result.partial_name.c_str(), directory.fd(),
                         destination_name.c_str(), 0) != 0)
            {
                record_error(result, "publish_destination", errno,
                             "cannot publish raw evidence without clobbering");
            }
            else
            {
                result.destination_published = true;
                result.published_name = destination_name;
                if (::fsync(directory.fd()) != 0)
                {
                    record_error(result, "sync_published_directory", errno,
                                 "cannot fsync raw-evidence directory");
                }
                else if (::unlinkat(directory.fd(), result.partial_name.c_str(), 0) != 0)
                {
                    record_error(result, "remove_partial_link", errno,
                                 "cannot remove published raw-evidence partial link");
                }
                else if (::fsync(directory.fd()) != 0)
                {
                    record_error(result, "sync_clean_directory", errno,
                                 "cannot fsync cleaned raw-evidence directory");
                }
                else
                {
                    result.partial_name.clear();
                    result.directory_synced = true;
                    result.complete = true;
                }
            }
        }
        return result;
    }

    std::string receipt_json(const CopyResult &result, bool source_retained)
    {
        std::ostringstream out;
        out << "{\n  \"schema\": \"bubblefinder-spqr-raw-evidence/1.0.0\",\n"
            << "  \"status\": \"" << (result.complete ? "complete" : "failed")
            << "\",\n  \"source\": {\"path\": ";
        append_json_string(out, result.source_path);
        out << ", \"opened\": " << (result.source_opened ? "true" : "false")
            << ", \"regular\": " << (result.source_regular ? "true" : "false")
            << ", \"size_before_bytes\": " << result.source_size_before
            << ", \"size_after_bytes\": " << result.source_size_after
            << ", \"bytes_read\": " << result.bytes_read
            << ", \"eof\": " << (result.source_eof ? "true" : "false")
            << ", \"stable\": " << (result.source_stable ? "true" : "false") << ", \"sha256\": ";
        if (result.source_sha256.empty())
            out << "null";
        else
            append_json_string(out, result.source_sha256);
        out << ", \"hash_complete\": " << (result.source_hash_complete ? "true" : "false")
            << ", \"retained\": " << (source_retained ? "true" : "false")
            << "},\n  \"destination\": {\"requested_name\": ";
        append_json_string(out, result.requested_name);
        out << ", \"published_name\": ";
        if (result.published_name.empty())
            out << "null";
        else
            append_json_string(out, result.published_name);
        out << ", \"partial_name\": ";
        if (result.partial_name.empty())
            out << "null";
        else
            append_json_string(out, result.partial_name);
        out << ", \"created\": " << (result.destination_created ? "true" : "false")
            << ", \"bytes_written\": " << result.bytes_written
            << ", \"size_bytes\": " << result.destination_size << ", \"sha256\": ";
        if (result.destination_sha256.empty())
            out << "null";
        else
            append_json_string(out, result.destination_sha256);
        out << ", \"hash_complete\": " << (result.destination_hash_complete ? "true" : "false")
            << ", \"file_synced\": " << (result.destination_synced ? "true" : "false")
            << ", \"published_no_clobber\": " << (result.destination_published ? "true" : "false")
            << ", \"directory_synced\": " << (result.directory_synced ? "true" : "false")
            << "},\n  \"error\": ";
        if (result.error_stage.empty())
        {
            out << "null\n";
        }
        else
        {
            out << "{\"stage\": ";
            append_json_string(out, result.error_stage);
            out << ", \"errno\": " << result.error_number << ", \"message\": ";
            append_json_string(out, result.error_message);
            out << "}\n";
        }
        out << "}\n";
        return out.str();
    }

    void write_receipt_no_clobber(const std::string &evidence_directory,
                                  const std::string &receipt_name, const std::string &contents)
    {
        secure_temp::PrivateDirectory directory(evidence_directory, "SPQR raw-evidence receipt");
        const std::string partial_name = receipt_name + ".partial";
        ScopedFd receipt(directory.open_named_exclusive(partial_name, 0600));
        if (receipt.get() < 0)
            throw system_error("cannot create no-clobber evidence receipt",
                               directory.child_path(partial_name), errno);
        std::uint64_t written = 0;
        int error = 0;
        if (!write_all(receipt.get(), contents.data(), contents.size(), written, error))
            throw system_error("cannot write evidence receipt", directory.child_path(partial_name),
                               error);
        if (::fsync(receipt.get()) != 0)
            throw system_error("cannot fsync evidence receipt", directory.child_path(partial_name),
                               errno);
        close_checked(receipt, directory.child_path(partial_name));
        if (::linkat(directory.fd(), partial_name.c_str(), directory.fd(), receipt_name.c_str(),
                     0) != 0)
            throw system_error("cannot publish no-clobber evidence receipt",
                               directory.child_path(receipt_name), errno);
        if (::fsync(directory.fd()) != 0)
            throw system_error("cannot fsync published evidence receipt directory",
                               directory.path(), errno);
        if (::unlinkat(directory.fd(), partial_name.c_str(), 0) != 0)
            throw system_error("cannot remove evidence receipt partial link",
                               directory.child_path(partial_name), errno);
        if (::fsync(directory.fd()) != 0)
            throw system_error("cannot fsync cleaned evidence receipt directory", directory.path(),
                               errno);
    }

}

// Writes a small file with time and memory numbers of a run.
namespace bfcore
{
    namespace
    {

        constexpr std::string_view kSchema = "bubblefinder-benchmark-sidecar/1.0.0";

        std::uint64_t monotonic_ns()
        {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch())
                    .count());
        }

        std::string json_string(std::string_view value)
        {
            std::ostringstream output;
            output << '"';
            for (const unsigned char character : value)
            {
                switch (character)
                {
                case '"':
                    output << "\\\"";
                    break;
                case '\\':
                    output << "\\\\";
                    break;
                case '\b':
                    output << "\\b";
                    break;
                case '\f':
                    output << "\\f";
                    break;
                case '\n':
                    output << "\\n";
                    break;
                case '\r':
                    output << "\\r";
                    break;
                case '\t':
                    output << "\\t";
                    break;
                default:
                    if (character < 0x20U)
                    {
                        output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                               << static_cast<unsigned int>(character) << std::dec;
                    }
                    else
                    {
                        output << static_cast<char>(character);
                    }
                }
            }
            output << '"';
            return output.str();
        }

        std::uint64_t current_rss_bytes()
        {
            std::ifstream statm("/proc/self/statm");
            std::uint64_t pages = 0;
            std::uint64_t resident = 0;
            if (!(statm >> pages >> resident))
            {
                return 0;
            }
            const long page_size = ::sysconf(_SC_PAGESIZE);
            return page_size > 0 ? resident * static_cast<std::uint64_t>(page_size) : 0;
        }

        std::uint64_t peak_rss_bytes()
        {
            struct rusage usage
            {
            };
            if (::getrusage(RUSAGE_SELF, &usage) != 0)
            {
                return 0;
            }
#if defined(__APPLE__)
            return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
            return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024U;
#endif
        }

    }

    struct BenchmarkSidecar::State
    {
        explicit State(const std::filesystem::path &path)
            : stream(path, std::ios::out | std::ios::trunc)
        {
            if (!stream)
            {
                throw std::runtime_error("cannot create benchmark sidecar: " + path.string());
            }
        }

        void emit_locked(std::string_view fields)
        {
            stream << "{\"schema\":" << json_string(kSchema) << ",\"sequence\":" << sequence++
                   << fields << ",\"monotonic_ns\":" << monotonic_ns()
                   << ",\"rss_bytes\":" << current_rss_bytes()
                   << ",\"peak_rss_bytes\":" << peak_rss_bytes() << "}\n";
            stream.flush();
            if (!stream)
            {
                failed = true;
                throw std::runtime_error("benchmark sidecar write/flush failed");
            }
        }

        std::ofstream stream;
        std::mutex mutex;
        std::uint64_t sequence = 0;
        bool finished = false;
        bool failed = false;
    };

    BenchmarkSidecar::BenchmarkSidecar(const std::filesystem::path &path, const BenchmarkRun &run)
        : state_(std::make_shared<State>(path))
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->emit_locked(",\"event\":\"run_start\",\"run_id\":" + json_string(run.run_id) +
                            ",\"command\":" + json_string(run.command) +
                            ",\"input_mode\":" + json_string(run.input_mode));
    }

    BenchmarkSidecar::BenchmarkSidecar(BenchmarkSidecar &&) noexcept = default;
    BenchmarkSidecar &BenchmarkSidecar::operator=(BenchmarkSidecar &&) noexcept = default;
    BenchmarkSidecar::~BenchmarkSidecar() = default;

    BenchmarkSidecar::Phase BenchmarkSidecar::begin_phase(std::string phase)
    {
        if (!state_)
        {
            throw std::logic_error("benchmark sidecar is not initialized");
        }
        const auto started = monotonic_ns();
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (state_->finished)
            {
                throw std::logic_error("benchmark sidecar is already finalized");
            }
            state_->emit_locked(",\"event\":\"phase_start\",\"phase\":" + json_string(phase));
        }
        return Phase(state_, std::move(phase), started);
    }

    void BenchmarkSidecar::counter(std::string_view name, std::uint64_t value,
                                   std::string_view unit)
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->finished)
        {
            throw std::logic_error("benchmark sidecar is already finalized");
        }
        state_->emit_locked(",\"event\":\"counter\",\"name\":" + json_string(name) + ",\"value\":" +
                            std::to_string(value) + ",\"unit\":" + json_string(unit));
    }

    void BenchmarkSidecar::unavailable(std::string_view name, std::string_view reason)
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->finished)
        {
            throw std::logic_error("benchmark sidecar is already finalized");
        }
        state_->emit_locked(",\"event\":\"unavailable\",\"name\":" + json_string(name) +
                            ",\"reason\":" + json_string(reason));
    }

    void BenchmarkSidecar::finish(std::string_view status)
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->finished)
        {
            throw std::logic_error("benchmark sidecar finalized more than once");
        }
        state_->emit_locked(",\"event\":\"run_end\",\"status\":" + json_string(status));
        state_->finished = true;
    }

    BenchmarkSidecar::Phase::Phase(std::shared_ptr<State> state, std::string phase,
                                   std::uint64_t started_ns)
        : state_(std::move(state)), phase_(std::move(phase)), started_ns_(started_ns),
          finished_(false)
    {
    }

    BenchmarkSidecar::Phase::Phase(Phase &&other) noexcept
        : state_(std::move(other.state_)), phase_(std::move(other.phase_)),
          started_ns_(other.started_ns_), finished_(other.finished_)
    {
        other.finished_ = true;
    }

    BenchmarkSidecar::Phase &BenchmarkSidecar::Phase::operator=(Phase &&other) noexcept
    {
        if (this != &other)
        {
            state_ = std::move(other.state_);
            phase_ = std::move(other.phase_);
            started_ns_ = other.started_ns_;
            finished_ = other.finished_;
            other.finished_ = true;
        }
        return *this;
    }

    BenchmarkSidecar::Phase::~Phase()
    {
        if (!finished_ && state_)
        {
            try
            {
                const auto elapsed = monotonic_ns() - started_ns_;
                std::lock_guard<std::mutex> lock(state_->mutex);
                if (!state_->finished && !state_->failed)
                {
                    state_->emit_locked(
                        ",\"event\":\"phase_end\",\"phase\":" + json_string(phase_) +
                        ",\"status\":\"abandoned\",\"elapsed_ns\":" + std::to_string(elapsed));
                }
            }
            catch (...)
            {
            }
        }
    }

    void BenchmarkSidecar::Phase::finish(std::string_view status)
    {
        if (finished_)
        {
            throw std::logic_error("benchmark phase finalized more than once");
        }
        const auto elapsed = monotonic_ns() - started_ns_;
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->finished)
        {
            throw std::logic_error("run finalized before benchmark phase");
        }
        state_->emit_locked(",\"event\":\"phase_end\",\"phase\":" + json_string(phase_) +
                            ",\"status\":" + json_string(status) +
                            ",\"elapsed_ns\":" + std::to_string(elapsed));
        finished_ = true;
    }

}

// Collects graph and block sizes, timings and hashes during a stats run and writes them to a JSON report.
namespace bfcore::native_metrics
{
    namespace
    {

        using Clock = std::chrono::steady_clock;

        struct StreamingSourceCertificateReceipt
        {
            std::string logical_sha256;
            std::uint64_t logical_bytes = 0;
            std::uint64_t logical_records = 0;
            std::uint64_t unitig_records = 0;
            std::uint64_t physical_edge_records = 0;
            std::uint64_t path_records = 0;
        };

        constexpr std::size_t kPairDigestBytes = 32u;
#ifndef BF_METRICS_PAIR_SORT_CHUNK_BYTES
#define BF_METRICS_PAIR_SORT_CHUNK_BYTES (64u * 1024u * 1024u)
#endif
        constexpr std::uint64_t kPairSortChunkBytes = BF_METRICS_PAIR_SORT_CHUNK_BYTES;
        static_assert(
            kPairSortChunkBytes >= kPairDigestBytes && kPairSortChunkBytes % kPairDigestBytes == 0,
            "compression-statistics pair sort chunk must contain complete 32-byte records");
        constexpr std::size_t kPairSortChunkRecords =
            static_cast<std::size_t>(kPairSortChunkBytes / kPairDigestBytes);
        constexpr std::string_view kPairEntryDomain = "bubblefinder-metrics-pair-entry/1\n";
        constexpr std::string_view kPairMultisetDomain = "bubblefinder-metrics-pair-multiset/1\n";
        constexpr std::string_view kSourceLogicalDomain =
            "bubblefinder-metrics-unitig-source/3.0.0\n";
        constexpr std::string_view kSourceCertificateVersion = "streaming-source-certificate/1.0.0";
        constexpr std::string_view kSourceCertificateBindingDomain =
            "bubblefinder-metrics-streaming-source-certificate/1\n";

        using PairDigest = std::array<unsigned char, kPairDigestBytes>;

        void update_u64_le(Sha256 &digest, std::uint64_t value)
        {
            std::array<char, 8> bytes{};
            for (std::size_t index = 0; index != bytes.size(); ++index)
            {
                bytes[index] = static_cast<char>((value >> (index * 8u)) & 0xffu);
            }
            digest.update(std::string_view(bytes.data(), bytes.size()));
        }

        unsigned hex_value(char value)
        {
            if (value >= '0' && value <= '9')
                return static_cast<unsigned>(value - '0');
            if (value >= 'a' && value <= 'f')
                return static_cast<unsigned>(value - 'a' + 10);
            if (value >= 'A' && value <= 'F')
                return static_cast<unsigned>(value - 'A' + 10);
            throw std::runtime_error(
                "compression-statistics pair digest contained non-hexadecimal output");
        }

        PairDigest hex_digest(std::string_view hexadecimal)
        {
            if (hexadecimal.size() != kPairDigestBytes * 2u)
            {
                throw std::runtime_error("compression-statistics pair digest was not SHA-256");
            }
            PairDigest result{};
            for (std::size_t index = 0; index != result.size(); ++index)
            {
                result[index] =
                    static_cast<unsigned char>((hex_value(hexadecimal[index * 2u]) << 4u) |
                                               hex_value(hexadecimal[index * 2u + 1u]));
            }
            return result;
        }

        PairDigest pair_entry_digest(std::string_view first, std::string_view second)
        {
            Sha256 digest;
            digest.update(kPairEntryDomain);
            update_u64_le(digest, static_cast<std::uint64_t>(first.size()));
            digest.update(first);
            update_u64_le(digest, static_cast<std::uint64_t>(second.size()));
            digest.update(second);
            return hex_digest(digest.finish_hex());
        }

        void write_all(int fd, std::string_view bytes, const char *what)
        {
            const char *data = bytes.data();
            std::size_t remaining = bytes.size();
            while (remaining != 0)
            {
                const ssize_t written = ::write(fd, data, remaining);
                if (written < 0)
                {
                    if (errno == EINTR)
                        continue;
                    throw std::runtime_error(std::string(what) + ": " + std::strerror(errno));
                }
                if (written == 0)
                    throw std::runtime_error(std::string(what) + ": short write");
                data += written;
                remaining -= static_cast<std::size_t>(written);
            }
        }

        void fsync_parent(const std::string &path)
        {
            const auto slash = path.find_last_of('/');
            const std::string directory = slash == std::string::npos ? "." : path.substr(0, slash);
            const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (fd < 0)
                throw std::runtime_error("cannot open compression-statistics output directory: " +
                                         directory);
            const int result = ::fsync(fd);
            const int saved = errno;
            ::close(fd);
            if (result != 0)
            {
                throw std::runtime_error("cannot fsync compression-statistics output directory: " +
                                         std::string(std::strerror(saved)));
            }
        }

        bool is_canonical_sha256(std::string_view value)
        {
            if (value.size() != 64u)
                return false;
            return std::all_of(
                value.begin(), value.end(), [](char value)
                { return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f'); });
        }

        class StreamingSourceCertificate
        {
          public:
            StreamingSourceCertificate() { append_bytes(kSourceLogicalDomain); }

            void append(std::string_view record)
            {
                if (record.empty())
                {
                    throw std::invalid_argument("compression-statistics source record is empty");
                }
                begin_record(record.front(), static_cast<std::uint64_t>(record.size()));
                append_record_bytes(record);
                finish_record();
            }

            void begin_record(char category_code, std::uint64_t length)
            {
                if (finished_)
                {
                    throw std::logic_error(
                        "compression-statistics streaming source certificate is finalized");
                }
                if (record_open_)
                {
                    throw std::logic_error("compression-statistics source record was nested");
                }
                if (length == 0u)
                {
                    throw std::invalid_argument("compression-statistics source record is empty");
                }
                std::uint64_t *category = nullptr;
                switch (category_code)
                {
                case 'U':
                    category = &unitig_records_;
                    break;
                case 'E':
                    category = &physical_edge_records_;
                    break;
                case 'P':
                    category = &path_records_;
                    break;
                default:
                    throw std::invalid_argument(
                        "compression-statistics source record has an unknown category");
                }
                increment(records_, "record count");
                increment(*category, "category count");
                std::array<char, 8> frame{};
                for (unsigned i = 0; i != 8; ++i)
                {
                    frame[7u - i] = static_cast<char>((length >> (i * 8u)) & 0xffu);
                }
                append_bytes(std::string_view(frame.data(), frame.size()));
                record_open_ = true;
                record_category_ = category_code;
                record_started_ = false;
                record_remaining_ = length;
            }

            void append_record_bytes(std::string_view bytes)
            {
                if (!record_open_)
                {
                    throw std::logic_error(
                        "compression-statistics source bytes arrived outside a record");
                }
                if (bytes.size() > record_remaining_)
                {
                    throw std::length_error(
                        "compression-statistics source record exceeded its declared length");
                }
                if (!bytes.empty() && !record_started_)
                {
                    if (bytes.front() != record_category_)
                    {
                        throw std::invalid_argument(
                            "compression-statistics streamed source record category does not match its bytes");
                    }
                    record_started_ = true;
                }
                append_bytes(bytes);
                record_remaining_ -= static_cast<std::uint64_t>(bytes.size());
            }

            void finish_record()
            {
                if (!record_open_)
                {
                    throw std::logic_error(
                        "compression-statistics source record was finalized without a begin");
                }
                if (record_remaining_ != 0u)
                {
                    throw std::length_error(
                        "compression-statistics source record was shorter than its declared length");
                }
                if (!record_started_)
                {
                    throw std::length_error(
                        "compression-statistics source record contained no bytes");
                }
                record_open_ = false;
                record_category_ = 0;
                record_started_ = false;
            }

            StreamingSourceCertificateReceipt finish()
            {
                if (finished_)
                    return receipt_;
                if (record_open_)
                {
                    throw std::logic_error(
                        "compression-statistics source certificate has an incomplete record");
                }
                finished_ = true;
                receipt_ = {digest_.finish_hex(),   bytes_,       records_, unitig_records_,
                            physical_edge_records_, path_records_};
                return receipt_;
            }

            std::uint64_t records() const noexcept { return records_; }
            std::uint64_t unitig_records() const noexcept { return unitig_records_; }
            std::uint64_t physical_edge_records() const noexcept { return physical_edge_records_; }
            std::uint64_t path_records() const noexcept { return path_records_; }
            bool record_open() const noexcept { return record_open_; }

          private:
            static void increment(std::uint64_t &target, const char *what)
            {
                if (target == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error(
                        std::string("compression-statistics source certificate ") + what +
                        " overflow");
                }
                ++target;
            }

            void append_bytes(std::string_view bytes)
            {
                if (bytes.size() > std::numeric_limits<std::uint64_t>::max() - bytes_)
                {
                    throw std::overflow_error(
                        "compression-statistics source certificate size overflow");
                }
                digest_.update(bytes);
                bytes_ += static_cast<std::uint64_t>(bytes.size());
            }

            Sha256 digest_;
            std::uint64_t bytes_ = 0;
            std::uint64_t records_ = 0;
            std::uint64_t unitig_records_ = 0;
            std::uint64_t physical_edge_records_ = 0;
            std::uint64_t path_records_ = 0;
            std::uint64_t record_remaining_ = 0;
            char record_category_ = 0;
            bool record_started_ = false;
            bool record_open_ = false;
            bool finished_ = false;
            StreamingSourceCertificateReceipt receipt_;
        };

        std::string source_certificate_sha256(const StreamingSourceCertificateReceipt &source,
                                              std::string_view input_sha256,
                                              std::string_view binary_sha256)
        {
            Sha256 digest;
            digest.update(kSourceCertificateBindingDomain);
            digest.update_framed(kSourceCertificateVersion);
            digest.update_framed(kSourceLogicalDomain);
            digest.update_framed(source.logical_sha256);
            digest.update_u64_be(source.logical_bytes);
            digest.update_u64_be(source.logical_records);
            digest.update_u64_be(source.unitig_records);
            digest.update_u64_be(source.physical_edge_records);
            digest.update_u64_be(source.path_records);
            digest.update_framed(input_sha256);
            digest.update_framed(binary_sha256);
            return digest.finish_hex();
        }

        struct PairMultisetSpoolReceipt
        {
            std::string path;
            std::string collection_sha256;
            std::string spool_sha256;
            std::uint64_t bytes = 0;
            std::uint64_t records = 0;
            std::uint64_t sort_run_count = 0;
        };

        void require_absent(const std::string &path, const char *what)
        {
            struct stat metadata
            {
            };
            if (::lstat(path.c_str(), &metadata) == 0)
            {
                throw std::runtime_error(std::string("stale compression-statistics ") + what +
                                         ": " + path);
            }
            if (errno != ENOENT)
            {
                throw std::runtime_error(std::string("cannot inspect compression-statistics ") +
                                         what + ": " + path + ": " + std::strerror(errno));
            }
        }

        void publish_noreplace(const std::string &temporary, const std::string &target,
                               const char *what)
        {
            if (bfcore::publish_regular_file_noreplace(temporary.c_str(), target.c_str()) != 0)
            {
                throw std::runtime_error(std::string("cannot publish compression-statistics ") +
                                         what + " without replacement: " + target + ": " +
                                         std::strerror(errno));
            }
        }

        class PairMultisetSpool
        {
          public:
            explicit PairMultisetSpool(const std::string &sidecar)
                : target_(sidecar + ".scientific_pair_multiset.spool"),
                  temporary_(target_ + ".tmp." + std::to_string(::getpid()))
            {
                require_absent(target_, "pair multiset spool");
                fd_ = ::open(temporary_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                if (fd_ < 0)
                {
                    throw std::runtime_error(
                        "cannot create compression-statistics pair multiset spool: " + temporary_ +
                        ": " + std::strerror(errno));
                }
            }

            ~PairMultisetSpool()
            {
                if (fd_ >= 0)
                    ::close(fd_);
                if (!published_)
                    ::unlink(temporary_.c_str());
                remove_runs();
            }

            void append(std::string_view first, std::string_view second)
            {
                if (finished_)
                    throw std::logic_error("compression-statistics pair multiset spool is closed");
                if (records_ == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error(
                        "compression-statistics pair multiset record count overflow");
                }
                const PairDigest digest = pair_entry_digest(first, second);
                const std::string_view raw(reinterpret_cast<const char *>(digest.data()),
                                           digest.size());
                write_all(fd_, raw, "cannot write compression-statistics pair multiset spool");
                spool_digest_.update(raw);
                ++records_;
            }

            PairMultisetSpoolReceipt finish(std::uint64_t expected_records)
            {
                if (finished_)
                    throw std::logic_error(
                        "compression-statistics pair multiset spool was finalized twice");
                if (records_ != expected_records)
                {
                    throw std::logic_error(
                        "compression-statistics pair multiset spool count mismatch");
                }
                if (::fsync(fd_) != 0)
                {
                    throw std::runtime_error(
                        "cannot fsync compression-statistics pair multiset spool");
                }
                if (::close(fd_) != 0)
                {
                    fd_ = -1;
                    throw std::runtime_error(
                        "cannot close compression-statistics pair multiset spool");
                }
                fd_ = -1;

                const std::string collection_digest = sorted_digest();
                const std::string spool_digest = spool_digest_.finish_hex();
                publish_noreplace(temporary_, target_, "pair multiset spool");
                fsync_parent(target_);
                published_ = true;
                finished_ = true;
                const std::uint64_t sort_run_count = static_cast<std::uint64_t>(run_paths_.size());
                remove_runs();
                receipt_ = {target_,      collection_digest,
                            spool_digest, records_ * static_cast<std::uint64_t>(kPairDigestBytes),
                            records_,     sort_run_count};
                return receipt_;
            }

          private:
            struct RunReader
            {
                std::ifstream input;
                PairDigest current{};
                bool has_current = false;
            };

            struct HeapNode
            {
                PairDigest digest{};
                std::size_t run = 0;
            };

            struct HeapGreater
            {
                bool operator()(const HeapNode &left, const HeapNode &right) const
                {
                    if (left.digest != right.digest)
                        return right.digest < left.digest;
                    return left.run > right.run;
                }
            };

            static bool read_digest(std::ifstream &input, PairDigest &digest)
            {
                input.read(reinterpret_cast<char *>(digest.data()),
                           static_cast<std::streamsize>(digest.size()));
                const std::streamsize count = input.gcount();
                if (count == 0)
                {
                    if (input.eof())
                        return false;
                    throw std::runtime_error(
                        "cannot read compression-statistics pair multiset spool");
                }
                if (count != static_cast<std::streamsize>(digest.size()))
                {
                    throw std::runtime_error(
                        "truncated compression-statistics pair multiset digest spool");
                }
                return true;
            }

            std::string write_run(const std::vector<PairDigest> &values, std::size_t index)
            {
                const std::string path = temporary_ + ".run." + std::to_string(index);
                require_absent(path, "pair multiset sort run");
                const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                if (fd < 0)
                {
                    throw std::runtime_error(
                        "cannot create compression-statistics pair multiset sort run: " + path +
                        ": " + std::strerror(errno));
                }
                try
                {
                    for (const PairDigest &value : values)
                    {
                        write_all(fd,
                                  std::string_view(reinterpret_cast<const char *>(value.data()),
                                                   value.size()),
                                  "cannot write compression-statistics pair multiset sort run");
                    }
                    if (::fsync(fd) != 0)
                    {
                        throw std::runtime_error(
                            "cannot fsync compression-statistics pair multiset sort run");
                    }
                    if (::close(fd) != 0)
                    {
                        throw std::runtime_error(
                            "cannot close compression-statistics pair multiset sort run");
                    }
                }
                catch (...)
                {
                    ::close(fd);
                    ::unlink(path.c_str());
                    throw;
                }
                run_paths_.push_back(path);
                return path;
            }

            void make_sorted_runs()
            {
                std::ifstream input(temporary_, std::ios::in | std::ios::binary);
                if (!input)
                {
                    throw std::runtime_error(
                        "cannot open compression-statistics pair multiset spool for sorting");
                }
                std::vector<PairDigest> chunk;
                chunk.reserve(kPairSortChunkRecords);
                std::uint64_t read_records = 0;
                std::size_t run_index = 0;
                for (;;)
                {
                    chunk.clear();
                    while (chunk.size() < kPairSortChunkRecords)
                    {
                        PairDigest digest{};
                        if (!read_digest(input, digest))
                            break;
                        chunk.push_back(digest);
                        if (read_records == std::numeric_limits<std::uint64_t>::max())
                        {
                            throw std::overflow_error(
                                "compression-statistics pair multiset spool count overflow");
                        }
                        ++read_records;
                    }
                    if (chunk.empty())
                        break;
                    std::sort(chunk.begin(), chunk.end());
                    write_run(chunk, run_index++);
                }
                if (read_records != records_)
                {
                    throw std::runtime_error(
                        "compression-statistics pair multiset spool record count changed");
                }
            }

            std::string sorted_digest()
            {
                make_sorted_runs();
                std::vector<RunReader> readers;
                readers.reserve(run_paths_.size());
                std::priority_queue<HeapNode, std::vector<HeapNode>, HeapGreater> heap;
                for (std::size_t index = 0; index != run_paths_.size(); ++index)
                {
                    readers.emplace_back();
                    readers.back().input.open(run_paths_[index], std::ios::in | std::ios::binary);
                    if (!readers.back().input ||
                        !read_digest(readers.back().input, readers.back().current))
                    {
                        throw std::runtime_error(
                            "compression-statistics pair multiset sort run was empty or unreadable");
                    }
                    readers.back().has_current = true;
                    heap.push({readers.back().current, index});
                }

                Sha256 digest;
                digest.update(kPairMultisetDomain);
                update_u64_le(digest, records_);
                std::uint64_t merged_records = 0;
                while (!heap.empty())
                {
                    const HeapNode next = heap.top();
                    heap.pop();
                    digest.update(std::string_view(
                        reinterpret_cast<const char *>(next.digest.data()), next.digest.size()));
                    if (merged_records == std::numeric_limits<std::uint64_t>::max())
                    {
                        throw std::overflow_error(
                            "compression-statistics pair multiset merge count overflow");
                    }
                    ++merged_records;

                    RunReader &reader = readers[next.run];
                    if (read_digest(reader.input, reader.current))
                    {
                        heap.push({reader.current, next.run});
                    }
                }
                if (merged_records != records_)
                {
                    throw std::runtime_error(
                        "compression-statistics pair multiset merge count mismatch");
                }
                return digest.finish_hex();
            }

            void remove_runs() noexcept
            {
                for (const std::string &path : run_paths_)
                    ::unlink(path.c_str());
                run_paths_.clear();
            }

            int fd_ = -1;
            std::string target_;
            std::string temporary_;
            std::vector<std::string> run_paths_;
            Sha256 spool_digest_;
            std::uint64_t records_ = 0;
            bool published_ = false;
            bool finished_ = false;
            PairMultisetSpoolReceipt receipt_;
        };

        class EdgeCountsWriter
        {
          public:
            explicit EdgeCountsWriter(const std::string &path)
                : path_(path), temporary_(path + ".tmp." + std::to_string(::getpid()))
            {
                fd_ = ::open(temporary_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
                if (fd_ < 0)
                    throw std::runtime_error("stats compression: cannot create edge-count output");
                buffer_ = "block_observation_id\treduced_edge_id\toriginal_edges\n";
            }
            ~EdgeCountsWriter()
            {
                if (fd_ >= 0)
                    ::close(fd_);
                if (!temporary_.empty())
                    ::unlink(temporary_.c_str());
            }
            void append(std::uint64_t block, std::uint64_t edge, std::uint64_t count)
            {
                buffer_ += std::to_string(block) + '\t' + std::to_string(edge) + '\t' +
                           std::to_string(count) + '\n';
                if (buffer_.size() >= 65536)
                    flush();
            }
            void publish()
            {
                flush();
                if (::fsync(fd_) != 0)
                    throw std::runtime_error("stats compression: cannot sync edge counts");
                const int fd = fd_;
                fd_ = -1;
                if (::close(fd) != 0 || ::link(temporary_.c_str(), path_.c_str()) != 0)
                    throw std::runtime_error("stats compression: cannot publish edge counts");
                ::unlink(temporary_.c_str());
                temporary_.clear();
                fsync_parent(path_);
            }

          private:
            void flush()
            {
                write_all(fd_, buffer_, "stats compression: cannot write edge counts");
                buffer_.clear();
            }
            int fd_ = -1;
            std::string path_, temporary_, buffer_;
        };

        struct State
        {
            bool active = false;
            bool raw_finished = false;
            bool solve_started = false;
            bool solve_finished = false;
            bool output_started = false;
            bool output_finished = false;
            bool clique_output = false;
            std::uint64_t clique_endpoint_occurrences = 0;
            std::string mode;
            std::string sidecar;
            std::string input_sha256;
            std::string binary_sha256;
            std::unique_ptr<StreamingSourceCertificate> source_certificate;
            RawTopologySummary raw;
            Clock::time_point solve_t0;
            Clock::time_point output_t0;
            std::uint64_t solve_ns = 0;
            std::uint64_t certificate_ns = 0;
            std::uint64_t eligible_blocks = 0;
            std::uint64_t block_input_nodes = 0;
            std::uint64_t block_input_edges = 0;
            std::uint64_t spqr_edges = 0;
            std::uint64_t largest_block_nodes = 0;
            std::uint64_t largest_block_edges = 0;
            std::uint64_t core_nodes = 0;
            std::uint64_t core_edges = 0;
            std::uint64_t macro_count = 0;
            std::uint64_t series_reductions = 0;
            std::uint64_t parallel_reductions = 0;
            bool collect_reduced_edge_counts = false;
            std::map<std::uint64_t, std::uint64_t> edge_histogram;
            std::uint64_t represented_edges = 0, counted_core_edges = 0;
            std::unique_ptr<EdgeCountsWriter> edge_writer;
            std::unique_ptr<Sha256> pair_digest;
            std::unique_ptr<PairMultisetSpool> pair_multiset;
            std::uint64_t pair_count = 0;
            std::string pair_ordered_sha256;
            std::string pair_multiset_sha256;
            PairMultisetSpoolReceipt pair_multiset_spool;
        };

        State state;
        std::mutex state_mutex;
        std::atomic<bool> stats_enabled{false};

        struct QueryBlocks
        {
            bool requested = false;
            bool graph_ready = false;
            bool solve_finished = false;
            std::string mode;
            std::uint64_t graph_vertices = 0, graph_edges = 0;
            std::uint64_t backend_started = 0, backend_finished = 0, backend_ns = 0;
            std::uint64_t compression_ns = 0, spqr_ns = 0;
            std::uint64_t compression_calls = 0, spqr_phases = 0, spqr_kernel_calls = 0;
            std::uint64_t blocks = 0, off_blocks = 0, on_blocks = 0;
            std::uint64_t pre_vertices = 0, pre_edges = 0, post_vertices = 0, post_edges = 0;
            std::uint64_t largest_pre_vertices = 0, largest_pre_edges = 0;
            std::uint64_t largest_post_vertices = 0, largest_post_edges = 0;
            std::uint64_t macros = 0, series = 0, parallel = 0;
        };
        QueryBlocks query_blocks;
        std::atomic<bool> query_blocks_enabled{false};

        void add(std::uint64_t &target, std::uint64_t value, const char *label)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - target)
            {
                throw std::overflow_error(std::string("compression-statistics counter overflow: ") +
                                          label);
            }
            target += value;
        }

        // Cache only the edge count sums per reduced edge, and never expand paths or the graph
        struct StatsMacroColumns
        {
            const SpCompressNativeMacroView &view;

            static SpCompressChildRef unpack(std::uint32_t child) noexcept
            {
                return static_cast<SpCompressChildRef>(child & UINT32_C(0x7fffffff)) |
                       ((child & UINT32_C(0x80000000)) ? SP_COMPRESS_TAG_BIT : 0);
            }

            SpCompressNode node(std::uint64_t i) const
            {
                if (!view.packed)
                    return view.tree.macros_ptr[i];
                const auto &n = view.packed_macros[i];
                return {n.kind, {0, 0, 0}, n.left, n.right, n.children_offset, n.children_count};
            }

            SpCompressChildRef child(std::uint64_t i) const
            {
                return view.packed ? sp_compress_unpack_native_child(
                                         view.packed_children[i],
                                         sp_compress_native_child_macro_bits(&view), i)
                                   : view.tree.children_ptr[i];
            }

            SpCompressChildRef core_child(std::uint64_t i) const
            {
                return view.packed ? sp_compress_unpack_native_child(
                                         view.packed_core_edges[i].child,
                                         sp_compress_native_core_macro_bits(&view), i)
                                   : view.tree.core_edges_ptr[i].child;
            }
        };

        template <class Tree, class Columns>
        void collect_edge_counts_columns(const BlockMetrics &metrics, std::uint64_t core_edges,
                                         const Tree *tree, const Columns &columns)
        {
            if (!state.collect_reduced_edge_counts)
                return;
            const auto emit = [&](std::uint64_t edge, std::uint64_t count)
            {
                if (count == 0)
                    throw std::logic_error("stats compression: empty reduced edge");
                add(state.edge_histogram[count], 1, "edge histogram");
                add(state.represented_edges, count, "represented input edges");
                add(state.counted_core_edges, 1, "observed core edges");
                if (state.edge_writer)
                    state.edge_writer->append(state.eligible_blocks - 1, edge, count);
            };
            std::vector<std::uint64_t> weights(tree->macros_len, 0);
            std::vector<std::uint8_t> visiting(tree->macros_len, 0);
            struct Frame
            {
                std::uint64_t node, next, sum;
            };
            std::vector<Frame> stack;
            const auto real_weight = [&](SpCompressChildRef ref) -> std::uint64_t
            {
                if ((ref & SP_COMPRESS_PAYLOAD_MASK) >= metrics.input_edges)
                    throw std::logic_error("stats compression: input edge outside block");
                return 1;
            };
            const auto push = [&](std::uint64_t id)
            {
                if (id >= tree->macros_len || visiting[id])
                    throw std::logic_error("stats compression: invalid/cyclic macro reference");
                const auto node = columns.node(id);
                if ((node.kind != 1 && node.kind != 2) || !node.children_count ||
                    node.children_offset > tree->children_len ||
                    node.children_count > tree->children_len - node.children_offset)
                    throw std::logic_error("stats compression: invalid macro children");
                visiting[id] = 1;
                stack.push_back({id, 0, 0});
            };
            std::uint64_t block_sum = 0;
            for (std::uint64_t edge = 0; edge < core_edges; ++edge)
            {
                const auto root = columns.core_child(edge);
                std::uint64_t weight = 1;
                if (!SP_COMPRESS_CHILD_IS_MACRO(root))
                    weight = real_weight(root);
                else
                {
                    const auto id = SP_COMPRESS_CHILD_AS_MACRO(root);
                    if (id >= weights.size())
                        throw std::logic_error("stats compression: invalid root macro");
                    if (!weights[id])
                        push(id);
                    while (!stack.empty())
                    {
                        auto &frame = stack.back();
                        const auto node = columns.node(frame.node);
                        if (frame.next == node.children_count)
                        {
                            weights[frame.node] = frame.sum;
                            visiting[frame.node] = 0;
                            stack.pop_back();
                            continue;
                        }
                        const auto child = columns.child(node.children_offset + frame.next);
                        std::uint64_t child_weight;
                        if (SP_COMPRESS_CHILD_IS_MACRO(child))
                        {
                            const auto child_id = SP_COMPRESS_CHILD_AS_MACRO(child);
                            if (child_id >= weights.size())
                                throw std::logic_error("stats compression: invalid child macro");
                            if (!weights[child_id])
                            {
                                push(child_id);
                                continue;
                            }
                            child_weight = weights[child_id];
                        }
                        else
                            child_weight = real_weight(child);
                        add(frame.sum, child_weight, "macro edge weight");
                        ++frame.next;
                    }
                    weight = weights[id];
                }
                add(block_sum, weight, "block represented edges");
                emit(edge, weight);
            }
            if (block_sum != metrics.input_edges)
                throw std::logic_error(
                    "stats compression: represented edges differ from block input edges");
        }

        void collect_edge_counts(const BlockMetrics &metrics, std::uint64_t core_edges,
                                 const SpCompressNativeMacroView *native)
        {
            if (!state.collect_reduced_edge_counts)
                return;
            if (!native)
            {
                if (core_edges != metrics.input_edges)
                    throw std::logic_error(
                        "stats compression: compressed block snapshot is missing");
                if (core_edges)
                    add(state.edge_histogram[1], core_edges, "identity edge histogram");
                add(state.represented_edges, core_edges, "identity input edges");
                add(state.counted_core_edges, core_edges, "identity core edges");
                if (state.edge_writer)
                    for (std::uint64_t e = 0; e < core_edges; ++e)
                        state.edge_writer->append(state.eligible_blocks - 1, e, 1);
                return;
            }
            const auto &tree = native->tree;
            if (tree.core_edges_len != core_edges ||
                (core_edges && !(native->packed ? native->packed_core_edges != nullptr
                                                : tree.core_edges_ptr != nullptr)) ||
                (tree.macros_len && !(native->packed ? native->packed_macros != nullptr
                                                     : tree.macros_ptr != nullptr)) ||
                (tree.children_len && !(native->packed ? native->packed_children != nullptr
                                                       : tree.children_ptr != nullptr)))
                throw std::logic_error("stats compression: invalid borrowed snapshot");
            collect_edge_counts_columns(metrics, core_edges, &tree, StatsMacroColumns{*native});
        }

        struct StatsWideMacroColumns
        {
            const SpCompressTreeView64 &tree;
            auto node(std::uint64_t i) const { return tree.macros_ptr[i]; }
            auto child(std::uint64_t i) const { return tree.children_ptr[i]; }
            auto core_child(std::uint64_t i) const { return tree.core_edges_ptr[i].child; }
        };

        void collect_edge_counts(const BlockMetrics &metrics, std::uint64_t core_edges,
                                 const SpCompressTreeView64 &tree)
        {
            if (!state.collect_reduced_edge_counts)
                return;
            if (tree.core_edges_len != core_edges ||
                tree.stats.input_nodes != metrics.input_nodes ||
                tree.stats.input_edges != metrics.input_edges ||
                (core_edges && !tree.core_edges_ptr) || (tree.macros_len && !tree.macros_ptr) ||
                (tree.children_len && !tree.children_ptr))
                throw std::logic_error("stats compression: invalid 64-bit-edge borrowed snapshot");
            collect_edge_counts_columns(metrics, core_edges, &tree, StatsWideMacroColumns{tree});
        }

        std::uint64_t elapsed(Clock::time_point start)
        {
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
        }

        std::string quote(std::string_view value)
        {
            std::string out = "\"";
            for (unsigned char c : value)
            {
                switch (c)
                {
                case '\"':
                    out += "\\\"";
                    break;
                case '\\':
                    out += "\\\\";
                    break;
                case '\n':
                    out += "\\n";
                    break;
                case '\r':
                    out += "\\r";
                    break;
                case '\t':
                    out += "\\t";
                    break;
                default:
                    if (c < 0x20u)
                    {
                        std::ostringstream escaped;
                        escaped << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                                << static_cast<unsigned>(c);
                        out += escaped.str();
                    }
                    else
                        out.push_back(static_cast<char>(c));
                }
            }
            out.push_back('\"');
            return out;
        }

        std::string number(double value)
        {
            std::ostringstream out;
            out << std::setprecision(17) << value;
            return out.str();
        }

        struct Distribution
        {
            bool available = false;
            std::uint64_t min = 0, median = 0, q1 = 0, q3 = 0, p95 = 0, p99 = 0, max = 0;
            double mean = 0.0;
        };

        std::uint64_t rank(const std::vector<std::uint64_t> &values, std::uint64_t numerator,
                           std::uint64_t denominator)
        {
            const std::uint64_t n = values.size();
            const std::uint64_t one_based = (n * numerator + denominator - 1u) / denominator;
            return values[static_cast<std::size_t>(std::max<std::uint64_t>(1u, one_based) - 1u)];
        }

        Distribution summarize(std::vector<std::uint64_t> values, bool complete = true)
        {
            Distribution result;
            if (!complete || values.empty())
                return result;
            std::sort(values.begin(), values.end());
            long double sum = 0;
            for (const auto value : values)
                sum += value;
            result.available = true;
            result.min = values.front();
            result.max = values.back();
            result.mean = static_cast<double>(sum / values.size());
            result.median = rank(values, 50, 100);
            result.q1 = rank(values, 25, 100);
            result.q3 = rank(values, 75, 100);
            result.p95 = rank(values, 95, 100);
            result.p99 = rank(values, 99, 100);
            return result;
        }

        void append_distribution(std::string &out, const char *name, const Distribution &d)
        {
            const auto u64 = [&](std::uint64_t value)
            { return d.available ? std::to_string(value) : "null"; };
            out += "\"" + std::string(name) + "_min\":" + u64(d.min) + ",";
            out += "\"" + std::string(name) + "_mean\":" + (d.available ? number(d.mean) : "null") +
                   ",";
            out += "\"" + std::string(name) + "_median\":" + u64(d.median) + ",";
            out += "\"" + std::string(name) + "_q1\":" + u64(d.q1) + ",";
            out += "\"" + std::string(name) + "_q3\":" + u64(d.q3) + ",";
            out += "\"" + std::string(name) + "_p95\":" + u64(d.p95) + ",";
            out += "\"" + std::string(name) + "_p99\":" + u64(d.p99) + ",";
            out += "\"" + std::string(name) + "_max\":" + u64(d.max) + ",";
        }

        void durable_publish(const std::string &path, std::string_view bytes)
        {
            const std::string temporary = path + ".tmp." + std::to_string(::getpid());
            const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (fd < 0)
                throw std::runtime_error("cannot create compression-statistics sidecar: " +
                                         temporary);
            try
            {
                write_all(fd, bytes, "cannot write compression-statistics sidecar");
                if (::fsync(fd) != 0)
                    throw std::runtime_error("cannot fsync compression-statistics sidecar");
                if (::close(fd) != 0)
                    throw std::runtime_error("cannot close compression-statistics sidecar");
                if (::link(temporary.c_str(), path.c_str()) != 0)
                {
                    throw std::runtime_error(
                        "cannot publish compression-statistics sidecar without replacement: " +
                        path);
                }
                if (::unlink(temporary.c_str()) != 0)
                {
                    throw std::runtime_error(
                        "cannot retire compression-statistics temporary sidecar");
                }
                fsync_parent(path);
            }
            catch (...)
            {
                ::close(fd);
                ::unlink(temporary.c_str());
                throw;
            }
        }

        void require_active()
        {
            if (!state.active)
                throw std::logic_error("compression-statistics recorder is not active");
        }

        void append_block(const BlockMetrics &metrics)
        {
            add(state.eligible_blocks, 1, "eligible_blocks");
            add(state.block_input_nodes, metrics.input_nodes, "block_input_nodes");
            add(state.block_input_edges, metrics.input_edges, "block_input_edges");
            add(state.spqr_edges, metrics.spqr_edges, "spqr_edges");
            state.largest_block_nodes =
                std::max(state.largest_block_nodes, metrics.largest_block_nodes == 0
                                                        ? metrics.input_nodes
                                                        : metrics.largest_block_nodes);
            state.largest_block_edges =
                std::max(state.largest_block_edges, metrics.largest_block_edges == 0
                                                        ? metrics.input_edges
                                                        : metrics.largest_block_edges);
        }

        // Caller holds state_mutex. Counts are per block, not per graph
        void append_query_block(const BlockMetrics &metrics, std::uint64_t nodes,
                                std::uint64_t edges, std::uint64_t macros, std::uint64_t series,
                                std::uint64_t parallel, bool compressed)
        {
            if (!query_blocks_enabled.load(std::memory_order_relaxed))
                return;
            auto &q = query_blocks;
            if (q.solve_finished || compressed != (q.mode == "on"))
                throw std::logic_error("stats compression: block mode/lifecycle mismatch");
            if (nodes > metrics.input_nodes || edges > metrics.input_edges)
                throw std::logic_error("stats compression: core exceeds its input block");
            add(q.blocks, 1, "query blocks");
            add(compressed ? q.on_blocks : q.off_blocks, 1, "query mode blocks");
            add(q.pre_vertices, metrics.input_nodes, "query pre vertices");
            add(q.pre_edges, metrics.input_edges, "query pre edges");
            add(q.post_vertices, nodes, "query post vertices");
            add(q.post_edges, edges, "query post edges");
            q.largest_pre_vertices = std::max(q.largest_pre_vertices, metrics.input_nodes);
            q.largest_pre_edges = std::max(q.largest_pre_edges, metrics.input_edges);
            q.largest_post_vertices = std::max(q.largest_post_vertices, nodes);
            q.largest_post_edges = std::max(q.largest_post_edges, edges);
            add(q.macros, macros, "query macro count");
            add(q.series, series, "query series reductions");
            add(q.parallel, parallel, "query parallel reductions");
        }

    }

    void prepare_query_blocks(std::string_view mode)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        if (query_blocks.requested || (mode != "on" && mode != "off"))
            throw std::logic_error("stats compression: invalid/nested collection");
        query_blocks = QueryBlocks{};
        query_blocks.requested = true;
        query_blocks.mode = std::string(mode);
    }

    void cancel_query_blocks() noexcept
    {
        query_blocks_enabled.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lock(state_mutex);
        query_blocks = QueryBlocks{};
    }

    bool query_blocks_active() noexcept
    {
        return query_blocks_enabled.load(std::memory_order_acquire);
    }

    void query_blocks_graph_ready(std::uint64_t vertices, std::uint64_t edges)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        if (!query_blocks.requested)
            return;
        if (query_blocks.graph_ready)
            throw std::logic_error("stats compression: duplicate graph preparation");
        query_blocks.graph_vertices = vertices;
        query_blocks.graph_edges = edges;
        query_blocks.graph_ready = true;
        query_blocks_enabled.store(true, std::memory_order_release);
    }

    void query_blocks_begin_backend()
    {
        if (!query_blocks_active())
            return;
        std::lock_guard<std::mutex> lock(state_mutex);
        add(query_blocks.backend_started, 1, "query backend started");
        if (sp_compress_observation_begin() == 0)
            throw std::logic_error("stats compression: nested Rust observation");
    }

    void query_blocks_finish_backend(std::uint64_t ns)
    {
        if (!query_blocks_active())
            return;
        SpCompressObservation phases{};
        if (sp_compress_observation_end(&phases) == 0)
            throw std::logic_error("stats compression: missing Rust observation");
        std::lock_guard<std::mutex> lock(state_mutex);
        const std::uint64_t expected_compression = query_blocks.mode == "on" ? 1 : 0;
        if (phases.compression_calls != expected_compression || phases.spqr_phases != 1 ||
            phases.spqr_kernel_calls > 1 ||
            (query_blocks.mode == "off" && phases.spqr_kernel_calls != 1))
            throw std::logic_error("stats compression: uncovered backend phase route");
        add(query_blocks.backend_finished, 1, "query backend finished");
        add(query_blocks.backend_ns, ns, "query backend elapsed ns");
        add(query_blocks.compression_ns, phases.compression_ns, "query compression ns");
        add(query_blocks.spqr_ns, phases.spqr_ns, "query SPQR ns");
        add(query_blocks.compression_calls, phases.compression_calls, "query compression calls");
        add(query_blocks.spqr_phases, phases.spqr_phases, "query SPQR phases");
        add(query_blocks.spqr_kernel_calls, phases.spqr_kernel_calls, "query SPQR kernel calls");
    }

    QueryBackendProbe::QueryBackendProbe() : active_(query_blocks_active())
    {
        if (!active_)
            return;
        query_blocks_begin_backend();
        start_ = Clock::now();
    }

    QueryBackendProbe::~QueryBackendProbe()
    {
        if (active_)
            sp_compress_observation_end(nullptr);
    }

    void QueryBackendProbe::finish()
    {
        if (!active_)
            return;
        const auto ns = elapsed(start_);
        active_ = false;
        query_blocks_finish_backend(ns);
    }

    void query_blocks_solve_finished()
    {
        if (!query_blocks_active())
            return;
        std::lock_guard<std::mutex> lock(state_mutex);
        auto &q = query_blocks;
        if (q.solve_finished || q.backend_started != q.backend_finished ||
            q.backend_finished != q.blocks)
            throw std::logic_error("stats compression: incomplete block collection");
        q.solve_finished = true;
    }

    std::string query_blocks_json()
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        const auto &q = query_blocks;
        if (!q.requested)
            return "null";
        if (!q.graph_ready || !q.solve_finished)
            return "{\"schema\":\"bubblefinder-query-compression/2\",\"available\":false,"
                   "\"reason\":\"route_not_instrumented_native_narrow_graph_required\"}";
        std::ostringstream out;
        out << std::setprecision(17)
            << "{\"schema\":\"bubblefinder-query-compression/2\",\"available\":true"
            << ",\"mode\":" << quote(q.mode) << ",\"graph_input_vertices\":" << q.graph_vertices
            << ",\"graph_input_edges\":" << q.graph_edges << ",\"pre_vertices\":" << q.pre_vertices
            << ",\"pre_edges\":" << q.pre_edges << ",\"post_vertices\":" << q.post_vertices
            << ",\"post_edges\":" << q.post_edges
            << ",\"contracted_vertices\":" << q.pre_vertices - q.post_vertices
            << ",\"removed_edges\":" << q.pre_edges - q.post_edges
            << ",\"largest_block_pre_vertices\":" << q.largest_pre_vertices
            << ",\"largest_block_pre_edges\":" << q.largest_pre_edges
            << ",\"largest_block_post_vertices\":" << q.largest_post_vertices
            << ",\"largest_block_post_edges\":" << q.largest_post_edges
            << ",\"macro_count\":" << q.macros << ",\"series_reductions\":" << q.series
            << ",\"parallel_reductions\":" << q.parallel
            << ",\"backend_invocations_started\":" << q.backend_started
            << ",\"backend_invocations_finished\":" << q.backend_finished
            << ",\"observed_blocks\":" << q.blocks << ",\"off_blocks\":" << q.off_blocks
            << ",\"on_blocks\":" << q.on_blocks
            << ",\"combined_backend_time_s\":" << static_cast<double>(q.backend_ns) / 1e9
            << ",\"compression_time_s\":" << static_cast<double>(q.compression_ns) / 1e9
            << ",\"spqr_time_s\":" << static_cast<double>(q.spqr_ns) / 1e9
            << ",\"reconstruction_time_s\":0,\"reconstruction_executed\":false"
            << ",\"compression_calls\":" << q.compression_calls
            << ",\"spqr_phases\":" << q.spqr_phases
            << ",\"spqr_kernel_calls\":" << q.spqr_kernel_calls
            << ",\"spqr_structural_skips\":" << q.spqr_phases - q.spqr_kernel_calls
            << ",\"maximal_paths\":null,\"macroedges\":null"
            << ",\"unavailable_reasons\":{"
               "\"maximal_paths\":\"SP_series_reductions_are_not_maximal_path_counts\","
               "\"macroedges\":\"SP_macro_count_includes_series_and_parallel_tree_nodes\"}"
            << ",\"scopes\":{"
               "\"graph_input\":\"loaded_native_graph_before_solveCurrentGraph_not_source_record_counts\","
               "\"pre_post\":\"sum_over_blocks_passed_to_buildBlockSpqr_articulations_repeat_bridges_and_small_blocks_excluded\","
               "\"largest_block\":\"independent_dimension_maxima_over_observed_pre_blocks_and_post_cores_not_one_paired_block\","
               "\"post\":\"residual_core_counts_from_SpCompressStats_on_or_identity_input_block_off\","
               "\"combined_backend_time_s\":\"sum_per_invocation_elapsed_plain_constructor_off_or_direct_compression_and_core_SPQR_FFI_on_not_wall_time\","
               "\"compression_time_s\":\"sum_Rust_direct_graph_or_indexed_reducer_including_fallback_edge_conversion_excluding_core_graph_and_SPQR\","
               "\"spqr_time_s\":\"sum_backend_SPQR_kernel_calls_OFF_build_spqr_or_raw_no_multi_ON_residual_raw_core_excludes_core_remap_and_graph_build\","
               "\"reconstruction_time_s\":\"observed_not_executed_OFF_plain_and_ON_accepted_direct_routes_no_static_reconstruction\","
               "\"timer_aggregation\":\"sum_per_block_elapsed_not_process_wall_time_no_overlap_between_compression_and_SPQR\"}}";
        return out.str();
    }

    bool active() noexcept
    {
        return stats_enabled.load(std::memory_order_relaxed);
    }

    void prepare_run(const RunOptions &options)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        if (state.active)
            throw std::logic_error("compression-statistics run was prepared more than once");
        if (options.report.empty())
        {
            throw std::logic_error("compression-statistics sidecar path is missing");
        }
        if (options.mode != "off" && options.mode != "on")
        {
            throw std::invalid_argument(
                "compression-statistics requires SP-compress mode off or on");
        }
        if (!is_canonical_sha256(options.input_sha256) ||
            !is_canonical_sha256(options.binary_sha256))
            throw std::invalid_argument("stats compression: invalid provenance SHA-256");
        state = State{};
        state.active = true;
        state.mode = options.mode;
        state.sidecar = options.report;
        state.input_sha256 = options.input_sha256;
        state.binary_sha256 = options.binary_sha256;
        state.collect_reduced_edge_counts = options.collect_reduced_edge_counts;
        if (!options.edge_counts_output.empty())
            state.edge_writer = std::make_unique<EdgeCountsWriter>(options.edge_counts_output);
        state.source_certificate = std::make_unique<StreamingSourceCertificate>();
        stats_enabled.store(true, std::memory_order_relaxed);
    }

    void append_source_record(std::string_view record)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (state.raw_finished || state.solve_started)
        {
            throw std::logic_error(
                "compression-statistics source record arrived after raw topology finalization");
        }
        state.source_certificate->append(record);
    }

    void begin_source_record(char category, std::uint64_t canonical_bytes)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (state.raw_finished || state.solve_started)
        {
            throw std::logic_error(
                "compression-statistics source record arrived after raw topology finalization");
        }
        state.source_certificate->begin_record(category, canonical_bytes);
    }

    void append_source_record_bytes(std::string_view canonical_bytes)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (state.raw_finished || state.solve_started)
        {
            throw std::logic_error(
                "compression-statistics source record arrived after raw topology finalization");
        }
        state.source_certificate->append_record_bytes(canonical_bytes);
    }

    void finish_source_record()
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (state.raw_finished || state.solve_started)
        {
            throw std::logic_error(
                "compression-statistics source record arrived after raw topology finalization");
        }
        state.source_certificate->finish_record();
    }

    void finish_raw_topology(RawTopologySummary summary)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (state.raw_finished || state.solve_started)
        {
            throw std::logic_error(
                "compression-statistics raw topology was finalized more than once");
        }
        bool canonical_digest = summary.unitig_multiset_sha256.size() == 64;
        for (const char digit : summary.unitig_multiset_sha256)
        {
            canonical_digest = canonical_digest &&
                               ((digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f'));
        }
        const bool source_count_valid =
            summary.source_record_count >= summary.unitig_count &&
            summary.source_record_count - summary.unitig_count >= summary.graph_input_edges &&
            summary.source_record_count - summary.unitig_count - summary.graph_input_edges ==
                summary.path_count;
        const bool bp_status_valid =
            summary.bp_lengths_complete
                ? (summary.bp_per_unitig.size() == summary.unitig_count &&
                   summary.unknown_segment_count == 0 && summary.unknown_unitig_count == 0)
                : (summary.bp_per_unitig.empty() && summary.unknown_segment_count > 0 &&
                   summary.unknown_unitig_count > 0);
        if (summary.nodes_per_unitig.size() != summary.unitig_count ||
            summary.distinct_nodes_per_unitig.size() != summary.unitig_count || !bp_status_valid ||
            summary.unitig_internal_edges > summary.graph_input_edges ||
            summary.unitig_residual_edges !=
                summary.graph_input_edges - summary.unitig_internal_edges ||
            summary.cyclic_unitig_count > summary.unitig_count ||
            summary.original_nodes_in_non_singleton_unitigs > summary.graph_input_nodes ||
            summary.unknown_segment_count > summary.graph_input_nodes ||
            summary.unknown_unitig_count > summary.unitig_count || !canonical_digest ||
            !source_count_valid || state.source_certificate->record_open() ||
            summary.source_record_count != state.source_certificate->records() ||
            summary.unitig_count != state.source_certificate->unitig_records() ||
            summary.graph_input_edges != state.source_certificate->physical_edge_records() ||
            summary.path_count != state.source_certificate->path_records())
        {
            throw std::invalid_argument(
                "compression-statistics raw topology conservation proof is incomplete");
        }
        state.raw = std::move(summary);
        state.raw_finished = true;
    }

    void begin_solve()
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (!state.raw_finished || state.solve_started)
        {
            throw std::logic_error(
                "compression-statistics solve started without one complete raw topology");
        }
        state.solve_started = true;
        state.solve_t0 = Clock::now();
    }

    void finish_solve()
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (!state.solve_started || state.solve_finished)
        {
            throw std::logic_error("compression-statistics solve lifecycle is invalid");
        }
        state.solve_ns = elapsed(state.solve_t0);
        state.solve_finished = true;
    }

    void record_uncompressed_block_metrics(const BlockMetrics &metrics)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        append_query_block(metrics, metrics.input_nodes, metrics.input_edges, 0, 0, 0, false);
        if (!state.active && query_blocks_enabled.load(std::memory_order_relaxed))
            return;
        require_active();
        append_block(metrics);
        add(state.core_nodes, metrics.input_nodes, "core_nodes");
        add(state.core_edges, metrics.input_edges, "core_edges");
        collect_edge_counts(metrics, metrics.input_edges, nullptr);
    }

    namespace
    {

        void record_compressed_block_metrics_impl(
            const BlockMetrics &metrics, std::uint64_t core_nodes, std::uint64_t core_edges,
            std::uint64_t macro_count, std::uint64_t series_reductions,
            std::uint64_t parallel_reductions, const SpCompressNativeMacroView *native,
            const SpCompressTreeView64 *wide = nullptr)
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            append_query_block(metrics, core_nodes, core_edges, macro_count, series_reductions,
                               parallel_reductions, true);
            if (!state.active && query_blocks_enabled.load(std::memory_order_relaxed))
                return;
            require_active();
            append_block(metrics);
            add(state.core_nodes, core_nodes, "core_nodes");
            add(state.core_edges, core_edges, "core_edges");
            add(state.macro_count, macro_count, "macro_count");
            add(state.series_reductions, series_reductions, "series_reductions");
            add(state.parallel_reductions, parallel_reductions, "parallel_reductions");
            if (wide)
                collect_edge_counts(metrics, core_edges, *wide);
            else
                collect_edge_counts(metrics, core_edges, native);
        }

    }

    void record_compressed_block_metrics(const BlockMetrics &metrics, std::uint64_t core_nodes,
                                         std::uint64_t core_edges, std::uint64_t macro_count,
                                         std::uint64_t series_reductions,
                                         std::uint64_t parallel_reductions,
                                         const SpCompressTreeView *snapshot)
    {
        SpCompressNativeMacroView native{};
        if (snapshot)
            native.tree = *snapshot;
        record_compressed_block_metrics_impl(metrics, core_nodes, core_edges, macro_count,
                                             series_reductions, parallel_reductions,
                                             snapshot ? &native : nullptr);
    }

    void record_compressed_block_metrics(const BlockMetrics &metrics, std::uint64_t core_nodes,
                                         std::uint64_t core_edges, std::uint64_t macro_count,
                                         std::uint64_t series_reductions,
                                         std::uint64_t parallel_reductions,
                                         const SpCompressNativeMacroView &native)
    {
        record_compressed_block_metrics_impl(metrics, core_nodes, core_edges, macro_count,
                                             series_reductions, parallel_reductions, &native);
    }

    void record_compressed_block_metrics(const BlockMetrics &metrics, std::uint64_t core_nodes,
                                         std::uint64_t core_edges, std::uint64_t macro_count,
                                         std::uint64_t series_reductions,
                                         std::uint64_t parallel_reductions,
                                         const SpCompressTreeView64 &native)
    {
        record_compressed_block_metrics_impl(metrics, core_nodes, core_edges, macro_count,
                                             series_reductions, parallel_reductions, nullptr,
                                             &native);
    }

    void record_scientific_pair(std::string_view first, std::string_view second)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (!state.output_started || state.output_finished || !state.pair_digest)
        {
            throw std::logic_error("compression-statistics pair arrived outside scientific output");
        }
        if (!state.pair_multiset)
        {
            throw std::logic_error("compression-statistics pair multiset spool is unavailable");
        }
        state.pair_multiset->append(first, second);
        state.pair_digest->update_framed(first);
        state.pair_digest->update_framed(second);
        add(state.pair_count, 1, "pair_count");
    }

    void begin_scientific_clique_output()
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (!state.solve_finished || state.output_started)
            throw std::logic_error("compression-statistics clique output lifecycle is invalid");
        state.pair_digest = std::make_unique<Sha256>();
        state.pair_digest->update("bubblefinder-signed-clique-cover-records/1\n");
        state.clique_output = true;
        state.output_started = true;
        state.output_t0 = Clock::now();
    }

    void record_scientific_clique(const std::vector<std::string> &endpoints)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (!state.clique_output || !state.output_started || state.output_finished ||
            !state.pair_digest || endpoints.size() < 2)
            throw std::logic_error(
                "compression-statistics clique arrived outside scientific output");
        update_u64_le(*state.pair_digest, endpoints.size());
        for (const auto &endpoint : endpoints)
            state.pair_digest->update_framed(endpoint);
        add(state.pair_count, 1, "clique_record_count");
        add(state.clique_endpoint_occurrences, endpoints.size(), "clique_endpoint_occurrences");
    }

    void finish_scientific_output(std::size_t expected_pair_count)
    {
        std::lock_guard<std::mutex> lock(state_mutex);
        require_active();
        if (!state.output_started || state.output_finished ||
            state.pair_count != expected_pair_count)
        {
            throw std::logic_error("compression-statistics pair certificate count mismatch");
        }
        if (state.clique_output)
        {
            state.pair_ordered_sha256 = state.pair_digest->finish_hex();
            state.pair_digest.reset();
            state.certificate_ns = elapsed(state.output_t0);
            state.output_finished = true;
            return;
        }
        if (!state.pair_multiset)
        {
            throw std::logic_error("compression-statistics pair multiset spool is unavailable");
        }
        const std::string ordered_sha256 = state.pair_digest->finish_hex();
        const PairMultisetSpoolReceipt multiset = state.pair_multiset->finish(state.pair_count);
        state.pair_ordered_sha256 = ordered_sha256;
        state.pair_multiset_sha256 = multiset.collection_sha256;
        state.pair_multiset_spool = multiset;
        state.pair_digest.reset();
        state.pair_multiset.reset();
        state.certificate_ns = elapsed(state.output_t0);
        state.output_finished = true;
    }

    void publish_success()
    {
        std::string path;
        std::string document;
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            require_active();
            if (!state.raw_finished || !state.solve_finished || !state.output_finished)
            {
                throw std::logic_error("compression-statistics cannot publish an incomplete run");
            }
            const StreamingSourceCertificateReceipt source = state.source_certificate->finish();
            if (source.logical_records != state.raw.source_record_count ||
                source.unitig_records != state.raw.unitig_count ||
                source.physical_edge_records != state.raw.graph_input_edges ||
                source.path_records != state.raw.path_count)
            {
                throw std::logic_error(
                    "compression-statistics streaming source certificate changed at publication");
            }
            const std::string source_binding_sha256 =
                source_certificate_sha256(source, state.input_sha256, state.binary_sha256);
            const Distribution nodes = summarize(state.raw.nodes_per_unitig);
            const Distribution distinct_nodes = summarize(state.raw.distinct_nodes_per_unitig);
            const Distribution bases =
                summarize(state.raw.bp_per_unitig, state.raw.bp_lengths_complete);
            const double non_singleton_fraction =
                state.raw.graph_input_nodes == 0
                    ? 0.0
                    : static_cast<double>(state.raw.original_nodes_in_non_singleton_unitigs) /
                          static_cast<double>(state.raw.graph_input_nodes);
            const std::uint64_t compressed_nodes =
                state.mode == "on" ? state.core_nodes : state.block_input_nodes;
            const std::uint64_t compressed_edges =
                state.mode == "on" ? state.core_edges : state.block_input_edges;
            const double edges_reduced = state.block_input_edges == 0
                                             ? 0.0
                                             : 100.0 *
                                                   (static_cast<double>(state.block_input_edges) -
                                                    static_cast<double>(compressed_edges)) /
                                                   static_cast<double>(state.block_input_edges);
            const std::uint64_t physical_unique_edge_denominator = state.raw.graph_input_edges;
            const std::uint64_t compressed_edge_numerator = compressed_edges;
            const double edge_compression_percent =
                physical_unique_edge_denominator == 0
                    ? 0.0
                    : 100.0 *
                          (static_cast<double>(physical_unique_edge_denominator) -
                           static_cast<double>(compressed_edge_numerator)) /
                          static_cast<double>(physical_unique_edge_denominator);

            document = "{\n";
            document +=
                state.clique_output
                    ? "\"schema\":\"bubblefinder-metrics-native/6.0.0\",\"protocol_id\":\"native-compression-clique-cover/1\","
                    : "\"schema\":\"bubblefinder-metrics-native/5.0.0\",\"protocol_id\":\"metrics-gbz-native-v1\",";
            document += "\"status\":\"complete\",";
            document += "\"mode\":" + quote(state.mode) + ",";
            document +=
                "\"graph_input_nodes\":" + std::to_string(state.raw.graph_input_nodes) + ",";
            document +=
                "\"graph_input_edges\":" + std::to_string(state.raw.graph_input_edges) + ",";
            document += "\"raw_nodes\":" + std::to_string(state.block_input_nodes) + ",";
            document += "\"raw_edges\":" + std::to_string(state.block_input_edges) + ",";
            document += "\"compressed_nodes\":" + std::to_string(compressed_nodes) + ",";
            document += "\"compressed_edges\":" + std::to_string(compressed_edges) + ",";
            document += "\"physical_unique_edge_denominator\":" +
                        std::to_string(physical_unique_edge_denominator) + ",";
            document +=
                "\"compressed_edge_numerator\":" + std::to_string(compressed_edge_numerator) + ",";
            document += "\"edge_compression_percent\":" + number(edge_compression_percent) + ",";
            document += "\"spqr_edges\":" + std::to_string(state.spqr_edges) + ",";
            document +=
                "\"largest_block_nodes\":" + std::to_string(state.largest_block_nodes) + ",";
            document +=
                "\"largest_block_edges\":" + std::to_string(state.largest_block_edges) + ",";
            document += "\"eligible_blocks\":" + std::to_string(state.eligible_blocks) + ",";
            document += "\"unitig_count\":" + std::to_string(state.raw.unitig_count) + ",";
            document +=
                "\"cyclic_unitig_count\":" + std::to_string(state.raw.cyclic_unitig_count) + ",";
            document +=
                "\"unitig_unique_link_count\":" + std::to_string(state.raw.unitig_internal_edges) +
                ",";
            document += "\"duplicate_physical_link_count\":" +
                        std::to_string(state.raw.unitig_residual_edges) + ",";
            document +=
                "\"unitig_multiset_sha256\":" + quote(state.raw.unitig_multiset_sha256) + ",";
            document += "\"original_nodes_in_non_singleton_unitigs\":" +
                        std::to_string(state.raw.original_nodes_in_non_singleton_unitigs) + ",";
            document +=
                "\"non_singleton_unitig_node_fraction\":" + number(non_singleton_fraction) + ",";
            document += "\"input_edges_reduced_pct\":" + number(edges_reduced) + ",";
            append_distribution(document, "nodes_per_unitig", nodes);
            append_distribution(document, "distinct_nodes_per_unitig", distinct_nodes);
            append_distribution(document, "bp_per_unitig", bases);
            if (state.collect_reduced_edge_counts)
            {
                if (state.represented_edges != state.block_input_edges ||
                    state.counted_core_edges != compressed_edges)
                    throw std::logic_error("stats compression: incomplete reduced-edge census");
                document +=
                    "\"original_edges_per_reduced_edge\":{\"scope\":\"observed_block_cores\","
                    "\"method\":\"memoized_series_parallel_child_counts_no_graph_expansion\","
                    "\"count\":" +
                    std::to_string(state.counted_core_edges) +
                    ","
                    "\"sum\":" +
                    std::to_string(state.represented_edges) +
                    ","
                    "\"mean\":" +
                    (state.counted_core_edges
                         ? number(static_cast<double>(state.represented_edges) /
                                  state.counted_core_edges)
                         : "null") +
                    ","
                    "\"min\":" +
                    (state.edge_histogram.empty()
                         ? "null"
                         : std::to_string(state.edge_histogram.begin()->first)) +
                    ","
                    "\"max\":" +
                    (state.edge_histogram.empty()
                         ? "null"
                         : std::to_string(state.edge_histogram.rbegin()->first)) +
                    ","
                    "\"histogram\":[";
                bool first = true;
                for (const auto &entry : state.edge_histogram)
                {
                    if (!first)
                        document += ',';
                    first = false;
                    document += '[' + std::to_string(entry.first) + ',' +
                                std::to_string(entry.second) + ']';
                }
                document += "],\"histogram_columns\":[\"original_edges\",\"reduced_edge_count\"]},";
                if (state.edge_writer)
                    state.edge_writer->publish();
            }
            document += "\"bp_length_status\":" +
                        quote(state.raw.bp_lengths_complete ? "available" : "unavailable") + ",";
            document += "\"bp_unavailable_reason\":" +
                        (state.raw.bp_lengths_complete ? "null" : quote("source_sequence_absent")) +
                        ",";
            document +=
                "\"unknown_segment_count\":" + std::to_string(state.raw.unknown_segment_count) +
                ",";
            document +=
                "\"unknown_unitig_count\":" + std::to_string(state.raw.unknown_unitig_count) + ",";
            document += "\"input_path_count\":" + std::to_string(state.raw.path_count) + ",";
            document +=
                "\"gbwt_lf_cache_hits\":" + std::to_string(state.raw.gbwt_lf_cache_hits) + ",";
            document +=
                "\"gbwt_lf_cache_misses\":" + std::to_string(state.raw.gbwt_lf_cache_misses) + ",";
            document +=
                "\"gbwt_lf_cache_bytes\":" + std::to_string(state.raw.gbwt_lf_cache_bytes) + ",";
            document += "\"gbwt_lf_cache_slot_bytes\":" +
                        std::to_string(state.raw.gbwt_lf_cache_slot_bytes) + ",";
            document +=
                "\"gbwt_lf_run_window_hits\":" + std::to_string(state.raw.gbwt_lf_run_window_hits) +
                ",";
            document += "\"gbwt_lf_run_window_misses\":" +
                        std::to_string(state.raw.gbwt_lf_run_window_misses) + ",";
            document += "\"gbwt_second_load_elided\":" +
                        std::string(state.raw.gbwt_second_load_elided ? "true" : "false") + ",";
            document += "\"macro_count\":" + std::to_string(state.macro_count) + ",";
            document += "\"series_reductions\":" + std::to_string(state.series_reductions) + ",";
            document +=
                "\"parallel_reductions\":" + std::to_string(state.parallel_reductions) + ",";
            document +=
                "\"unitig_observation_ns\":" + std::to_string(state.raw.decomposition_ns) + ",";
            document += "\"decomposition_ns\":" + std::to_string(state.solve_ns) + ",";
            document += "\"solve_ns\":" + std::to_string(state.solve_ns) + ",";
            document += "\"certificate_ns\":" + std::to_string(state.certificate_ns) + ",";
            document += "\"peak_rss_bytes\":" + std::to_string(memtime::peakRSSBytes()) + ",";
            document += "\"decomposition_time_speedup\":null,";
            document += "\"peak_rss_reduction\":null,";
            if (state.clique_output)
            {
                document += "\"scientific_output\":{\"representation\":\"signed-clique-cover\","
                            "\"semantics\":\"set-union-of-unordered-endpoint-pairs\","
                            "\"unique_pair_count\":null,\"record_count\":" +
                            std::to_string(state.pair_count) + ",";
                document += "\"endpoint_occurrences\":" +
                            std::to_string(state.clique_endpoint_occurrences) + ",";
                document += "\"digest_domain\":\"bubblefinder-signed-clique-cover-records/1\\n\","
                            "\"ordered_sha256\":" +
                            quote(state.pair_ordered_sha256) + "},";
            }
            else
            {
                document += "\"scientific_pair_count\":" + std::to_string(state.pair_count) + ",";
                document +=
                    "\"scientific_pair_ordered_sha256\":" + quote(state.pair_ordered_sha256) + ",";
                document +=
                    "\"scientific_pair_multiset_sha256\":" + quote(state.pair_multiset_sha256) +
                    ",";
                document += "\"scientific_pair_multiset\":{";
                document += "\"protocol_id\":\"metrics-gbz-native-v1\",";
                document += "\"entry_domain\":\"bubblefinder-metrics-pair-entry/1\\n\",";
                document += "\"collection_domain\":\"bubblefinder-metrics-pair-multiset/1\\n\",";
                document +=
                    "\"collection_sha256\":" + quote(state.pair_multiset_spool.collection_sha256) +
                    ",";
                document +=
                    "\"spool_sha256\":" + quote(state.pair_multiset_spool.spool_sha256) + ",";
                document += "\"spool_path\":" + quote(state.pair_multiset_spool.path) + ",";
                document +=
                    "\"spool_bytes\":" + std::to_string(state.pair_multiset_spool.bytes) + ",";
                document +=
                    "\"record_count\":" + std::to_string(state.pair_multiset_spool.records) + ",";
                document += "\"entry_bytes\":32,";
                document += "\"sort_chunk_bytes\":67108864,";
                document += "\"sort_run_count\":" +
                            std::to_string(state.pair_multiset_spool.sort_run_count) + ",";
                document += "\"duplicates_retained\":true},";
            }
            document += "\"source_data\":{";
            document += "\"materialization\":\"none\",";
            document += "\"certificate_version\":" + quote(kSourceCertificateVersion) + ",";
            document += "\"legacy_logical_domain\":" + quote(kSourceLogicalDomain) + ",";
            document += "\"legacy_logical_sha256\":" + quote(source.logical_sha256) + ",";
            document += "\"legacy_logical_bytes\":" + std::to_string(source.logical_bytes) + ",";
            document +=
                "\"legacy_logical_records\":" + std::to_string(source.logical_records) + ",";
            document +=
                "\"category_records\":{\"unitigs\":" + std::to_string(source.unitig_records) +
                ",\"physical_edges\":" + std::to_string(source.physical_edge_records) +
                ",\"paths\":" + std::to_string(source.path_records) + "},";
            document += "\"input_sha256\":" + quote(state.input_sha256) + ",";
            document += "\"binary_sha256\":" + quote(state.binary_sha256) + ",";
            document += "\"certificate_sha256\":" + quote(source_binding_sha256) + ",";
            document +=
                "\"representation\":\"canonical_oriented_unitigs_physical_edges_and_paths\",";
            document +=
                "\"unitig_definition\":\"maximal_non_branching_path_in_oriented_link_graph\",";
            document += "\"reverse_complement_equivalence\":true,";
            document += "\"cycle_rotation_equivalence\":true,";
            document += "\"bp_measure\":\"sum_of_segment_lengths_without_overlap_subtraction\",";
            document += "\"sha256\":" + quote(source.logical_sha256) + ",";
            document += "\"bytes\":" + std::to_string(source.logical_bytes) + ",";
            document += "\"records\":" + std::to_string(source.logical_records) + ",";
            document += "\"node_partition_applicable\":false,";
            document += "\"source_node_coverage_complete\":true,";
            document += "\"oriented_transition_partition_complete\":true,";
            document += "\"physical_edge_inventory_complete\":true,";
            document += "\"orientations_preserved\":true,";
            document += "\"parallel_edge_multiplicity_preserved\":true,";
            document += "\"publication\":{\"artifact\":\"native_sidecar\","
                        "\"no_replace\":true,\"fsync_file\":true,"
                        "\"fsync_parent_directory\":true}";
            document += "},";
            document += "\"publication\":{\"no_replace\":true,\"fsync_file\":true,"
                        "\"fsync_parent_directory\":true}\n}\n";
            path = state.sidecar;
        }
        durable_publish(path, document);
    }

}

// Reads a graph and counts its basic numbers, like nodes, edges and paths, in plain and bidirected form.
namespace bfcore::metrics_topology
{
    namespace
    {

        using Clock = std::chrono::steady_clock;
        constexpr std::uint64_t invalid = std::numeric_limits<std::uint64_t>::max();

        struct EdgeView
        {
            std::uint64_t source = 0;
            std::uint64_t target = 0;
            bool source_reverse = false;
            bool target_reverse = false;
        };

        struct HalfEdge
        {
            std::uint64_t node = 0;
            std::uint8_t side = 0; // 0 = left, 1 = right in the forward direction
        };

        struct SidePair
        {
            std::uint64_t first = 0;
            std::uint64_t second = 0;
            bool operator==(const SidePair &other) const noexcept
            {
                return first == other.first && second == other.second;
            }
        };

        struct SidePairHash
        {
            std::size_t operator()(const SidePair &value) const noexcept
            {
                const std::uint64_t mixed =
                    value.first ^ (value.second + 0x9e3779b97f4a7c15ULL + (value.first << 6u) +
                                   (value.first >> 2u));
                return static_cast<std::size_t>(mixed ^ (mixed >> 32u));
            }
        };

        struct NodeNameRef
        {
            std::string_view text;
            std::uint64_t number = 0;
            bool numeric = false;
        };

        int compare_node_name_refs(const NodeNameRef &left, const NodeNameRef &right)
        {
            std::array<char, 20> left_digits{};
            std::array<char, 20> right_digits{};
            std::string_view left_text = left.text;
            std::string_view right_text = right.text;
            if (left.numeric)
            {
                const auto converted = std::to_chars(
                    left_digits.data(), left_digits.data() + left_digits.size(), left.number);
                if (converted.ec != std::errc{})
                {
                    throw std::runtime_error("compression-statistics integer comparison failed");
                }
                left_text =
                    std::string_view(left_digits.data(),
                                     static_cast<std::size_t>(converted.ptr - left_digits.data()));
            }
            if (right.numeric)
            {
                const auto converted = std::to_chars(
                    right_digits.data(), right_digits.data() + right_digits.size(), right.number);
                if (converted.ec != std::errc{})
                {
                    throw std::runtime_error("compression-statistics integer comparison failed");
                }
                right_text =
                    std::string_view(right_digits.data(),
                                     static_cast<std::size_t>(converted.ptr - right_digits.data()));
            }
            if (left_text < right_text)
                return -1;
            if (right_text < left_text)
                return 1;
            return 0;
        }

        std::size_t as_size(std::uint64_t value, const char *what)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t add_checked(std::uint64_t left, std::uint64_t right, const char *what)
        {
            if (right > std::numeric_limits<std::uint64_t>::max() - left)
            {
                throw std::overflow_error(what);
            }
            return left + right;
        }

        void field(std::string &record, std::string_view value)
        {
            constexpr std::size_t frame_size = sizeof(std::uint64_t);
            if (record.size() > record.max_size() - frame_size ||
                value.size() > record.max_size() - frame_size - record.size())
            {
                throw std::length_error("compression-statistics source record is too large");
            }
            const std::size_t begin = record.size();
            record.resize(begin + frame_size + value.size());
            char *output = record.data() + begin;
            const std::uint64_t length = static_cast<std::uint64_t>(value.size());
            for (std::size_t index = 0; index < frame_size; ++index)
            {
                output[index] =
                    static_cast<char>((length >> static_cast<unsigned>(56u - index * 8u)) & 0xffu);
            }
            if (!value.empty())
                std::memcpy(output + frame_size, value.data(), value.size());
        }

        void number_field(std::string &record, std::uint64_t value)
        {
            std::array<char, 20> digits{};
            const auto converted =
                std::to_chars(digits.data(), digits.data() + digits.size(), value);
            if (converted.ec != std::errc{})
            {
                throw std::runtime_error("compression-statistics integer serialization failed");
            }
            field(record, std::string_view(digits.data(), static_cast<std::size_t>(converted.ptr -
                                                                                   digits.data())));
        }

        void number_field(bfcore::Sha256 &digest, std::uint64_t value)
        {
            std::array<char, 20> digits{};
            const auto converted =
                std::to_chars(digits.data(), digits.data() + digits.size(), value);
            if (converted.ec != std::errc{})
            {
                throw std::runtime_error("compression-statistics integer serialization failed");
            }
            digest.update_framed(std::string_view(
                digits.data(), static_cast<std::size_t>(converted.ptr - digits.data())));
        }

        std::size_t decimal_size(std::uint64_t value)
        {
            std::size_t result = 1u;
            while (value >= 10u)
            {
                value /= 10u;
                ++result;
            }
            return result;
        }

        std::uint64_t framed_size(std::size_t bytes, const char *what)
        {
            if (bytes > std::numeric_limits<std::uint64_t>::max() - sizeof(std::uint64_t))
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::uint64_t>(bytes) + sizeof(std::uint64_t);
        }

        std::uint64_t number_framed_size(std::uint64_t value)
        {
            return sizeof(std::uint64_t) + decimal_size(value);
        }

        class BoundedSourceRecord
        {
          public:
            static constexpr std::size_t buffer_bytes = 4u * 1024u * 1024u;

            BoundedSourceRecord(char category, std::uint64_t canonical_bytes)
            {
                buffer_.reserve(buffer_bytes);
                native_metrics::begin_source_record(category, canonical_bytes);
            }

            BoundedSourceRecord(const BoundedSourceRecord &) = delete;
            BoundedSourceRecord &operator=(const BoundedSourceRecord &) = delete;

            void append(std::string_view bytes)
            {
                while (!bytes.empty())
                {
                    if (buffer_.size() == buffer_bytes)
                        flush();
                    const std::size_t available = buffer_bytes - buffer_.size();
                    const std::size_t count = std::min(available, bytes.size());
                    buffer_.insert(buffer_.end(), bytes.begin(), bytes.begin() + count);
                    bytes.remove_prefix(count);
                }
            }

            void field(std::string_view value)
            {
                std::array<char, sizeof(std::uint64_t)> length{};
                const std::uint64_t bytes = static_cast<std::uint64_t>(value.size());
                for (std::size_t index = 0; index < length.size(); ++index)
                {
                    length[index] = static_cast<char>(
                        (bytes >> static_cast<unsigned>(56u - index * 8u)) & 0xffu);
                }
                append(std::string_view(length.data(), length.size()));
                append(value);
            }

            void number(std::uint64_t value)
            {
                std::array<char, 20> digits{};
                const auto converted =
                    std::to_chars(digits.data(), digits.data() + digits.size(), value);
                if (converted.ec != std::errc{})
                {
                    throw std::runtime_error("compression-statistics integer serialization failed");
                }
                field(std::string_view(digits.data(),
                                       static_cast<std::size_t>(converted.ptr - digits.data())));
            }

            void finish()
            {
                if (finished_)
                    throw std::logic_error(
                        "compression-statistics streamed source record finished twice");
                flush();
                native_metrics::finish_source_record();
                finished_ = true;
            }

          private:
            void flush()
            {
                if (buffer_.empty())
                    return;
                native_metrics::append_source_record_bytes(
                    std::string_view(buffer_.data(), buffer_.size()));
                buffer_.clear();
            }

            std::vector<char> buffer_;
            bool finished_ = false;
        };

        std::array<std::uint8_t, 32> decode_sha256(std::string_view hex)
        {
            if (hex.size() != 64u)
                throw std::runtime_error("compression-statistics identity is not SHA-256");
            const auto nibble = [](char value) -> std::uint8_t
            {
                if (value >= '0' && value <= '9')
                    return static_cast<std::uint8_t>(value - '0');
                if (value >= 'a' && value <= 'f')
                    return static_cast<std::uint8_t>(value - 'a' + 10);
                throw std::runtime_error(
                    "compression-statistics identity is not lowercase SHA-256");
            };
            std::array<std::uint8_t, 32> result{};
            for (std::size_t i = 0; i < result.size(); ++i)
            {
                result[i] = static_cast<std::uint8_t>((nibble(hex[i * 2u]) << 4u) |
                                                      nibble(hex[i * 2u + 1u]));
            }
            return result;
        }

        std::array<char, 64> encode_sha256(const std::array<std::uint8_t, 32> &bytes)
        {
            constexpr char digits[] = "0123456789abcdef";
            std::array<char, 64> result{};
            for (std::size_t i = 0; i < bytes.size(); ++i)
            {
                result[i * 2u] = digits[bytes[i] >> 4u];
                result[i * 2u + 1u] = digits[bytes[i] & 0x0fu];
            }
            return result;
        }

        class DisjointSet
        {
          public:
            explicit DisjointSet(std::size_t size) : parent_(size), rank_(size, 0)
            {
                std::iota(parent_.begin(), parent_.end(), std::uint64_t{0});
            }

            std::uint64_t find(std::uint64_t value)
            {
                const std::size_t index =
                    as_size(value, "compression-statistics node id does not fit memory");
                if (parent_[index] != value)
                    parent_[index] = find(parent_[index]);
                return parent_[index];
            }

            void unite(std::uint64_t left, std::uint64_t right)
            {
                left = find(left);
                right = find(right);
                if (left == right)
                    return;
                auto left_rank = rank_[as_size(left, "compression-statistics union id overflow")];
                auto right_rank = rank_[as_size(right, "compression-statistics union id overflow")];
                if (left_rank < right_rank || (left_rank == right_rank && left > right))
                {
                    std::swap(left, right);
                    std::swap(left_rank, right_rank);
                }
                parent_[as_size(right, "compression-statistics union id overflow")] = left;
                if (left_rank == right_rank)
                {
                    ++rank_[as_size(left, "compression-statistics union id overflow")];
                }
            }

          private:
            std::vector<std::uint64_t> parent_;
            std::vector<std::uint8_t> rank_;
        };

        class BiView
        {
          public:
            explicit BiView(const BiGraph &graph) : graph_(graph) {}
            std::uint64_t nodes() const { return graph_.n_nodes; }
            std::uint64_t edges() const { return graph_.links.size(); }
            std::uint64_t paths() const { return graph_.haplotype_paths.size(); }

            EdgeView edge(std::uint64_t ordinal) const
            {
                const auto &edge =
                    graph_.links.at(as_size(ordinal, "compression-statistics edge id overflow"));
                return {edge.src, edge.dst, edge.orient_src == '-', edge.orient_dst == '-'};
            }

            NodeNameRef node_name_ref(std::uint64_t node) const
            {
                const auto index = as_size(node, "compression-statistics node id overflow");
                if (index < graph_.node_names.size() && !graph_.node_names[index].empty())
                {
                    return NodeNameRef{graph_.node_names[index], 0u, false};
                }
                if (index < graph_.numeric_node_name_valid.size() &&
                    graph_.numeric_node_name_valid[index] != 0 &&
                    index < graph_.numeric_node_names.size())
                {
                    return NodeNameRef{{}, graph_.numeric_node_names[index], true};
                }
                const auto found = std::lower_bound(
                    graph_.string_node_names.begin(), graph_.string_node_names.end(),
                    static_cast<std::uint32_t>(node),
                    [](const auto &item, std::uint32_t value) { return item.first < value; });
                if (found != graph_.string_node_names.end() && found->first == node)
                {
                    return NodeNameRef{found->second, 0u, false};
                }
                return NodeNameRef{{}, node, true};
            }

            int compare_node_name(std::uint64_t left, std::uint64_t right) const
            {
                return compare_node_name_refs(node_name_ref(left), node_name_ref(right));
            }

            void append_node_name(std::string &record, std::uint64_t node) const
            {
                const auto index = as_size(node, "compression-statistics node id overflow");
                if (index < graph_.node_names.size() && !graph_.node_names[index].empty())
                {
                    field(record, graph_.node_names[index]);
                    return;
                }
                if (index < graph_.numeric_node_name_valid.size() &&
                    graph_.numeric_node_name_valid[index] != 0 &&
                    index < graph_.numeric_node_names.size())
                {
                    number_field(record, graph_.numeric_node_names[index]);
                    return;
                }
                const auto found = std::lower_bound(
                    graph_.string_node_names.begin(), graph_.string_node_names.end(),
                    static_cast<std::uint32_t>(node),
                    [](const auto &item, std::uint32_t value) { return item.first < value; });
                if (found != graph_.string_node_names.end() && found->first == node)
                {
                    field(record, found->second);
                    return;
                }
                number_field(record, node);
            }

            void hash_node_name(bfcore::Sha256 &digest, std::uint64_t node) const
            {
                const auto index = as_size(node, "compression-statistics node id overflow");
                if (index < graph_.node_names.size() && !graph_.node_names[index].empty())
                {
                    digest.update_framed(graph_.node_names[index]);
                    return;
                }
                if (index < graph_.numeric_node_name_valid.size() &&
                    graph_.numeric_node_name_valid[index] != 0 &&
                    index < graph_.numeric_node_names.size())
                {
                    number_field(digest, graph_.numeric_node_names[index]);
                    return;
                }
                const auto found = std::lower_bound(
                    graph_.string_node_names.begin(), graph_.string_node_names.end(),
                    static_cast<std::uint32_t>(node),
                    [](const auto &item, std::uint32_t value) { return item.first < value; });
                if (found != graph_.string_node_names.end() && found->first == node)
                {
                    digest.update_framed(found->second);
                    return;
                }
                number_field(digest, node);
            }

            bool node_length(std::uint64_t node, std::uint64_t &length) const
            {
                const auto index = as_size(node, "compression-statistics node id overflow");
                if (index >= graph_.node_bp_length_known.size() ||
                    graph_.node_bp_length_known[index] == 0 ||
                    index >= graph_.node_bp_lengths.size())
                    return false;
                length = graph_.node_bp_lengths[index];
                return true;
            }

            const BiHaplotypePath &path(std::uint64_t ordinal) const
            {
                return graph_.haplotype_paths.at(
                    as_size(ordinal, "compression-statistics path id overflow"));
            }
            std::uint64_t step_node(std::uint64_t ordinal) const
            {
                return graph_.haplotype_steps
                    .at(as_size(ordinal, "compression-statistics step id overflow"))
                    .node;
            }
            bool step_reverse(std::uint64_t ordinal) const
            {
                return graph_.haplotype_steps
                           .at(as_size(ordinal, "compression-statistics step id overflow"))
                           .is_reverse != 0;
            }

          private:
            const BiGraph &graph_;
        };

        class WideView
        {
          public:
            explicit WideView(const gfa_wide::Graph &graph) : graph_(graph) {}
            std::uint64_t nodes() const { return graph_.node_count(); }
            std::uint64_t edges() const { return graph_.edge_count(); }
            std::uint64_t paths() const { return graph_.haplotype_paths.size(); }

            EdgeView edge(std::uint64_t ordinal) const
            {
                const auto index = as_size(ordinal, "compression-statistics wide edge id overflow");
                const std::uint8_t orientation = graph_.edges.orientation.at(index);
                return {graph_.edges.source[index], graph_.edges.target[index],
                        (orientation & 1u) != 0, (orientation & 2u) != 0};
            }
            NodeNameRef node_name_ref(std::uint64_t node) const
            {
                return graph_.node_has_numeric_name(node)
                           ? NodeNameRef{{}, graph_.numeric_node_name(node), true}
                           : NodeNameRef{graph_.node_name(node), 0u, false};
            }
            int compare_node_name(std::uint64_t left, std::uint64_t right) const
            {
                return compare_node_name_refs(node_name_ref(left), node_name_ref(right));
            }
            void append_node_name(std::string &record, std::uint64_t node) const
            {
                if (graph_.node_has_numeric_name(node))
                {
                    number_field(record, graph_.numeric_node_name(node));
                }
                else
                {
                    field(record, graph_.node_name(node));
                }
            }
            void hash_node_name(bfcore::Sha256 &digest, std::uint64_t node) const
            {
                if (graph_.node_has_numeric_name(node))
                {
                    number_field(digest, graph_.numeric_node_name(node));
                }
                else
                {
                    digest.update_framed(graph_.node_name(node));
                }
            }
            bool node_length(std::uint64_t node, std::uint64_t &length) const
            {
                const auto index = as_size(node, "compression-statistics wide node id overflow");
                if (index >= graph_.node_bp_length_known.size() ||
                    graph_.node_bp_length_known[index] == 0 ||
                    index >= graph_.node_bp_lengths.size())
                    return false;
                length = graph_.node_bp_lengths[index];
                return true;
            }
            const gfa_wide::HaplotypePath &path(std::uint64_t ordinal) const
            {
                return graph_.haplotype_paths.at(
                    as_size(ordinal, "compression-statistics wide path id overflow"));
            }
            std::uint64_t step_node(std::uint64_t ordinal) const
            {
                return graph_.haplotype_steps
                    .nodes[as_size(ordinal, "compression-statistics wide step id overflow")];
            }
            bool step_reverse(std::uint64_t ordinal) const
            {
                return graph_.haplotype_steps.reverse.at(
                           as_size(ordinal, "compression-statistics wide step id overflow")) != 0;
            }

          private:
            const gfa_wide::Graph &graph_;
        };

        template <class Path> void append_path_metadata(std::string &record, const Path &path)
        {
            field(record, std::string_view(&path.kind, 1));
            field(record, path.name);
            field(record, path.sample);
            field(record, path.locus);
            field(record, path.metadata);
            number_field(record, path.haplotype);
            number_field(record, path.phase_block);
            number_field(record, path.sense);
            number_field(record, path.range_begin);
            number_field(record, path.range_end);
        }

        template <class View>
        void append_node_length(std::string &record, const View &graph, std::uint64_t node)
        {
            std::uint64_t length = 0;
            if (graph.node_length(node, length))
                number_field(record, length);
            else
                field(record, "*");
        }

        void add_record_size(std::uint64_t &total, std::uint64_t bytes)
        {
            total = add_checked(total, bytes,
                                "compression-statistics streamed source record size overflow");
        }

        template <class View>
        std::uint64_t node_name_framed_size(const View &graph, std::uint64_t node)
        {
            const NodeNameRef name = graph.node_name_ref(node);
            return name.numeric ? number_framed_size(name.number)
                                : framed_size(name.text.size(),
                                              "compression-statistics node name is too large");
        }

        template <class View>
        void write_node_name(BoundedSourceRecord &record, const View &graph, std::uint64_t node)
        {
            const NodeNameRef name = graph.node_name_ref(node);
            if (name.numeric)
                record.number(name.number);
            else
                record.field(name.text);
        }

        template <class View>
        std::uint64_t node_length_framed_size(const View &graph, std::uint64_t node)
        {
            std::uint64_t length = 0;
            return graph.node_length(node, length)
                       ? number_framed_size(length)
                       : framed_size(1u,
                                     "compression-statistics missing-length marker is too large");
        }

        template <class View>
        void write_node_length(BoundedSourceRecord &record, const View &graph, std::uint64_t node)
        {
            std::uint64_t length = 0;
            if (graph.node_length(node, length))
                record.number(length);
            else
                record.field("*");
        }

        std::uint64_t path_metadata_size(const StreamedHaplotypePath &path)
        {
            std::uint64_t result = 0;
            add_record_size(result,
                            framed_size(1u, "compression-statistics path kind is too large"));
            add_record_size(result, framed_size(path.name.size(),
                                                "compression-statistics path name is too large"));
            add_record_size(result, framed_size(path.sample.size(),
                                                "compression-statistics sample name is too large"));
            add_record_size(result, framed_size(path.locus.size(),
                                                "compression-statistics locus name is too large"));
            add_record_size(result,
                            framed_size(path.metadata.size(),
                                        "compression-statistics path metadata is too large"));
            add_record_size(result, number_framed_size(path.haplotype));
            add_record_size(result, number_framed_size(path.phase_block));
            add_record_size(result, number_framed_size(path.sense));
            add_record_size(result, number_framed_size(path.range_begin));
            add_record_size(result, number_framed_size(path.range_end));
            return result;
        }

        void write_path_metadata(BoundedSourceRecord &record, const StreamedHaplotypePath &path)
        {
            record.field(std::string_view(&path.kind, 1u));
            record.field(path.name);
            record.field(path.sample);
            record.field(path.locus);
            record.field(path.metadata);
            record.number(path.haplotype);
            record.number(path.phase_block);
            record.number(path.sense);
            record.number(path.range_begin);
            record.number(path.range_end);
        }

        // Unitigs use oriented handles, and parallel links count once for the degree
        template <class View>
        void
        observe_oriented_unitigs(const View &graph, const StreamedHaplotypeProducer *streamed_paths,
                                 std::ostream *unitig_output = nullptr, bool include_paths = false)
        {
            struct ArcKey
            {
                std::uint64_t from = 0;
                std::uint64_t to = 0;
                bool operator==(const ArcKey &other) const noexcept
                {
                    return from == other.from && to == other.to;
                }
            };
            struct Unitig
            {
                std::size_t handle_begin = 0;
                std::size_t handle_count = 0;
                bool cyclic = false;
                std::array<std::uint8_t, 32> identity{};
            };
            struct CompactTransition
            {
                std::uint32_t target = 0;
                std::uint32_t id = 0;
            };

            const Clock::time_point started = Clock::now();
            const std::uint64_t node_count = graph.nodes();
            const std::uint64_t edge_count = graph.edges();
            const std::size_t nodes = as_size(
                node_count, "compression-statistics graph has too many nodes for this host");
            const std::size_t edges = as_size(
                edge_count, "compression-statistics graph has too many edges for this host");
            if (node_count > (std::numeric_limits<std::uint64_t>::max() >> 1u) ||
                nodes > (std::numeric_limits<std::size_t>::max() >> 1u) ||
                edges > ((std::numeric_limits<std::size_t>::max() - 1u) >> 1u))
            {
                throw std::overflow_error(
                    "compression-statistics oriented graph is too large for this host");
            }
            const std::size_t handle_count = nodes * 2u;

            std::vector<ArcKey> arcs;
            if (edges > std::numeric_limits<std::size_t>::max() / 2u)
            {
                throw std::overflow_error("compression-statistics arc count overflow");
            }
            const std::size_t max_arcs = edges * 2u;
            if (max_arcs > arcs.max_size())
            {
                throw std::overflow_error(
                    "compression-statistics arcs exceed host vector capacity");
            }
            arcs.reserve(max_arcs);
            const std::size_t extra_slots = max_arcs / 3u + (max_arcs % 3u != 0u);
            if (max_arcs > std::numeric_limits<std::size_t>::max() - extra_slots)
            {
                throw std::overflow_error("compression-statistics arc index capacity overflow");
            }
            const std::size_t arc_slot_count = max_arcs == 0u ? 0u : max_arcs + extra_slots;
            std::vector<std::uint64_t> arc_slots;
            if (arc_slot_count > arc_slots.max_size())
            {
                throw std::overflow_error(
                    "compression-statistics arc index exceeds host vector capacity");
            }
            arc_slots.assign(arc_slot_count, 0u);
            // Bits 0 and 1 mark the reverse complement neighbours, bit 2 marks visited, all in one byte
            constexpr std::uint8_t reverse_next = 1u;
            constexpr std::uint8_t reverse_previous = 2u;
            constexpr std::uint8_t arc_visited = 4u;
            std::vector<std::uint8_t> arc_state;
            arc_state.reserve(max_arcs);
            std::vector<std::uint8_t> indegree(handle_count, 0);
            std::vector<std::uint8_t> outdegree(handle_count, 0);
            std::vector<std::uint64_t> single_out(handle_count, invalid);

            const auto bump_degree = [](std::uint8_t &degree)
            {
                if (degree < 2u)
                    ++degree;
            };
            const auto arc_hash = [](const ArcKey &key) noexcept
            {
                std::uint64_t value = key.from + 0x9e3779b97f4a7c15ULL;
                value ^= key.to + 0x9e3779b97f4a7c15ULL + (value << 6u) + (value >> 2u);
                value ^= value >> 30u;
                value *= 0xbf58476d1ce4e5b9ULL;
                value ^= value >> 27u;
                value *= 0x94d049bb133111ebULL;
                value ^= value >> 31u;
                return value;
            };
            const auto initial_arc_slot = [&](const ArcKey &key) noexcept
            {
#if defined(__SIZEOF_INT128__)
                return static_cast<std::size_t>(
                    (static_cast<unsigned __int128>(arc_hash(key)) * arc_slots.size()) >> 64u);
#else
                return static_cast<std::size_t>(arc_hash(key) % arc_slots.size());
#endif
            };
            const auto find_arc = [&](const ArcKey &key)
            {
                if (arc_slots.empty())
                    return invalid;
                std::size_t slot = initial_arc_slot(key);
                for (std::size_t probes = 0; probes != arc_slots.size(); ++probes)
                {
                    const std::uint64_t encoded = arc_slots[slot];
                    if (encoded == 0u)
                        return invalid;
                    const std::uint64_t arc_id = encoded - 1u;
                    if (arcs[as_size(arc_id, "compression-statistics arc id overflow")] == key)
                        return arc_id;
                    if (++slot == arc_slots.size())
                        slot = 0u;
                }
                return invalid;
            };
            const auto add_arc = [&](std::uint64_t from, std::uint64_t to)
            {
                const ArcKey key{from, to};
                std::size_t slot = initial_arc_slot(key);
                for (std::size_t probes = 0; probes != arc_slots.size(); ++probes)
                {
                    const std::uint64_t encoded = arc_slots[slot];
                    if (encoded == 0u)
                    {
                        const std::uint64_t arc_id = static_cast<std::uint64_t>(arcs.size());
                        if (arc_id == invalid)
                            throw std::overflow_error("compression-statistics arc id overflow");
                        arcs.push_back(key);
                        arc_state.push_back(0u);
                        arc_slots[slot] = arc_id + 1u;
                        const std::size_t from_index =
                            as_size(from, "compression-statistics handle id overflow");
                        const std::size_t to_index =
                            as_size(to, "compression-statistics handle id overflow");
                        if (outdegree[from_index] == 0u)
                            single_out[from_index] = arc_id;
                        else
                            single_out[from_index] = invalid;
                        bump_degree(outdegree[from_index]);
                        bump_degree(indegree[to_index]);
                        return std::pair<std::uint64_t, bool>{arc_id, true};
                    }
                    const std::uint64_t arc_id = encoded - 1u;
                    if (arcs[as_size(arc_id, "compression-statistics arc id overflow")] == key)
                    {
                        return std::pair<std::uint64_t, bool>{arc_id, false};
                    }
                    if (++slot == arc_slots.size())
                        slot = 0u;
                }
                throw std::overflow_error("compression-statistics arc index has no empty slot");
            };

            for (std::uint64_t edge_id = 0; edge_id < edge_count; ++edge_id)
            {
                const EdgeView edge = graph.edge(edge_id);
                if (edge.source >= node_count || edge.target >= node_count)
                {
                    throw std::runtime_error(
                        "compression-statistics edge endpoint is outside the source graph");
                }
                const std::uint64_t from = edge.source * 2u + (edge.source_reverse ? 1u : 0u);
                const std::uint64_t to = edge.target * 2u + (edge.target_reverse ? 1u : 0u);
                const auto forward = add_arc(from, to);
                const ArcKey reverse{to ^ 1u, from ^ 1u};
                if (reverse == ArcKey{from, to})
                {
                    continue;
                }
                const auto backward = add_arc(reverse.from, reverse.to);
                if (forward.second != backward.second ||
                    (forward.second && backward.first != forward.first + 1u))
                {
                    throw std::logic_error(
                        "compression-statistics reverse-complement arc insertion lost adjacency");
                }
                if (forward.second)
                {
                    arc_state[as_size(forward.first, "compression-statistics arc id overflow")] =
                        reverse_next;
                    arc_state[as_size(backward.first, "compression-statistics arc id overflow")] =
                        reverse_previous;
                }
            }

            // After removing duplicates, keep hash entries only for nodes that really branch
            std::size_t branching_arcs = 0;
            for (const ArcKey &arc : arcs)
            {
                if (outdegree[as_size(arc.from, "compression-statistics handle id overflow")] != 1u)
                {
                    ++branching_arcs;
                }
            }
            const std::size_t branch_extra = branching_arcs / 3u + (branching_arcs % 3u != 0u);
            if (branching_arcs > std::numeric_limits<std::size_t>::max() - branch_extra)
            {
                throw std::overflow_error(
                    "compression-statistics branch arc index capacity overflow");
            }
            const std::size_t branch_slot_count = branching_arcs + branch_extra;
            std::vector<std::uint64_t> branch_slots(branch_slot_count, 0u);
            const auto branch_initial_slot = [&](const ArcKey &key) noexcept
            {
#if defined(__SIZEOF_INT128__)
                return static_cast<std::size_t>(
                    (static_cast<unsigned __int128>(arc_hash(key)) * branch_slots.size()) >> 64u);
#else
                return static_cast<std::size_t>(arc_hash(key) % branch_slots.size());
#endif
            };
            if (!branch_slots.empty())
            {
                for (std::uint64_t arc_id = 0; arc_id < arcs.size(); ++arc_id)
                {
                    const ArcKey &arc =
                        arcs[as_size(arc_id, "compression-statistics arc id overflow")];
                    if (outdegree[as_size(arc.from, "compression-statistics handle id overflow")] ==
                        1u)
                        continue;
                    std::size_t slot = branch_initial_slot(arc);
                    while (branch_slots[slot] != 0u)
                    {
                        if (++slot == branch_slots.size())
                            slot = 0u;
                    }
                    branch_slots[slot] = arc_id + 1u;
                }
            }
            arc_slots.swap(branch_slots);
            std::vector<std::uint64_t>().swap(branch_slots);

            // Unitigs live for the whole pass, so keep all their handles in one pool
            std::vector<std::uint64_t> unitig_handles;
            unitig_handles.reserve(nodes);
            const auto walk = [&](std::uint64_t first_arc)
            {
                Unitig result;
                result.handle_begin = unitig_handles.size();
                std::uint64_t current = first_arc;
                unitig_handles.push_back(
                    arcs[as_size(current, "compression-statistics arc id overflow")].from);
                while ((arc_state[as_size(current, "compression-statistics arc id overflow")] &
                        arc_visited) == 0u)
                {
                    const std::uint8_t state =
                        arc_state[as_size(current, "compression-statistics arc id overflow")];
                    const std::uint64_t reverse =
                        (state & reverse_previous) != 0u
                            ? current - 1u
                            : ((state & reverse_next) != 0u ? current + 1u : current);
                    arc_state[as_size(current, "compression-statistics arc id overflow")] =
                        state | arc_visited;
                    arc_state[as_size(reverse, "compression-statistics reverse arc id overflow")] |=
                        arc_visited;
                    const std::uint64_t following =
                        arcs[as_size(current, "compression-statistics arc id overflow")].to;
                    if (following == unitig_handles[result.handle_begin])
                    {
                        result.cyclic = true;
                        break;
                    }
                    unitig_handles.push_back(following);
                    const std::size_t following_index =
                        as_size(following, "compression-statistics handle id overflow");
                    if (indegree[following_index] != 1u || outdegree[following_index] != 1u)
                        break;
                    current = single_out[following_index];
                    if (current == invalid)
                    {
                        throw std::runtime_error(
                            "compression-statistics one-out handle lacks its unique arc");
                    }
                }
                result.handle_count = unitig_handles.size() - result.handle_begin;
                return result;
            };

            std::vector<Unitig> unitigs;
            unitigs.reserve(nodes + arcs.size() / 2u);
            for (std::uint64_t node = 0; node < node_count; ++node)
            {
                const std::size_t plus =
                    as_size(node * 2u, "compression-statistics handle id overflow");
                const std::size_t minus = plus + 1u;
                if (indegree[plus] == 0u && outdegree[plus] == 0u && indegree[minus] == 0u &&
                    outdegree[minus] == 0u)
                {
                    const std::size_t begin = unitig_handles.size();
                    unitig_handles.push_back(node * 2u);
                    unitigs.push_back({begin, 1u, false});
                }
            }
            for (std::uint64_t arc_id = 0; arc_id < arcs.size(); ++arc_id)
            {
                if ((arc_state[as_size(arc_id, "compression-statistics arc id overflow")] &
                     arc_visited) != 0u)
                    continue;
                const std::size_t source =
                    as_size(arcs[as_size(arc_id, "compression-statistics arc id overflow")].from,
                            "compression-statistics handle id overflow");
                if (indegree[source] != 1u || outdegree[source] != 1u)
                {
                    unitigs.push_back(walk(arc_id));
                }
            }
            for (std::uint64_t arc_id = 0; arc_id < arcs.size(); ++arc_id)
            {
                if ((arc_state[as_size(arc_id, "compression-statistics arc id overflow")] &
                     arc_visited) == 0u)
                {
                    unitigs.push_back(walk(arc_id));
                }
            }
            std::vector<std::uint8_t>().swap(indegree);
            std::vector<std::uint8_t>().swap(arc_state);

            const auto compare_handle = [&](std::uint64_t left, std::uint64_t right)
            {
                const int name_comparison = graph.compare_node_name(left >> 1u, right >> 1u);
                if (name_comparison != 0)
                    return name_comparison;
                const char left_orientation = (left & 1u) == 0u ? '+' : '-';
                const char right_orientation = (right & 1u) == 0u ? '+' : '-';
                if (left_orientation < right_orientation)
                    return -1;
                if (right_orientation < left_orientation)
                    return 1;
                return 0;
            };
            const auto least_rotation_start = [&](std::size_t length, const auto &handle_at)
            {
                if (length == 0u)
                    return std::size_t{0};
                std::size_t first = 0, second = 1, offset = 0;
                while (first < length && second < length && offset < length)
                {
                    const int cmp = compare_handle(handle_at((first + offset) % length),
                                                   handle_at((second + offset) % length));
                    if (cmp == 0)
                    {
                        ++offset;
                        continue;
                    }
                    if (cmp > 0)
                    {
                        first += offset + 1u;
                        if (first == second)
                            ++first;
                    }
                    else
                    {
                        second += offset + 1u;
                        if (first == second)
                            ++second;
                    }
                    offset = 0;
                }
                return std::min(first, second);
            };

            for (auto &unitig : unitigs)
            {
                const std::size_t length = unitig.handle_count;
                const auto forward_handle = [&](std::size_t index)
                { return unitig_handles[unitig.handle_begin + index]; };
                const auto reverse_handle = [&](std::size_t index)
                { return unitig_handles[unitig.handle_begin + length - 1u - index] ^ 1u; };
                bool choose_reverse = false;
                std::size_t chosen_start = 0;
                if (unitig.cyclic)
                {
                    const std::size_t forward_start = least_rotation_start(length, forward_handle);
                    const std::size_t reverse_start = least_rotation_start(length, reverse_handle);
                    for (std::size_t index = 0; index < length; ++index)
                    {
                        const int cmp =
                            compare_handle(reverse_handle((reverse_start + index) % length),
                                           forward_handle((forward_start + index) % length));
                        if (cmp != 0)
                        {
                            choose_reverse = cmp < 0;
                            break;
                        }
                    }
                    chosen_start = choose_reverse ? reverse_start : forward_start;
                }
                else
                {
                    for (std::size_t index = 0; index < length; ++index)
                    {
                        const int cmp =
                            compare_handle(reverse_handle(index), forward_handle(index));
                        if (cmp != 0)
                        {
                            choose_reverse = cmp < 0;
                            break;
                        }
                    }
                }
                auto begin = unitig_handles.begin() + unitig.handle_begin;
                auto end = begin + length;
                if (choose_reverse)
                {
                    std::reverse(begin, end);
                    for (auto iter = begin; iter != end; ++iter)
                        *iter ^= 1u;
                }
                if (unitig.cyclic && chosen_start != 0u)
                {
                    std::rotate(begin, begin + chosen_start, end);
                }
                bfcore::Sha256 identity;
                identity.update("I");
                number_field(identity, unitig.cyclic ? 1u : 0u);
                number_field(identity, unitig.handle_count);
                for (auto iter = begin; iter != end; ++iter)
                {
                    const std::uint64_t handle = *iter;
                    graph.hash_node_name(identity, handle >> 1u);
                    number_field(identity, handle & 1u);
                }
                unitig.identity = decode_sha256(identity.finish_hex());
            }
            // Binary SHA order is the same as hex string order, so sort on the 32 raw bytes
            std::vector<Unitig> radix_scratch(unitigs.size());
            for (std::size_t digit = 32u; digit-- > 0u;)
            {
                std::size_t counts[256]{};
                std::size_t offsets[256]{};
                for (const auto &unitig : unitigs)
                {
                    ++counts[static_cast<unsigned char>(unitig.identity[digit])];
                }
                std::size_t offset = 0;
                for (std::size_t value = 0; value < 256u; ++value)
                {
                    offsets[value] = offset;
                    offset += counts[value];
                }
                for (auto &unitig : unitigs)
                {
                    const auto value = static_cast<unsigned char>(unitig.identity[digit]);
                    radix_scratch[offsets[value]++] = std::move(unitig);
                }
                unitigs.swap(radix_scratch);
            }
            unitigs.erase(
                std::unique(
                    unitigs.begin(), unitigs.end(),
                    [&](const Unitig &left, const Unitig &right)
                    {
                        if (left.identity != right.identity)
                            return false;
                        const bool same_handles =
                            left.handle_count == right.handle_count &&
                            std::equal(unitig_handles.begin() + left.handle_begin,
                                       unitig_handles.begin() + left.handle_begin +
                                           left.handle_count,
                                       unitig_handles.begin() + right.handle_begin);
                        if (left.cyclic != right.cyclic || !same_handles)
                        {
                            throw std::runtime_error(
                                "compression-statistics distinct unitigs have a SHA-256 collision");
                        }
                        return true;
                    }),
                unitigs.end());
            std::vector<Unitig>().swap(radix_scratch);

            native_metrics::RawTopologySummary summary;
            summary.graph_input_nodes = node_count;
            summary.graph_input_edges = edge_count;
            summary.unitig_count = unitigs.size();
            summary.bp_lengths_complete = true;
            summary.nodes_per_unitig.reserve(unitigs.size());
            summary.distinct_nodes_per_unitig.reserve(unitigs.size());
            summary.bp_per_unitig.reserve(unitigs.size());
            std::vector<std::uint64_t> distinct_stamp(nodes, invalid);
            std::vector<std::uint8_t> covered(nodes, 0);
            std::vector<std::uint8_t> covered_non_singleton(nodes, 0);
            for (std::uint64_t node = 0; node < node_count; ++node)
            {
                std::uint64_t length = 0;
                if (!graph.node_length(node, length))
                    ++summary.unknown_segment_count;
            }

            bfcore::Sha256 unitig_digest;
            unitig_digest.update("bubblefinder-metrics-oriented-unitigs/1\n");
            std::uint64_t unique_transitions = 0;
            if (unitig_output)
            {
                *unitig_output << "unitig_id\tunitig_sha256\tcyclic\tunitig_nodes\tunitig_edges";
                if (include_paths)
                    *unitig_output << "\tordered_nodes_json";
                *unitig_output << '\n';
            }
            for (std::uint64_t unitig_id = 0; unitig_id < unitigs.size(); ++unitig_id)
            {
                const Unitig &unitig =
                    unitigs[as_size(unitig_id, "compression-statistics unitig id overflow")];
                const std::uint64_t occurrences = unitig.handle_count;
                const std::uint64_t transitions =
                    unitig.cyclic ? occurrences : (occurrences == 0u ? 0u : occurrences - 1u);
                unique_transitions =
                    add_checked(unique_transitions, transitions,
                                "compression-statistics unique transition count overflow");
                if (unitig.cyclic)
                    ++summary.cyclic_unitig_count;
                summary.nodes_per_unitig.push_back(occurrences);

                std::uint64_t distinct = 0;
                std::uint64_t bases = 0;
                bool bases_known = true;
                const auto handles_begin = unitig_handles.begin() + unitig.handle_begin;
                const auto handles_end = handles_begin + unitig.handle_count;
                for (auto iter = handles_begin; iter != handles_end; ++iter)
                {
                    const std::uint64_t handle = *iter;
                    const std::uint64_t node = handle >> 1u;
                    const std::size_t node_index =
                        as_size(node, "compression-statistics node id overflow");
                    covered[node_index] = 1;
                    if (occurrences > 1u)
                        covered_non_singleton[node_index] = 1;
                    if (distinct_stamp[node_index] != unitig_id)
                    {
                        distinct_stamp[node_index] = unitig_id;
                        ++distinct;
                    }
                    std::uint64_t length = 0;
                    if (!graph.node_length(node, length))
                        bases_known = false;
                    else
                        bases =
                            add_checked(bases, length, "compression-statistics unitig bp overflow");
                }
                summary.distinct_nodes_per_unitig.push_back(distinct);
                if (bases_known)
                    summary.bp_per_unitig.push_back(bases);
                else
                {
                    summary.bp_lengths_complete = false;
                    ++summary.unknown_unitig_count;
                }

                std::string record("U");
                number_field(record, unitig_id);
                const auto identity_hex = encode_sha256(unitig.identity);
                field(record, std::string_view(identity_hex.data(), identity_hex.size()));
                number_field(record, unitig.cyclic ? 1u : 0u);
                number_field(record, occurrences);
                number_field(record, distinct);
                if (bases_known)
                    number_field(record, bases);
                else
                    field(record, "*");
                for (auto iter = handles_begin; iter != handles_end; ++iter)
                {
                    const std::uint64_t handle = *iter;
                    const std::uint64_t node = handle >> 1u;
                    graph.append_node_name(record, node);
                    number_field(record, handle & 1u);
                    append_node_length(record, graph, node);
                }
                number_field(record, transitions);
                unitig_digest.update_framed(record);
                if (unitig_output)
                {
                    *unitig_output << unitig_id << '\t'
                                   << std::string_view(identity_hex.data(), identity_hex.size())
                                   << '\t' << (unitig.cyclic ? 1 : 0) << '\t' << occurrences << '\t'
                                   << transitions;
                    if (include_paths)
                    {
                        *unitig_output << "\t[";
                        bool first = true;
                        for (auto iter = handles_begin; iter != handles_end; ++iter)
                        {
                            if (!first)
                                *unitig_output << ',';
                            first = false;
                            const auto name = graph.node_name_ref(*iter >> 1u);
                            *unitig_output << "{\"name\":\"";
                            const std::string number =
                                name.numeric ? std::to_string(name.number) : std::string{};
                            const std::string_view text =
                                name.numeric ? std::string_view(number) : name.text;
                            static constexpr char hex[] = "0123456789abcdef";
                            for (unsigned char c : text)
                            {
                                if (c == '"' || c == '\\')
                                    *unitig_output << '\\' << char(c);
                                else if (c < 32)
                                    *unitig_output << "\\u00" << hex[c >> 4] << hex[c & 15];
                                else
                                    *unitig_output << char(c);
                            }
                            *unitig_output << "\",\"reverse\":" << ((*iter & 1u) ? "true" : "false")
                                           << '}';
                        }
                        *unitig_output << ']';
                    }
                    *unitig_output << '\n';
                }
                else
                {
                    native_metrics::append_source_record(record);
                }
                ++summary.source_record_count;
            }
            summary.unitig_multiset_sha256 = unitig_digest.finish_hex();
            if (!summary.bp_lengths_complete)
                summary.bp_per_unitig.clear();
            if (unique_transitions > edge_count)
            {
                throw std::runtime_error(
                    "compression-statistics unique oriented links exceed physical links");
            }
            summary.unitig_internal_edges = unique_transitions;
            summary.unitig_residual_edges = edge_count - unique_transitions;
            summary.original_nodes_in_non_singleton_unitigs = std::count(
                covered_non_singleton.begin(), covered_non_singleton.end(), std::uint8_t{1});
            if (static_cast<std::uint64_t>(
                    std::count(covered.begin(), covered.end(), std::uint8_t{1})) != node_count)
            {
                throw std::runtime_error(
                    "compression-statistics oriented unitigs do not cover every source node");
            }

            if (unitig_output)
            {
                if (!*unitig_output)
                    throw std::runtime_error("unitig table output failed");
                return; // only the unitig table in this mode, no haplotype path walk
            }

            // Unitig records are written, so free their memory before opening the GBZ paths
            std::vector<Unitig>().swap(unitigs);
            std::vector<std::uint64_t>().swap(unitig_handles);
            std::vector<std::uint64_t>().swap(distinct_stamp);
            std::vector<std::uint8_t>().swap(covered);
            std::vector<std::uint8_t>().swap(covered_non_singleton);

            std::string edge_record;
            for (std::uint64_t edge_id = 0; edge_id < edge_count; ++edge_id)
            {
                const EdgeView edge = graph.edge(edge_id);
                edge_record.assign(1u, 'E');
                number_field(edge_record, edge_id);
                graph.append_node_name(edge_record, edge.source);
                number_field(edge_record, edge.source_reverse ? 1u : 0u);
                graph.append_node_name(edge_record, edge.target);
                number_field(edge_record, edge.target_reverse ? 1u : 0u);
                native_metrics::append_source_record(edge_record);
                ++summary.source_record_count;
            }

            std::string().swap(edge_record);

            // When handles fit in 32 bits, use one u64 per handle and one u32 pair per branching arc
            // instead of the big arc tables. Bigger graphs keep the full tables
            std::vector<CompactTransition> compact_branch_arcs;
            const bool compact_transition_index =
                handle_count <= std::numeric_limits<std::uint32_t>::max() &&
                arcs.size() <= std::numeric_limits<std::uint32_t>::max() &&
                branching_arcs <= std::numeric_limits<std::uint32_t>::max();
            if (compact_transition_index)
            {
                std::vector<std::uint32_t> branch_counts(handle_count, 0u);
                for (const ArcKey &arc : arcs)
                {
                    const std::size_t from =
                        as_size(arc.from, "compression-statistics handle id overflow");
                    if (outdegree[from] <= 1u)
                        continue;
                    if (branch_counts[from] == std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::overflow_error(
                            "compression-statistics branching degree exceeds compact storage");
                    }
                    ++branch_counts[from];
                }

                std::uint64_t branch_begin = 0;
                for (std::size_t handle = 0; handle < handle_count; ++handle)
                {
                    if (outdegree[handle] == 0u)
                    {
                        single_out[handle] = invalid;
                        continue;
                    }
                    if (outdegree[handle] == 1u)
                    {
                        const std::uint64_t arc_id = single_out[handle];
                        if (arc_id >= arcs.size())
                        {
                            throw std::runtime_error(
                                "compression-statistics one-out handle lacks its unique arc");
                        }
                        const ArcKey &arc =
                            arcs[as_size(arc_id, "compression-statistics arc id overflow")];
                        if (arc.from != handle ||
                            arc.to > std::numeric_limits<std::uint32_t>::max())
                        {
                            throw std::runtime_error(
                                "compression-statistics compact one-out transition is invalid");
                        }
                        single_out[handle] = (arc_id << 32u) | static_cast<std::uint32_t>(arc.to);
                        continue;
                    }
                    const std::uint32_t count = branch_counts[handle];
                    if (count < 2u || branch_begin > std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::runtime_error(
                            "compression-statistics compact branching range is invalid");
                    }
                    single_out[handle] = (static_cast<std::uint64_t>(count) << 32u) |
                                         static_cast<std::uint32_t>(branch_begin);
                    branch_begin =
                        add_checked(branch_begin, count,
                                    "compression-statistics compact branch index overflow");
                }
                if (branch_begin != branching_arcs ||
                    branch_begin > std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::runtime_error("compression-statistics compact branch count changed");
                }
                compact_branch_arcs.resize(
                    as_size(branch_begin,
                            "compression-statistics compact branch index does not fit memory"));
                std::fill(branch_counts.begin(), branch_counts.end(), 0u);
                for (std::uint64_t arc_id = 0; arc_id < arcs.size(); ++arc_id)
                {
                    const ArcKey &arc =
                        arcs[as_size(arc_id, "compression-statistics arc id overflow")];
                    const std::size_t from =
                        as_size(arc.from, "compression-statistics handle id overflow");
                    if (outdegree[from] <= 1u)
                        continue;
                    const std::uint64_t packed = single_out[from];
                    const std::uint32_t begin = static_cast<std::uint32_t>(packed);
                    const std::uint32_t offset = branch_counts[from]++;
                    const std::size_t position = static_cast<std::size_t>(begin) + offset;
                    if (position >= compact_branch_arcs.size() ||
                        arc.to > std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::runtime_error(
                            "compression-statistics compact branch scatter is invalid");
                    }
                    compact_branch_arcs[position] = {static_cast<std::uint32_t>(arc.to),
                                                     static_cast<std::uint32_t>(arc_id)};
                }
                std::vector<std::uint32_t>().swap(branch_counts);
                std::vector<ArcKey>().swap(arcs);
                std::vector<std::uint64_t>().swap(arc_slots);
            }

            const auto transition_id = [&](std::uint64_t from, std::uint64_t to)
            {
                const std::size_t from_index =
                    as_size(from, "compression-statistics handle id overflow");
                if (from_index >= outdegree.size() || to >= handle_count)
                {
                    throw std::runtime_error(
                        "compression-statistics P/W/GBZ transition has a handle outside the source graph");
                }
                if (compact_transition_index)
                {
                    const std::uint64_t packed = single_out[from_index];
                    if (outdegree[from_index] == 1u)
                    {
                        if (packed == invalid || static_cast<std::uint32_t>(packed) != to)
                        {
                            throw std::runtime_error(
                                "compression-statistics P/W/GBZ transition has no oriented source edge");
                        }
                        return packed >> 32u;
                    }
                    if (outdegree[from_index] > 1u)
                    {
                        const std::size_t begin = static_cast<std::uint32_t>(packed);
                        const std::size_t count = static_cast<std::uint32_t>(packed >> 32u);
                        if (begin > compact_branch_arcs.size() ||
                            count > compact_branch_arcs.size() - begin)
                        {
                            throw std::runtime_error(
                                "compression-statistics compact branch range is corrupt");
                        }
                        for (std::size_t index = begin; index < begin + count; ++index)
                        {
                            const CompactTransition &arc = compact_branch_arcs[index];
                            if (arc.target == to)
                                return static_cast<std::uint64_t>(arc.id);
                        }
                    }
                    throw std::runtime_error(
                        "compression-statistics P/W/GBZ transition has no oriented source edge");
                }
                if (outdegree[from_index] == 1u)
                {
                    const std::uint64_t arc_id = single_out[from_index];
                    if (arc_id != invalid)
                    {
                        const ArcKey &arc =
                            arcs[as_size(arc_id, "compression-statistics arc id overflow")];
                        if (arc.from == from && arc.to == to)
                            return arc_id;
                    }
                    throw std::runtime_error(
                        "compression-statistics P/W/GBZ transition has no oriented source edge");
                }
                const std::uint64_t arc_id = find_arc({from, to});
                if (arc_id == invalid)
                {
                    throw std::runtime_error(
                        "compression-statistics P/W/GBZ transition has no oriented source edge");
                }
                return arc_id;
            };

            const auto emit_path = [&](const StreamedHaplotypePath &path)
            {
                const std::uint64_t path_id = summary.path_count;
                if (path.input_ordinal != path_id)
                {
                    throw std::runtime_error(
                        "compression-statistics streamed paths are not in source order");
                }
                const std::uint64_t step_count = static_cast<std::uint64_t>(path.handles.size());
                gfa_wide::PackedEdgeIndices transition_ids;
                if (path.handles.size() > 1u)
                    transition_ids.reserve(path.handles.size() - 1u);

                std::uint64_t record_bytes = 1u;
                add_record_size(record_bytes, number_framed_size(path_id));
                add_record_size(record_bytes, path_metadata_size(path));
                add_record_size(record_bytes, number_framed_size(step_count));
                for (const std::uint64_t handle : path.handles)
                {
                    if (handle >= handle_count)
                    {
                        throw std::runtime_error(
                            "compression-statistics path step is outside the source graph");
                    }
                    const std::uint64_t node = handle >> 1u;
                    add_record_size(record_bytes, node_name_framed_size(graph, node));
                    add_record_size(record_bytes, number_framed_size(handle & 1u));
                    add_record_size(record_bytes, node_length_framed_size(graph, node));
                }
                const std::uint64_t transition_count = step_count == 0u ? 0u : step_count - 1u;
                add_record_size(record_bytes, number_framed_size(transition_count));
                if (step_count > 1u)
                {
                    std::uint64_t previous = path.handles.front();
                    for (std::size_t step = 1u; step < path.handles.size(); ++step)
                    {
                        const std::uint64_t current = path.handles[step];
                        const std::uint64_t id = transition_id(previous, current);
                        transition_ids.push_back(id);
                        add_record_size(record_bytes, number_framed_size(id));
                        previous = current;
                    }
                }

                BoundedSourceRecord record('P', record_bytes);
                record.append(std::string_view("P", 1u));
                record.number(path_id);
                write_path_metadata(record, path);
                record.number(step_count);
                for (const std::uint64_t handle : path.handles)
                {
                    const std::uint64_t node = handle >> 1u;
                    write_node_name(record, graph, node);
                    record.number(handle & 1u);
                    write_node_length(record, graph, node);
                }
                record.number(transition_count);
                for (std::size_t index = 0; index < transition_ids.size(); ++index)
                {
                    record.number(transition_ids[index]);
                }
                record.finish();
                ++summary.source_record_count;
                ++summary.path_count;
            };

            if (streamed_paths != nullptr)
            {
                const StreamedHaplotypeStats path_stats = (*streamed_paths)(emit_path);
                summary.gbwt_lf_cache_hits = path_stats.lf_cache_hits;
                summary.gbwt_lf_cache_misses = path_stats.lf_cache_misses;
                summary.gbwt_lf_cache_bytes = path_stats.lf_cache_bytes;
                summary.gbwt_lf_cache_slot_bytes = path_stats.lf_cache_slot_bytes;
                summary.gbwt_lf_run_window_hits = path_stats.lf_run_window_hits;
                summary.gbwt_lf_run_window_misses = path_stats.lf_run_window_misses;
                summary.gbwt_second_load_elided = path_stats.second_gbwt_load_elided;
            }
            else
            {
                for (std::uint64_t path_id = 0; path_id < graph.paths(); ++path_id)
                {
                    const auto &source = graph.path(path_id);
                    if (source.step_begin > source.step_end)
                    {
                        throw std::runtime_error(
                            "compression-statistics path has an inverted step range");
                    }
                    StreamedHaplotypePath path;
                    path.kind = source.kind;
                    path.input_ordinal = path_id;
                    path.name = source.name;
                    path.sample = source.sample;
                    path.locus = source.locus;
                    path.metadata = source.metadata;
                    path.haplotype = source.haplotype;
                    path.phase_block = source.phase_block;
                    path.sense = source.sense;
                    path.range_begin = source.range_begin;
                    path.range_end = source.range_end;
                    const std::uint64_t step_count = source.step_end - source.step_begin;
                    path.handles.reserve(
                        as_size(step_count, "compression-statistics path step count overflow"));
                    for (std::uint64_t step = source.step_begin; step < source.step_end; ++step)
                    {
                        const std::uint64_t node = graph.step_node(step);
                        if (node >= node_count)
                        {
                            throw std::runtime_error(
                                "compression-statistics path step is outside the source graph");
                        }
                        path.handles.push_back(node * 2u + (graph.step_reverse(step) ? 1u : 0u));
                    }
                    emit_path(path);
                }
            }

            summary.decomposition_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started)
                    .count());
            native_metrics::finish_raw_topology(std::move(summary));
        }

    }

    void record(const BiGraph &graph)
    {
        observe_oriented_unitigs(BiView(graph), nullptr);
    }
    void write_unitigs(const gfa_wide::Graph &graph, std::ostream &out, bool include_paths)
    {
        observe_oriented_unitigs(WideView(graph), nullptr, &out, include_paths);
    }
    void write_unitigs(const BiGraph &graph, std::ostream &out, bool include_paths)
    {
        observe_oriented_unitigs(BiView(graph), nullptr, &out, include_paths);
    }
    void record(const gfa_wide::Graph &graph)
    {
        observe_oriented_unitigs(WideView(graph), nullptr);
    }
    void record(const BiGraph &graph, const StreamedHaplotypeProducer &paths)
    {
        observe_oriented_unitigs(BiView(graph), &paths);
    }
    void record(const gfa_wide::Graph &graph, const StreamedHaplotypeProducer &paths)
    {
        observe_oriented_unitigs(WideView(graph), &paths);
    }

}
