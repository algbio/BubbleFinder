// Files that describe a run, written next to its output. Live progress, time and memory of each step, and the
// bubble metrics counted while solving.

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <openssl/evp.h>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>

#include "util/run_reports.hpp"
#include "util/safe_files.hpp"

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
        bool completed = false;
        bool stopped = false;
        bool first_publication = true;
        std::uint64_t published_sequence = 0;
        std::mutex state_mutex;
        std::mutex io_mutex;
        std::condition_variable condition;
        std::thread thread;

        Impl(std::string output, Metadata values, std::optional<std::uint64_t> total,
             std::chrono::seconds heartbeat)
            : path(std::move(output)), metadata(std::move(values)), blocks_total(total),
              interval(heartbeat)
        {
            if (path.empty() || metadata.operation.empty() || interval.count() <= 0)
                throw std::invalid_argument("invalid SPQR live progress configuration");
            if (std::filesystem::exists(path))
                throw std::runtime_error("SPQR live sidecar already exists: " + path);
            progress_sequence = 1;
            publish();
            thread = std::thread([this] { run(); });
        }

        ~Impl() { stop_thread(); }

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
                << ", \"edges_processed\": " << edges_processed << "},\n"
                << "  \"path_counters\": {\"native_u32_blocks\": " << native_u32_blocks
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
                if (::fsync(fd) != 0)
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
#ifdef __linux__
                renamed = static_cast<int>(::syscall(SYS_renameat2, AT_FDCWD, temporary.c_str(),
                                                     AT_FDCWD, path.c_str(), RENAME_NOREPLACE));
#else
                renamed = ::link(temporary.c_str(), path.c_str());
                if (renamed == 0)
                    (void)::unlink(temporary.c_str());
#endif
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
            const int directory_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY);
            if (directory_fd < 0 || ::fsync(directory_fd) != 0)
            {
                if (directory_fd >= 0)
                    (void)::close(directory_fd);
                throw std::runtime_error("cannot fsync SPQR live sidecar directory");
            }
            (void)::close(directory_fd);
        }

        void mark_progress()
        {
            ++progress_sequence;
            last_progress_ns = monotonic_ns();
        }

        void run() noexcept
        {
            std::unique_lock<std::mutex> lock(state_mutex);
            while (!stopped)
            {
                if (condition.wait_for(lock, interval, [this] { return stopped; }))
                    break;
                lock.unlock();
                try
                {
                    publish();
                }
                catch (...)
                {
                }
                lock.lock();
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
                   std::chrono::seconds heartbeat_interval)
        : impl_(std::make_unique<Impl>(std::move(path), std::move(metadata), blocks_total,
                                       heartbeat_interval))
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
                    impl_->phase = "failed";
                    impl_->mark_progress();
                }
            }
            impl_->publish();
        }
        catch (...)
        {
        }
        impl_->stop_thread();
    }

    void Writer::set_phase(const std::string &phase)
    {
        if (phase.empty())
            throw std::invalid_argument("empty SPQR live phase");
        {
            std::lock_guard<std::mutex> lock(impl_->state_mutex);
            impl_->phase = phase;
            impl_->mark_progress();
        }
        impl_->publish();
    }

    void Writer::set_phase_deferred(const std::string &phase)
    {
        if (phase.empty())
            throw std::invalid_argument("empty SPQR live phase");
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        impl_->phase = phase;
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
            impl_->phase = "complete";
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
        for (const char *timer : timers)
        {
            const std::regex pattern(std::string("\\\"") + timer + "\\\"\\s*:\\s*([0-9]+)");
            std::smatch match;
            if (std::regex_search(json, match, pattern))
                snapshot.phase_timings_ns[timer] = std::stoull(match[1].str());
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
