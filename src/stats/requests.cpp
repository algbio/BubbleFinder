// Command line for the stats requests. It prepares the index and runs the haplotype analyses.
#include "stats/requests.hpp"
#include "stats/commands.hpp"
#include "util/mem_time.hpp"
#include "util/run_reports.hpp"
#include "util/safe_files.hpp"
#include "util/top_view.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/index_haplotypes.hpp"
#include <algorithm>
#include <iterator>
#include <map>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/vfs.h>

#include <charconv>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace bubblefinder::stats
{
    namespace
    {
        namespace fs = std::filesystem;
        using Clock = std::chrono::steady_clock;
        QueryRequest *active_query = nullptr;
        ProductionBuildRequest *active_build = nullptr;

        std::string build_input_identity(const std::string &path)
        {
            struct stat s
            {
            };
            if (::stat(path.c_str(), &s) != 0 || !S_ISREG(s.st_mode))
                throw std::runtime_error("stats build: source is not a regular file");
            std::ostringstream out;
            out << s.st_dev << ':' << s.st_ino << ':' << s.st_size << ':' << s.st_mtim.tv_sec << ':'
                << s.st_mtim.tv_nsec << ':' << s.st_ctim.tv_sec << ':' << s.st_ctim.tv_nsec;
            return out.str();
        }

        void build_fsync(const std::string &path, bool directory = false)
        {
            const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW |
                                                    (directory ? O_DIRECTORY : 0));
            if (fd < 0)
                throw std::runtime_error("stats build: cannot open for fsync: " + path);
            const int status = ::fsync(fd);
            const int closed = ::close(fd);
            if (status != 0 || closed != 0)
                throw std::runtime_error("stats build: cannot fsync/close: " + path);
        }

        std::string quote(const std::string &s)
        {
            std::ostringstream out;
            out << '"';
            const char *hex = "0123456789abcdef";
            for (unsigned char c : s)
            {
                if (c == '"' || c == '\\')
                    out << '\\' << c;
                else if (c < 32)
                    out << "\\u00" << hex[c >> 4] << hex[c & 15];
                else
                    out << c;
            }
            out << '"';
            return out.str();
        }

        void missing(const std::string &p)
        {
            if (fs::symlink_status(p).type() != fs::file_type::not_found)
                throw std::runtime_error("stats: output already exists: " + p);
        }

        void reserve(const std::vector<std::string> &inputs,
                     const std::vector<std::string> &outputs, std::vector<std::string> &locks)
        {
            std::set<fs::path> targets;
            for (const auto &p : inputs)
            {
                if (!fs::is_regular_file(p))
                    throw std::runtime_error("stats: input is not a regular file: " + p);
                targets.insert(fs::canonical(p));
            }
            for (const auto &p : outputs)
            {
                if (p.empty() || p == "-")
                    throw std::runtime_error("stats: a real output file is required");
                missing(p);
                const auto full = fs::weakly_canonical(fs::absolute(p));
                if (!targets.insert(full).second)
                    throw std::runtime_error("stats: input/output paths alias");
                if (!fs::is_directory(full.parent_path()))
                    throw std::runtime_error("stats: output parent must exist");
            }
            for (const auto &p : outputs)
            {
                std::string lock = fs::weakly_canonical(fs::absolute(p)).string() + ".stats-lock";
                if (!fs::create_directory(lock))
                    throw std::runtime_error("stats: output reserved: " + p);
                locks.push_back(lock);
                missing(p);
            }
        }

        void cleanup(std::vector<std::string> &locks) noexcept
        {
            for (const auto &p : locks)
            {
                std::error_code ec;
                fs::remove(p, ec);
            }
            locks.clear();
        }

        std::string temporary(const std::string &output)
        {
            std::string path = output + ".stats-XXXXXX";
            std::vector<char> bytes(path.begin(), path.end());
            bytes.push_back(0);
            const int fd = ::mkstemp(bytes.data());
            if (fd < 0)
                throw std::runtime_error("stats: cannot reserve temporary output: " +
                                         std::string(std::strerror(errno)));
            if (::close(fd) != 0)
            {
                ::unlink(bytes.data());
                throw std::runtime_error("stats: cannot close temporary output");
            }
            return bytes.data();
        }

        void publish(std::string &tmp, const std::string &output)
        {
            if (::link(tmp.c_str(), output.c_str()) != 0)
                throw std::runtime_error("stats: cannot publish output without replacement: " +
                                         output + ": " + std::strerror(errno));
            ::unlink(tmp.c_str());
            tmp.clear();
        }

        void write_json(const std::string &output, const std::string &data)
        {
            auto tmp = temporary(output);
            try
            {
                std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                out << data;
                out.close();
                if (!out)
                    throw std::runtime_error("stats: cannot finish JSON output");
                publish(tmp, output);
            }
            catch (...)
            {
                if (!tmp.empty())
                    ::unlink(tmp.c_str());
                throw;
            }
        }

        std::uint32_t threads(const std::string &v)
        {
            std::uint32_t n = 0;
            auto parsed = std::from_chars(v.data(), v.data() + v.size(), n);
            if (parsed.ec != std::errc{} || parsed.ptr != v.data() + v.size() || n == 0 ||
                n > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("stats: threads must be an integer in [1, INT_MAX]");
            return n;
        }

        std::string option(const char *arg)
        {
            std::string s(arg);
            if (s == "--input")
                return "-g";
            if (s == "--output")
                return "-o";
            if (s == "--threads")
                return "-j";
            if (s == "--report-json")
                return "--report";
            if (s == "-T")
                return "--include-trivial";
            return s;
        }

        std::string value(int &i, int argc, char **argv)
        {
            if (++i == argc || !argv[i][0])
                throw std::runtime_error("stats: missing option value");
            return argv[i];
        }

        bool help(int argc, char **argv)
        {
            return argc == 3 || (argc == 4 && (std::string(argv[3]) == "--help" ||
                                               std::string(argv[3]) == "-h"));
        }
    }

    std::unique_ptr<CompressionRequest> CompressionRequest::parse(int argc, char **argv)
    {
        if (argc < 3 || std::string(argv[1]) != "stats" || std::string(argv[2]) != "compression")
            return nullptr;
        auto request = std::unique_ptr<CompressionRequest>(new CompressionRequest);
        if (help(argc, argv))
        {
            std::cout
                << "Usage: BubbleFinder stats compression -g INPUT -o REPORT.json "
                   "[--sp-compress on|off] [-j N] [--edge-counts COUNTS.tsv] "
                   "[--snarls-output SNARLS.tsv] [--input-sha256 SHA] [--binary-sha256 SHA]\n"
                   "Collects source unitigs and SP-reduction statistics; not an uninstrumented benchmark.\n"
                   "Reduced-edge counts sum original edge leaves, including parallel branches, without graph expansion.\n"
                   "Omitted fingerprints are computed in this stats command only.\n";
            return request;
        }
        std::string output;
        std::uint32_t nthreads = 1;
        std::set<std::string> seen;
        for (int i = 3; i < argc; ++i)
        {
            const auto key = option(argv[i]);
            if (!seen.insert(key).second)
                throw std::runtime_error("stats compression: duplicate option " + key);
            const auto v = value(i, argc, argv);
            if (key == "-g")
                request->input_ = v;
            else if (key == "-o")
                request->report_ = v;
            else if (key == "-j")
                nthreads = threads(v);
            else if (key == "--sp-compress")
                request->mode_ = v;
            else if (key == "--snarls-output")
                output = v;
            else if (key == "--edge-counts")
                request->edge_counts_ = v;
            else if (key == "--input-sha256")
                request->input_sha_ = v;
            else if (key == "--binary-sha256")
                request->binary_sha_ = v;
            else
                throw std::runtime_error("stats compression: unknown option " + key);
        }
        if (request->mode_ != "on" && request->mode_ != "off")
            throw std::runtime_error("stats compression: --sp-compress must be on or off");
        std::vector<std::string> outputs{request->report_};
        if (!output.empty())
            outputs.push_back(output);
        if (!request->edge_counts_.empty())
            outputs.push_back(request->edge_counts_);
        reserve({request->input_}, outputs, request->locks_);
        if (output.empty())
        {
            request->temporary_output_ = temporary(request->report_);
            output = request->temporary_output_;
        }
        if (request->input_sha_.empty())
            request->input_sha_ = bfcore::sha256_file_hex(request->input_);
        if (request->binary_sha_.empty())
            request->binary_sha_ = bfcore::sha256_file_hex("/proc/self/exe");
        request->arguments_ = {argv[0],
                               "snarls",
                               "-g",
                               request->input_,
                               "-o",
                               output,
                               "-j",
                               std::to_string(nthreads),
                               "--sp-compress",
                               request->mode_};
        for (auto &arg : request->arguments_)
            request->argv_.push_back(arg.data());
        request->argv_.push_back(nullptr);
        return request;
    }

    void CompressionRequest::prepare(std::string_view actual_mode)
    {
        if (actual_mode != mode_)
            throw std::runtime_error("stats compression: mode mismatch");
        bfcore::native_metrics::prepare_run(
            {mode_, report_, input_sha_, binary_sha_, edge_counts_, true});
    }

    void CompressionRequest::finish()
    {
        if (!fs::is_regular_file(report_))
            throw std::runtime_error("stats compression: report was not published");
        if (!temporary_output_.empty())
        {
            if (::unlink(temporary_output_.c_str()) != 0)
                throw std::runtime_error(
                    "stats compression: cannot remove private temporary output");
            temporary_output_.clear();
        }
        cleanup(locks_);
    }

    CompressionRequest::~CompressionRequest()
    {
        if (!temporary_output_.empty())
            ::unlink(temporary_output_.c_str());
        cleanup(locks_);
    }

    int maybe_run_backend_preparation_cli(int argc, char **argv)
    {
        if (argc < 3 || std::string(argv[1]) != "stats" || std::string(argv[2]) != "spqr")
            return -1;
        // Solve only mode is handled by the normal block statistics code
        for (int i = 3; i + 1 < argc; ++i)
            if (std::string(argv[i]) == "--mode" &&
                (std::string(argv[i + 1]) == "solve-only" || std::string(argv[i + 1]) == "solve"))
                return -1;
        bool selected = false;
        for (int i = 3; i < argc; ++i)
            selected = selected || std::string(argv[i]) == "--mode";
        if (!selected)
            return -1;
        BackendPreparationRequest request;
        std::string mode, report;
        std::set<std::string> seen;
        for (int i = 3; i < argc; ++i)
        {
            const auto key = option(argv[i]);
            if (!seen.insert(key).second)
                throw std::runtime_error("stats spqr: repeated option " + key);
            if (key == "--mode")
                mode = value(i, argc, argv);
            else if (key == "--backend")
                request.backend = value(i, argc, argv);
            else if (key == "-g")
                request.blocks_path = value(i, argc, argv);
            else if (key == "-o")
                report = value(i, argc, argv);
            else if (key == "-j")
                request.threads = threads(value(i, argc, argv));
            else
                throw std::runtime_error("stats spqr prepare-only: unknown option " + key);
        }
        if (mode != "prepare-only")
            throw std::runtime_error(
                "stats spqr: --mode must be prepare-only, solve-only or solve");
        if (request.backend != "rust" && request.backend != "ogdf" && request.backend != "sagemath")
            throw std::runtime_error("stats spqr prepare-only: unsupported backend " +
                                     request.backend);
        request.program_path = fs::canonical("/proc/self/exe").string();
        if (request.threads != 1)
            throw std::runtime_error(
                "stats spqr prepare-only: graph factory preparation requires -j 1");
        std::vector<std::string> locks;
        try
        {
            reserve({request.blocks_path}, {report}, locks);
            const auto begin = Clock::now();
            const auto result = prepare_backend(request);
            const auto seconds = std::chrono::duration<double>(Clock::now() - begin).count();
            std::ostringstream payload;
            write_backend_preparation_json(payload, result);
            std::ostringstream json;
            json
                << std::setprecision(17)
                << "{\"schema\":\"bubblefinder-stats-preparation-run/1\",\"completed\":true,\"input\":"
                << quote(request.blocks_path) << ",\"backend\":" << quote(request.backend)
                << ",\"threads\":1,\"read_validate_prepare_release_s\":" << seconds
                << ",\"publication_in_timer\":false,\"result\":" << payload.str() << "}\n";
            write_json(report, json.str());
            cleanup(locks);
        }
        catch (...)
        {
            cleanup(locks);
            throw;
        }
        return 0;
    }

    int maybe_run_ready_cli(int argc, char **argv, const ReadyRunner &run)
    {
        if (argc < 3 || std::string(argv[1]) != "stats")
            return -1;
        const std::string command(argv[2]);
        if (command != "ready" && command != "session")
            return -1;
        if (help(argc, argv))
        {
            std::cout
                << "Usage: BubbleFinder stats session -g INPUT.gfa|INDEX.spqri --analyses all,isobubbles,allobubbles,snarls,superbubbles,ultrabubbles --output-dir DIR [-j N] [-T]\n"
                   "Retained form: one native or mmap structural owner, fresh queries, actual TSV output; SPQR ultrabubbles.\n"
                   "snarls -T in retained form is not qualified and is rejected.\n"
                   "       BubbleFinder stats ready -g INPUT -o REPORT.json [-j N] [--profile topology|haplotypes] [--label TEXT]\n"
                   "       BubbleFinder stats session --source SOURCE --index INDEX.spqri -o REPORT.json [-j N]\n"
                   "               [--profile topology|haplotypes] [--order source,index|index,source] [--repetitions N] [--label TEXT]\n"
                   "Measures a retained raw monolithic IndexedSpqrTree, with optional haplotypes.\n"
                   "Session prepares each route N times consecutively in the same process (default 1), releasing each state before the next.\n"
                   "This is not an analysis bundle and does not reuse a state between bubble queries.\n"
                   "No index is published/reloaded. Postcondition hashing uses an anonymous disk spool beside the report.\n"
                   "For partitioned indexes use stats index.\n"
                   "Preparation times exclude certificate/hash/report work; the report also records total elapsed time.\n";
            return 0;
        }
        ReadyRequest request;
        std::string source, index, order = "source,index";
        std::uint32_t repetitions = 1;
        std::set<std::string> seen;
        for (int i = 3; i < argc; ++i)
        {
            const auto key = option(argv[i]);
            if (!seen.insert(key).second)
                throw std::runtime_error("stats: repeated option: " + key);
            if (key == "-g" && command == "ready")
                request.input = value(i, argc, argv);
            else if (key == "--source" && command == "session")
                source = value(i, argc, argv);
            else if (key == "--index" && command == "session")
                index = value(i, argc, argv);
            else if (key == "--order" && command == "session")
                order = value(i, argc, argv);
            else if (key == "--repetitions" && command == "session")
            {
                repetitions = threads(value(i, argc, argv));
                if (repetitions > 1024)
                    throw std::runtime_error("stats session: repetitions must be in [1, 1024]");
            }
            else if (key == "-o")
                request.report = value(i, argc, argv);
            else if (key == "-j")
                request.threads = threads(value(i, argc, argv));
            else if (key == "--label")
                request.label = value(i, argc, argv);
            else if (key == "--profile")
            {
                const auto profile = value(i, argc, argv);
                if (profile != "topology" && profile != "haplotypes")
                    throw std::runtime_error("stats: profile must be topology or haplotypes");
                request.haplotypes = profile == "haplotypes";
            }
            else
                throw std::runtime_error("stats " + command + ": unknown option " + key);
        }
        std::vector<std::string> inputs;
        if (command == "ready")
            inputs = {request.input};
        else
        {
            if (source.empty() || index.empty())
                throw std::runtime_error("stats session: --source and --index are required");
            if (order != "source,index" && order != "index,source")
                throw std::runtime_error("stats session: invalid order");
            if (fs::path(index).extension() != ".spqri" || fs::path(source).extension() == ".spqri")
                throw std::runtime_error(
                    "stats session: --source must be native and --index must be .spqri");
            if (fs::equivalent(source, index))
                throw std::runtime_error("stats session: source and index must differ");
            inputs = order == "source,index" ? std::vector<std::string>{source, index}
                                             : std::vector<std::string>{index, source};
        }
        std::vector<std::string> locks;
        try
        {
            reserve(inputs, {request.report}, locks);
            const auto begin = Clock::now();
            std::vector<std::string> receipts;
            for (const auto &input : inputs)
            {
                request.input = input;
                for (std::uint32_t repetition = 0; repetition < repetitions; ++repetition)
                    receipts.push_back(run(request));
            }
            const double total = std::chrono::duration<double>(Clock::now() - begin).count();
            std::ostringstream json;
            json
                << std::setprecision(17)
                << "{\"schema\":\"bubblefinder-stats-preparation/1\",\"completed\":true,\"mode\":"
                << quote(command)
                << ",\"profile\":" << quote(request.haplotypes ? "haplotypes" : "topology")
                << ",\"process_id\":" << ::getpid() << ",\"repetitions_per_route\":" << repetitions
                << ",\"total_before_publication_s\":" << total
                << ",\"postcondition_work_in_total\":true,\"reuses_state_between_queries\":false,\"measurements\":[";
            for (std::size_t i = 0; i < receipts.size(); ++i)
            {
                if (i)
                    json << ',';
                json << receipts[i];
            }
            json << "]}\n";
            write_json(request.report, json.str());
            cleanup(locks);
        }
        catch (...)
        {
            cleanup(locks);
            throw;
        }
        return 0;
    }

    std::unique_ptr<QueryRequest> QueryRequest::parse(int argc, char **argv)
    {
        if (argc < 3 || std::string(argv[1]) != "stats" || std::string(argv[2]) != "query")
            return {};
        if (help(argc, argv))
        {
            std::cout
                << "Usage: BubbleFinder stats query --analysis all|isobubble|allobubble|snarls|superbubbles|ultrabubbles\n"
                   "       -g INPUT -o OUTPUT.tsv --report REPORT.json [-j N] [-T] [--sp-compress on|off|macro-direct]\n"
                   "       [--directed] [--spqr]\n"
                   "       [--minimality on|off] (all/isobubbles/allobubbles; default: on)\n"
                   "       [--expand-pairs] [--count-unique-pairs] (all/isobubbles/allobubbles only)\n"
                   "       [--factors-out FILE] (lossless transient factors for the external counter)\n"
                   "Exact counting preserves compact TSV output; its additional traversal is timed explicitly.\n"
                   "Explicit export uses the same predicates without a pair count limit.\n"
                   "Minimality keeps pairs with at least one admitted region lacking an exact series decomposition; it is independent of haplotype class and native snarl minimality.\n"
                   "Minimality on supports --expand-pairs; --count-unique-pairs and --factors-out need --minimality off.\n"
                   "Runs the normal command in this process, including preparation and real TSV output.\n"
                   "Writes no bubbles to the input index. Outputs must not exist. No retained-session claim.\n";
            return std::unique_ptr<QueryRequest>(new QueryRequest);
        }
        auto q = std::unique_ptr<QueryRequest>(new QueryRequest);
        std::set<std::string> seen;
        std::vector<std::string> extra;
        for (int i = 3; i < argc; ++i)
        {
            auto key = option(argv[i]);
            if (!seen.insert(key).second)
                throw std::runtime_error("stats query: repeated option " + key);
            if (key == "--analysis")
                q->analysis_ = value(i, argc, argv);
            else if (key == "-g")
                q->input_ = value(i, argc, argv);
            else if (key == "-o")
                q->output_ = value(i, argc, argv);
            else if (key == "--report")
                q->report_ = value(i, argc, argv);
            else if (key == "-j")
                q->threads_ = threads(value(i, argc, argv));
            else if (key == "--expand-pairs")
                q->expanded_pairs_ = true;
            else if (key == "--count-unique-pairs")
                q->count_unique_pairs_ = true;
            else if (key == "--factors-out")
                q->factors_output_ = value(i, argc, argv);
            else if (key == "--include-trivial")
                extra.push_back("-T");
            else if (key == "--directed" || key == "--spqr")
                extra.push_back(key);
            else if (key == "--sp-compress")
            {
                auto mode = value(i, argc, argv);
                if (mode != "on" && mode != "off" && mode != "macro-direct")
                    throw std::runtime_error("stats query: invalid compression mode");
                q->compression_mode_ = mode;
                extra.insert(extra.end(), {key, mode});
            }
            else if (key == "--minimality")
            {
                const auto mode = value(i, argc, argv);
                if (mode != "on" && mode != "off")
                    throw std::runtime_error("stats query: --minimality must be on or off");
                q->minimality_mode_ = mode;
                extra.insert(extra.end(), {key, mode});
            }
            else
                throw std::runtime_error("stats query: unknown option " + key);
        }
        const std::set<std::string> analyses{"all",    "isobubbles",   "allobubbles",
                                             "snarls", "superbubbles", "ultrabubbles"};
        if (!analyses.count(q->analysis_))
            throw std::runtime_error("stats query: unknown or missing analysis");
        if (q->minimality_mode_ == "on" && q->analysis_ != "all" && q->analysis_ != "isobubbles" &&
            q->analysis_ != "allobubbles")
            throw std::runtime_error(
                "stats query: --minimality on requires all/isobubbles/allobubbles");
        // on by default for all/isobubbles/allobubbles, and passed on so the report shows it
        if (q->minimality_mode_.empty() && (q->analysis_ == "all" || q->analysis_ == "isobubbles" ||
                                            q->analysis_ == "allobubbles"))
        {
            q->minimality_mode_ = "on";
            extra.insert(extra.end(), {"--minimality", "on"});
        }
        if (q->minimality_mode_ == "on" && (q->count_unique_pairs_ || seen.count("--factors-out")))
            throw std::runtime_error(
                std::string(
                    "stats query: --count-unique-pairs and --factors-out read the full structural universe; pass --minimality off") +
                (seen.count("--minimality") ? "" : " (minimality is on by default)"));
        if ((q->expanded_pairs_ || q->count_unique_pairs_ || !q->factors_output_.empty()) &&
            q->analysis_ != "all" && q->analysis_ != "isobubbles" && q->analysis_ != "allobubbles")
            throw std::runtime_error(
                "stats query: explicit pairs require all/isobubbles/allobubbles");
        if (seen.count("--directed") && q->analysis_ != "superbubbles")
            throw std::runtime_error("stats query: --directed requires superbubbles");
        if (seen.count("--spqr") && q->analysis_ != "ultrabubbles")
            throw std::runtime_error("stats query: --spqr requires ultrabubbles");
        std::vector<std::string> outputs{q->output_, q->report_};
        if (seen.count("--factors-out"))
            outputs.push_back(q->factors_output_);
        const bool endpoint_haplotypes =
            q->analysis_ == "all" || q->analysis_ == "isobubbles" || q->analysis_ == "allobubbles";
        if (endpoint_haplotypes)
        {
            // Path of the extra endpoint haplotypes file, same rule as the command line
            q->endpoint_haplotypes_output_ =
                haplobubble::endpoint_haplotypes_path(q->output_, false);
            outputs.push_back(q->endpoint_haplotypes_output_);
        }
        reserve({q->input_}, outputs, q->locks_);
        q->input_ = fs::absolute(q->input_).lexically_normal().string();
        q->output_ = fs::absolute(q->output_).lexically_normal().string();
        q->report_ = fs::absolute(q->report_).lexically_normal().string();
        q->result_tmp_ = temporary(q->output_);
        q->report_tmp_ = temporary(q->report_);
        if (!q->factors_output_.empty())
        {
            q->factors_output_ = fs::absolute(q->factors_output_).lexically_normal().string();
            q->factors_tmp_ = temporary(q->factors_output_);
        }
        if (!q->endpoint_haplotypes_output_.empty())
        {
            q->endpoint_haplotypes_output_ =
                fs::absolute(q->endpoint_haplotypes_output_).lexically_normal().string();
            q->endpoint_haplotypes_tmp_ = temporary(q->endpoint_haplotypes_output_);
        }
        q->arguments_ = {argv[0], q->analysis_,   "-g", q->input_,
                         "-o",    q->result_tmp_, "-j", std::to_string(q->threads_)};
        q->arguments_.insert(q->arguments_.end(), extra.begin(), extra.end());
        for (auto &s : q->arguments_)
            q->argv_.push_back(s.data());
        q->argv_.push_back(nullptr);
        if (q->analysis_ == "snarls" &&
            (q->compression_mode_ == "on" || q->compression_mode_ == "off"))
        {
            bfcore::native_metrics::prepare_query_blocks(q->compression_mode_);
            q->compression_collection_ = true;
        }
        q->start_ = Clock::now();
        // CLI checks may call std::exit() and skip destructors, so clean up at exit
        if (std::atexit(
                []
                {
                    delete active_query;
                    active_query = nullptr;
                }) != 0)
            throw std::runtime_error("stats query: cannot register output cleanup");
        active_query = q.get();
        query_count_unique_pairs = q->count_unique_pairs_;
        query_unique_pairs_completed = false;
        query_unique_pairs = query_unique_count_ns = 0;
        query_factors_output = q->factors_tmp_;
        query_endpoint_haplotypes_output = q->endpoint_haplotypes_tmp_;
        query_factors_completed = false;
        query_factors_export_ns = 0;
        query_expanded_pairs = q->expanded_pairs_;
        query_expanded_pair_output_completed = false;
        if (q->analysis_ == "snarls")
        {
            query_endpoint_hooks = {&QueryRequest::endpoint_read_ready,
                                    &QueryRequest::endpoint_output_begin,
                                    &QueryRequest::endpoint_output_end};
        }
        return q;
    }

    QueryRequest::~QueryRequest()
    {
        if (compression_collection_)
            bfcore::native_metrics::cancel_query_blocks();
        if (active_query == this)
        {
            query_endpoint_hooks = {};
            query_count_unique_pairs = query_unique_pairs_completed = false;
            query_unique_pairs = query_unique_count_ns = 0;
            query_factors_output.clear();
            query_endpoint_haplotypes_output.clear();
            query_factors_completed = false;
            query_factors_export_ns = 0;
            query_expanded_pairs = false;
            query_expanded_pair_output_completed = false;
            active_query = nullptr;
        }
        if (!result_tmp_.empty())
            ::unlink(result_tmp_.c_str());
        if (!report_tmp_.empty())
            ::unlink(report_tmp_.c_str());
        if (!factors_tmp_.empty())
            ::unlink(factors_tmp_.c_str());
        if (!endpoint_haplotypes_tmp_.empty())
            ::unlink(endpoint_haplotypes_tmp_.c_str());
        cleanup(locks_);
    }

    void QueryRequest::endpoint_read_ready(const char *scope)
    {
        if (!active_query || active_query->analysis_ != "snarls")
            return;
        auto &q = *active_query;
        if (q.endpoint_output_started_)
            throw std::runtime_error("stats query: endpoint preparation after output");
        q.endpoint_read_scope_ = scope;
        q.read_ready_ = Clock::now();
        q.endpoint_read_ready_ = true;
    }

    bool QueryRequest::endpoint_output_begin(const std::string &output_path, const char *route,
                                             const char *scope, bool combined, bool recomposition)
    {
        // Only for the TSV the user asked for, not for temporary files of each index part or child run
        if (!active_query || active_query->analysis_ != "snarls" ||
            output_path != active_query->result_tmp_)
            return false;
        auto &q = *active_query;
        if (q.endpoint_output_started_ || (!combined && !q.endpoint_read_ready_))
            throw std::runtime_error("stats query: invalid endpoint phase transition");
        q.endpoint_route_ = route;
        q.endpoint_output_scope_ = scope;
        q.endpoint_combined_ = combined;
        q.endpoint_recomposition_ = recomposition;
        q.output_begin_ = Clock::now();
        q.endpoint_output_started_ = true;
        return true;
    }

    void QueryRequest::endpoint_output_end() noexcept
    {
        if (!active_query)
            return;
        active_query->output_end_ = Clock::now();
        active_query->endpoint_output_finished_ = true;
    }

    void QueryRequest::finish()
    {
        if (arguments_.empty())
            return;
        if (expanded_pairs_ && !query_expanded_pair_output_completed)
            throw std::runtime_error(
                "stats query: selected route does not support exact expanded pair export");
        if (count_unique_pairs_ && !query_unique_pairs_completed)
            throw std::runtime_error(
                "stats query: selected route did not produce its exact unique-pair count");
        if (!factors_output_.empty() && !query_factors_completed)
            throw std::runtime_error("stats query: selected route did not export its factors");
        // A written side file always has its header, so empty means not written
        if (!endpoint_haplotypes_tmp_.empty() && fs::file_size(endpoint_haplotypes_tmp_) == 0u)
            throw std::runtime_error(
                "stats query: selected route did not write endpoint_haplotypes.tsv");
        const auto stop = Clock::now();
        const auto bytes = fs::file_size(result_tmp_);
        std::ostringstream json;
        json << std::setprecision(17)
             << "{\"schema\":\"bubblefinder-stats-query/2\",\"completed\":true,\"analysis\":"
             << quote(analysis_) << ",\"input\":" << quote(input_)
             << ",\"output\":" << quote(output_) << ",\"threads\":" << threads_
             << ",\"pair_output\":"
             << quote(expanded_pairs_ ? "explicit-oriented-unique" : "factorized");
        if (!minimality_mode_.empty())
            json << ",\"minimality\":" << quote(minimality_mode_);
        if (analysis_ == "all" && minimality_mode_ == "on")
            json << ",\"selected_universe\":\"structural-minima-union-native-families-all/v2\"";
        json << ",\"metrics\":{\"query_time_s\":"
             << std::chrono::duration<double>(stop - start_).count()
             << ",\"peak_rss_bytes\":" << memtime::peakRSSBytes() << ",\"output_bytes\":" << bytes;
        if (count_unique_pairs_)
        {
            json
                << ",\"output_unique_boundary_pairs\":" << query_unique_pairs
                << ",\"unique_pair_count_time_s\":" << (query_unique_count_ns / 1e9)
                << ",\"unique_pair_count_basis\":\"native-final-oriented-keys-after-selection-and-trivial-filter\""
                   ",\"unique_pair_count_included_in_query_time\":true";
        }
        if (!factors_output_.empty())
        {
            json << ",\"factor_export_time_s\":" << (query_factors_export_ns / 1e9)
                 << ",\"factor_export_bytes\":" << fs::file_size(factors_tmp_)
                 << ",\"factor_export_included_in_query_time\":true";
        }
        if (endpoint_output_finished_)
        {
            const auto seconds = [](auto begin, auto end)
            { return std::chrono::duration<double>(end - begin).count(); };
            json << ",\"read_prep_plus_analysis_s\":" << seconds(start_, output_begin_);
            if (!endpoint_combined_)
            {
                json << ",\"read_prep_time_s\":" << seconds(start_, read_ready_)
                     << ",\"analysis_time_s\":" << seconds(read_ready_, output_begin_);
            }
            json << (endpoint_recomposition_ ? ",\"recomposition_plus_write_s\":"
                                             : ",\"write_time_s\":")
                 << seconds(output_begin_, output_end_)
                 << ",\"post_output_before_report_s\":" << seconds(output_end_, stop);
        }
        json << '}';
        if (!factors_output_.empty())
            json << ",\"factor_export\":{\"path\":" << quote(factors_output_)
                 << ",\"format\":\"BFUCF001\",\"unfiltered\":true}";
        if (!endpoint_haplotypes_output_.empty())
            json << ",\"endpoint_haplotypes\":{\"path\":" << quote(endpoint_haplotypes_output_)
                 << ",\"bytes\":" << fs::file_size(endpoint_haplotypes_tmp_) << '}';
        json << ",\"endpoint_phases\":{\"schema\":\"bubblefinder-endpoint-phases/1\",\"available\":"
             << (endpoint_output_finished_ ? "true" : "false");
        if (endpoint_output_finished_)
        {
            json
                << ",\"route\":" << quote(endpoint_route_) << ",\"layout\":"
                << quote(endpoint_combined_ ? "combined-preparation-analysis"
                                            : "split-preparation-analysis")
                << ",\"output_scope\":" << quote(endpoint_output_scope_)
                << ",\"output_contains_recomposition\":"
                << (endpoint_recomposition_ ? "true" : "false")
                << ",\"pre_output_scope\":\"normal-dispatch-including-cli-validation-route-probes-and-any-command-local-spools\""
                   ",\"combined_is_aggregate_not_additional_phase\":true,\"publication_included\":false"
                   ",\"read_ready_is_eager_materialization_claim\":false"
                   ",\"analysis_may_include_lazy_mmap_faults_and_backend_preparation\":true";
            if (!endpoint_combined_)
                json << ",\"read_preparation_scope\":" << quote(endpoint_read_scope_);
        }
        else
        {
            json << ",\"reason\":\"analysis-or-route-without-qualified-endpoint-boundaries\"";
        }
        json
            << "},\"contract\":{\"normal_application_dispatch\":true,\"preparation_included\":true,\"tsv_write_included\":true,"
               "\"publication_in_query_timer\":false,\"bubble_answers_persisted_in_index\":false,\"retained_session\":false},\"phase_metrics_available\":"
            << "false,\"phases\":null"
            << ",\"compression\":" << bfcore::native_metrics::query_blocks_json() << "}\n";
        // Don't overwrite a file another writer put there meanwhile
        std::ofstream report(report_tmp_, std::ios::binary | std::ios::trunc);
        report << json.str();
        report.close();
        if (!report)
            throw std::runtime_error("stats query: cannot finish report");
        missing(report_);
        if (!factors_output_.empty())
            publish(factors_tmp_, factors_output_);
        // Put the endpoint haplotypes file in place first, and remove it again if writing the TSV fails
        if (!endpoint_haplotypes_output_.empty())
            publish(endpoint_haplotypes_tmp_, endpoint_haplotypes_output_);
        try
        {
            publish(result_tmp_, output_);
        }
        catch (...)
        {
            if (!endpoint_haplotypes_output_.empty())
                ::unlink(endpoint_haplotypes_output_.c_str());
            throw;
        }
        publish(report_tmp_, report_);
        cleanup(locks_);
    }

    std::unique_ptr<ProductionBuildRequest> ProductionBuildRequest::parse(int argc, char **argv)
    {
        if (argc < 3 || std::string(argv[1]) != "stats" || std::string(argv[2]) != "build")
            return {};
        bool selected = false;
        for (int i = 3; i + 1 < argc; ++i)
            selected |= std::string(argv[i]) == "--representation" &&
                        std::string(argv[i + 1]) == "partitioned-outer-v4";
        if (!selected)
            return {};
        auto q = std::unique_ptr<ProductionBuildRequest>(new ProductionBuildRequest);
        const std::set<std::string> required{"--representation",
                                             "--source",
                                             "--source-sha256",
                                             "--profile",
                                             "--output",
                                             "--report",
                                             "--progress",
                                             "--threads",
                                             "--directed-spqr-view",
                                             "--watchdog-mode",
                                             "--watchdog-ceiling-seconds"};
        std::map<std::string, std::string> values;
        for (int i = 3; i < argc; ++i)
        {
            const std::string key(argv[i]);
            if ((!required.count(key) && key != "--pilot-policy-sha256") || i + 1 >= argc ||
                values.count(key))
                throw std::invalid_argument("stats build: unknown/repeated/incomplete option " +
                                            key);
            values.emplace(key, argv[++i]);
        }
        for (const auto &key : required)
            if (!values.count(key) || values.at(key).empty())
                throw std::invalid_argument("stats build requires " + key);
        const auto valid_hash = [](const std::string &s)
        {
            return s.size() == 64 &&
                   std::all_of(s.begin(), s.end(), [](unsigned char c)
                               { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
        };
        q->source_sha_ = values.at("--source-sha256");
        if (!valid_hash(q->source_sha_))
            throw std::invalid_argument("stats build: invalid source SHA256");
        q->input_ = fs::canonical(values.at("--source")).string();
        const auto extension = fs::path(q->input_).extension().string();
        if (extension != ".gfa" && extension != ".gfa1" && extension != ".gfa2" &&
            extension != ".gbz")
            throw std::invalid_argument(
                "stats build partitioned requires uncompressed GFA or native GBZ");
        q->profile_ = values.at("--profile");
        if (q->profile_ != "topology" && q->profile_ != "haplotypes" && q->profile_ != "carriers")
            throw std::invalid_argument(
                "stats build partitioned profile requires topology, haplotypes or carriers");
        if (extension == ".gbz" && q->profile_ != "haplotypes")
            throw std::invalid_argument(
                "stats build: native GBZ constructor always retains haplotypes; topology-only is unsupported");
        q->directed_ = values.at("--directed-spqr-view");
        if (q->directed_ != "on" && q->directed_ != "off")
            throw std::invalid_argument("stats build: directed-spqr-view requires on or off");
        q->threads_ = threads(values.at("--threads"));
        const auto mode = values.at("--watchdog-mode");
        if (mode != "pilot" && mode != "measured")
            throw std::invalid_argument("stats build: invalid watchdog mode");
        std::uint64_t ceiling = 0;
        const auto &ceiling_text = values.at("--watchdog-ceiling-seconds");
        const auto parsed = std::from_chars(ceiling_text.data(),
                                            ceiling_text.data() + ceiling_text.size(), ceiling);
        if (parsed.ec != std::errc{} || parsed.ptr != ceiling_text.data() + ceiling_text.size() ||
            !ceiling)
            throw std::invalid_argument("stats build: invalid watchdog ceiling");
        if (mode == "measured")
        {
            if (!values.count("--pilot-policy-sha256") ||
                !valid_hash(values.at("--pilot-policy-sha256")) ||
                values.at("--pilot-policy-sha256") !=
                    bfcore::spqr_live::watchdog_policy_sha256(ceiling))
                throw std::invalid_argument(
                    "stats build: measured watchdog policy does not match ceiling");
        }
        else if (values.count("--pilot-policy-sha256"))
        {
            throw std::invalid_argument(
                "stats build: pilot-policy-sha256 is only accepted with measured mode");
        }
        q->output_ = fs::absolute(values.at("--output")).lexically_normal().string();
        q->report_ = fs::absolute(values.at("--report")).lexically_normal().string();
        q->progress_ = fs::absolute(values.at("--progress")).lexically_normal().string();
        if (fs::path(q->output_).extension() != ".spqri")
            throw std::invalid_argument("stats build output must end in .spqri");
        const auto parent = fs::path(q->output_).parent_path();
        if (fs::path(q->report_).parent_path() != parent ||
            fs::path(q->progress_).parent_path() != parent)
            throw std::invalid_argument("stats build outputs must be distinct siblings");
        secure_temp::PrivateDirectory safe_parent(parent.string(), "stats build publication");
        bfcore::require_regular_file_publication(safe_parent);
        reserve({q->input_}, {q->output_, q->report_, q->progress_}, q->locks_);
        q->input_identity_ = build_input_identity(q->input_);
        auto pattern = (parent / ".stats-build-XXXXXX").string();
        std::vector<char> writable(pattern.begin(), pattern.end());
        writable.push_back(0);
        const char *created = ::mkdtemp(writable.data());
        if (!created)
            throw std::runtime_error(
                "stats build: cannot create private sibling staging directory");
        q->stage_ = created;
        q->staged_index_ = q->stage_ + "/index.spqri";
        q->staged_progress_ = q->stage_ + "/progress.json";
        q->arguments_ = {argv[0],
                         "spqri-create",
                         "-g",
                         q->input_,
                         "-o",
                         q->staged_index_,
                         "-j",
                         std::to_string(q->threads_),
                         "--spqr-profile",
                         "raw",
                         "--sp-compress",
                         "on",
                         "--spqri-macro-cache",
                         "off",
                         "--partitioned-spqri-workers",
                         std::to_string(std::min<std::uint32_t>(8, q->threads_)),
                         "--force-partitioned-spqri",
                         "--progress-sidecar",
                         q->staged_progress_,
                         "--watchdog-mode",
                         mode,
                         "--watchdog-ceiling-seconds",
                         ceiling_text,
                         "--source-sha256",
                         q->source_sha_,
                         q->directed_ == "on" ? "--directed-spqr-view" : "--no-directed-spqr-view"};
        if (q->profile_ != "topology")
            q->arguments_.push_back("--spqr-haplotypes");
        if (mode == "measured")
            q->arguments_.insert(q->arguments_.end(),
                                 {"--pilot-policy-sha256", values.at("--pilot-policy-sha256")});
        for (auto &argument : q->arguments_)
            q->argv_.push_back(argument.data());
        q->argv_.push_back(nullptr);
        if (std::atexit(
                []
                {
                    delete active_build;
                    active_build = nullptr;
                }) != 0)
            throw std::runtime_error("stats build: cannot register cleanup");
        active_build = q.get();
        q->start_ = Clock::now();
        return q;
    }

    ProductionBuildRequest::~ProductionBuildRequest()
    {
        if (active_build == this)
            active_build = nullptr;
        cleanup(locks_);
        if (stage_.empty())
            return;
        if (!complete_)
        {
            std::cerr << "stats build incomplete; private staging preserved: " << stage_ << '\n';
            return;
        }
        // Remove only the three known files and never delete recursively
        ::unlink(staged_index_.c_str());
        ::unlink(staged_progress_.c_str());
        ::unlink((stage_ + "/report.json").c_str());
        ::rmdir(stage_.c_str());
    }

    bool ProductionBuildRequest::source_carriers_requested() noexcept
    {
        return active_build != nullptr && active_build->profile_ == "carriers";
    }

    void ProductionBuildRequest::finish()
    {
        const auto constructor_stop = Clock::now();
        if (build_input_identity(input_) != input_identity_)
            throw std::runtime_error("stats build: input changed during construction");
        if (fs::file_size(staged_progress_) > 1048576)
            throw std::runtime_error("stats build: oversized progress report");
        const auto snapshot = bfcore::spqr_live::read_snapshot(staged_progress_);
        if (!snapshot.completed || snapshot.operation != "spqri-create")
            throw std::runtime_error(
                "stats build: constructor progress is incomplete or has wrong operation");
        std::ifstream progress(staged_progress_, std::ios::binary);
        const std::string producer_progress((std::istreambuf_iterator<char>(progress)),
                                            std::istreambuf_iterator<char>());
        if (progress.bad() || producer_progress.empty())
            throw std::runtime_error("stats build: unreadable progress report");
        spqr_partition_index::MappedOuterV4Index index(staged_index_);
        std::ostringstream sections;
        bool first = true, happosts = false;
        for (const auto &entry : index.sections())
        {
            auto type = std::string(entry.descriptor.type.data(), entry.descriptor.type.size());
            while (!type.empty() && type.back() == '\0')
                type.pop_back();
            if (type == "TOPVIEW")
                throw std::runtime_error(
                    "stats build: persistent index unexpectedly contains TOPVIEW");
            happosts |= type == "HAPPOSTS";
            if (!first)
                sections << ',';
            first = false;
            sections << "{\"type\":" << quote(type) << ",\"bytes\":" << entry.descriptor.size
                     << '}';
        }
        if (profile_ != "topology" && !happosts)
            throw std::runtime_error(
                "stats build: requested haplotype postings section is missing");
        const auto *carrier =
            index.find_unique_section(spqr_partition_index::source_carrier_metadata_section_type);
        const bool has_carriers = profile_ == "carriers";
        if ((carrier != nullptr) != has_carriers)
            throw std::runtime_error(
                "stats build: biological evidence presence differs from request");
        if (has_carriers)
        {
            const auto payload = index.section_payload(*carrier);
            if (payload.size < 160 || std::memcmp(payload.data, "BFCARR01", 8) != 0 ||
                spqr_partition_index::MappedOuterV4Index::read_u32(payload, 8,
                                                                   "CARRMETA version") != 1 ||
                spqr_partition_index::MappedOuterV4Index::read_u32(payload, 12, "CARRMETA flags") !=
                    0 ||
                spqr_partition_index::MappedOuterV4Index::read_u32(payload, 152,
                                                                   "CARRMETA semantics") != 1)
                throw std::runtime_error("stats build: invalid biological evidence header");
            constexpr char hex[] = "0123456789abcdef";
            std::string actual;
            actual.reserve(64);
            for (std::uint64_t i = 56; i < 88; ++i)
            {
                const auto byte = payload.at(i);
                actual.push_back(hex[byte >> 4]);
                actual.push_back(hex[byte & 15]);
            }
            if (actual != source_sha_)
                throw std::runtime_error(
                    "stats build: strict source SHA256 differs from caller binding");
        }
        const auto bytes = index.file_size();
        index.close();
        build_fsync(staged_index_);
        build_fsync(staged_progress_);
        std::ostringstream json;
        json
            << std::setprecision(17)
            << "{\"schema\":\"bubblefinder.stats.production-build/v1\",\"status\":\"PASS\",\"completed\":true"
            << ",\"representation\":\"partitioned-outer-v4\",\"graph_profile\":\"raw\",\"profile\":"
            << quote(profile_)
            << ",\"directed_spqr_view_requested\":" << (directed_ == "on" ? "true" : "false")
            << ",\"source\":" << quote(input_) << ",\"source_sha256\":" << quote(source_sha_)
            << ",\"source_sha256_verified\":" << (has_carriers ? "true" : "false")
            << ",\"source_binding\":"
            << quote(
                   has_carriers
                       ? "strict-reference-source-reader-sha256;wide-and-strict-stat-identity-stable"
                       : "caller-declared-hash;stat-identity-stable")
            << ",\"biological_carrier_evidence\":" << (has_carriers ? "true" : "false")
            << ",\"output\":" << quote(output_) << ",\"progress\":" << quote(progress_)
            << ",\"artifact_bytes\":" << bytes << ",\"threads\":" << threads_
            << ",\"max_component_workers\":" << std::min<std::uint32_t>(8, threads_)
            << ",\"spqri_macro_cache\":false"
            << ",\"sections\":[" << sections.str() << ']'
            << ",\"phase_times_s\":null,\"phase_contract\":\"producer_progress-preserved;no-legacy-timer-substitution\""
            << ",\"metrics\":{\"constructor_dispatch_to_success_s\":"
            << std::chrono::duration<double>(constructor_stop - start_).count()
            << "},\"timer_contract\":\"includes-parser-constructor-and-live-progress-finish;excludes-final-outer-validation-fsync-publication\""
            << ",\"validation\":{\"outer_v4_directory_checked\":true,\"full_tree_certificate\":false,\"cross_section_fingerprints_verified\":false}"
            << ",\"contract\":{\"normal_application_dispatch\":true,\"topview_present\":false,\"bubble_answers_persisted\":false,\"retained_session\":false}"
            << ",\"producer_progress\":" << producer_progress << ",\"producer_argv\":[";
        for (std::size_t i = 0; i < arguments_.size(); ++i)
        {
            if (i)
                json << ',';
            json << quote(arguments_[i]);
        }
        json
            << "],\"publication_contract\":\"artifact-first-progress-second-report-last-no-replace;requires-successful-process-exit\"}\n";
        const auto staged_report = stage_ + "/report.json";
        write_json(staged_report, json.str());
        build_fsync(staged_report);
        missing(output_);
        missing(progress_);
        missing(report_);
        const auto publish_link = [](const std::string &from, const std::string &to)
        {
            if (::link(from.c_str(), to.c_str()) != 0)
                throw std::runtime_error("stats build: no-replace publication failed: " + to);
        };
        publish_link(staged_index_, output_);
        publish_link(staged_progress_, progress_);
        build_fsync(fs::path(output_).parent_path().string(), true);
        publish_link(staged_report, report_);
        build_fsync(fs::path(report_).parent_path().string(), true);
        complete_ = true;
        cleanup(locks_);
    }
}
