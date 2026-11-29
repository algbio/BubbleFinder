// Stats commands that need the haplotype paths of an index, the bubble files they write and the provenance of
// each bubble.

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <istream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#include "stats/haplotype_commands.hpp"
#include "batch/batch.hpp"
#include "stats/current_rss_monitor.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/top_view.hpp"
#include "util/index_haplotypes.hpp"
#include "util/spqr_rust_all.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/all_topology.hpp"
#include "stats/provenance/provenance.hpp"
#include "util/spqri_builder.hpp"
#include "util/minimality.hpp"
#include "stats/requests.hpp"
#include "io/graph_io.hpp"
#include "util/context.hpp"
#include "util/haplobubble.hpp"
#include "util/haplobubble_spqri_paths.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqr64_index_reader.hpp"

// Runs the command line tools that build and check the SPQR index files, and times each stage.
namespace bubblefinder::stats
{
    namespace
    {
        namespace fs = std::filesystem;
        using Clock = std::chrono::steady_clock;
        using Analysis = bfcore::batch::Analysis;
        std::string quote(const std::string &value)
        {
            std::ostringstream out;
            out << '"';
            for (unsigned char c : value)
            {
                if (c == '"' || c == '\\')
                    out << '\\' << char(c);
                else if (c < 32)
                    out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << unsigned(c)
                        << std::dec;
                else
                    out << char(c);
            }
            out << '"';
            return out.str();
        }
        struct Identity
        {
            struct stat value
            {
            };
            explicit Identity(const fs::path &path)
            {
                if (::stat(path.c_str(), &value) || !S_ISREG(value.st_mode))
                    throw std::invalid_argument("native query input must be a regular file");
            }
            bool operator==(const Identity &other) const
            {
                const auto &a = value;
                const auto &b = other.value;
                return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
                       a.st_mtim.tv_sec == b.st_mtim.tv_sec &&
                       a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
                       a.st_ctim.tv_sec == b.st_ctim.tv_sec &&
                       a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
            }
        };
        void absent(const fs::path &path)
        {
            struct stat value
            {
            };
            if (::lstat(path.c_str(), &value) == 0)
                throw std::invalid_argument("native query refuses existing output: " +
                                            path.string());
            if (errno != ENOENT)
                throw std::runtime_error("cannot inspect native query output");
        }
        struct Stage
        {
            fs::path path;
            explicit Stage(const fs::path &parent)
            {
                auto pattern = (parent / ".bf-stats-native-XXXXXX").string();
                if (!::mkdtemp(pattern.data()))
                    throw std::runtime_error("cannot create native query staging directory");
                path = pattern;
            }
            ~Stage()
            {
                for (const char *name : {"artifact", "artifact.partial", "report"})
                    ::unlink((path / name).c_str());
                ::rmdir(path.c_str());
            }
        };
        std::string hash_file(const fs::path &path)
        {
            std::ifstream in(path, std::ios::binary);
            if (!in)
                throw std::runtime_error("cannot hash native artifact");
            bfcore::Sha256 hash;
            std::array<char, 65536> buffer{};
            while (in)
            {
                in.read(buffer.data(), buffer.size());
                hash.update(std::string_view(buffer.data(), std::size_t(in.gcount())));
            }
            if (!in.eof())
                throw std::runtime_error("incomplete native artifact read");
            return hash.finish_hex();
        }
        double seconds(Clock::time_point start, Clock::time_point end)
        {
            return std::chrono::duration<double>(end - start).count();
        }
    }

    int maybe_run_partitioned_native_cli(int argc, char **argv)
    {
        if (argc < 3 || std::string(argv[1]) != "stats")
            return -1;
        const std::string command(argv[2]);
        if (command != "ready" && command != "query")
            return -1;
        bool selected = false;
        for (int i = 3; i + 1 < argc; ++i)
            if (std::string(argv[i]) == "--representation" &&
                std::string(argv[i + 1]) == "partitioned-outer-v4")
                selected = true;
        if (!selected)
            return -1;
        const bool query = command == "query";
        std::map<std::string, std::string> options;
        const std::set<std::string> allowed =
            query ? std::set<std::string>{"--analysis", "--representation",
                                          "--route",    "--profile",
                                          "-g",         "-o",
                                          "--report",   "-j"}
                  : std::set<std::string>{"--representation", "--route", "--profile", "-g",
                                          "--report",         "-j",      "--label"};
        for (int i = 3; i < argc; ++i)
        {
            std::string key(argv[i]);
            if (key == "--input")
                key = "-g";
            else if (key == "--output")
                key = "-o";
            else if (key == "--threads")
                key = "-j";
            if (!query && key == "-o")
                key = "--report";
            if (!allowed.count(key) || i + 1 >= argc || options.count(key))
                throw std::invalid_argument("partitioned stats: invalid/repeated option " + key);
            options.emplace(key, argv[++i]);
        }
        for (const char *key : {"--representation", "--route", "-g", "--report"})
            if (!options.count(key) || options.at(key).empty())
                throw std::invalid_argument(std::string("partitioned stats requires ") + key);
        if (options.at("--representation") != "partitioned-outer-v4" ||
            options.at("--route") != "index")
            throw std::invalid_argument(
                "partitioned stats supports only partitioned-outer-v4 --route index; no source fallback");
        if (query && (!options.count("--analysis") || !options.count("-o") ||
                      options.at("-o").empty() || !options.count("--profile")))
            throw std::invalid_argument(
                "partitioned stats query requires --analysis, --profile and -o");
        const std::string analysis = query ? options.at("--analysis") : "";
        const bool factor_artifact =
            analysis == "reported-spqr-sites" || analysis == "haplotype-classification";
        const bool haplotype_artifact = analysis == "haplotype-classification";
        if (query && analysis != "snarls" && analysis != "superbubbles" &&
            analysis != "ultrabubbles" && !factor_artifact)
            throw std::invalid_argument("partitioned stats: unsupported native analysis");
        const std::string profile =
            options.count("--profile") ? options.at("--profile") : "topology";
        if (profile != "topology" && profile != "haplotypes")
            throw std::invalid_argument("partitioned stats: unknown profile");
        if (haplotype_artifact && profile != "haplotypes")
            throw std::invalid_argument("haplotype-classification requires the haplotypes profile");
        std::uint32_t workers = 1;
        if (options.count("-j"))
        {
            const auto &s = options.at("-j");
            const auto parsed = std::from_chars(s.data(), s.data() + s.size(), workers);
            if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() || workers == 0 ||
                workers > std::uint32_t(std::numeric_limits<int>::max()))
                throw std::invalid_argument("partitioned stats: invalid worker count");
        }
        const auto input = fs::canonical(options.at("-g"));
        if (input.extension() != ".spqri")
            throw std::invalid_argument("partitioned stats index input requires .spqri");
        const Identity before(input);
        const auto report = fs::absolute(options.at("--report")).lexically_normal();
        secure_temp::PrivateDirectory report_dir(report.parent_path().string(),
                                                 "partitioned stats report");
        fs::path output;
        if (query)
        {
            output = fs::absolute(options.at("-o")).lexically_normal();
            secure_temp::PrivateDirectory output_dir(output.parent_path().string(),
                                                     "partitioned stats output");
            if (report_dir.path() != output_dir.path() || report.filename() == output.filename())
                throw std::invalid_argument(
                    "partitioned query output/report must be distinct siblings");
            absent(output);
        }
        absent(report);
        Stage stage(report_dir.path());
        spqr_set_thread_count(workers);
        const auto started = Clock::now();
        CurrentRssMonitor preparation_sampler;
        auto mapped = std::make_unique<spqr_partition_index::MappedPartitionViews>(input.string());
        namespace spi = spqr_partition_index;
        const auto &outer = mapped->index();
        // Map the whole file but check only its list of sections
        // Each query checks the parts it reads
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            throw std::invalid_argument("partitioned stats requires raw, not oriented, shards");
        if (const auto *section = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto raw = outer.section_payload(*section);
            if (raw.size != 3u || std::memcmp(raw.data, "raw", 3u) != 0)
                throw std::invalid_argument("partitioned stats requires the raw graph profile");
        }
        if (!outer.find_unique_section(spi::global_node_names_section_type))
            throw std::invalid_argument("partitioned stats requires GLOBNAME");
        if (profile == "haplotypes" &&
            !outer.find_unique_section(spi::haplotype_postings_section_type))
            throw std::invalid_argument(
                "partitioned stats haplotypes profile requires haplotype postings");
        std::uint64_t wide_payload_shards = 0;
        for (std::uint64_t shard = 0; shard < mapped->shard_count(); ++shard)
        {
            const bool tree = mapped->find_spqr_view_section(shard) != nullptr;
            const bool topology = mapped->find_topology_section(shard) != nullptr;
            if (tree && topology)
                continue;
            // Index parts with 64 bit ids store graph and tree in one section, not in two 32 bit sections
            if (tree || topology)
                throw std::invalid_argument(
                    "partitioned stats: incomplete u32 structural directory");
            const auto payload = outer.shard_payload(shard);
            const auto envelope = spi::bind_wide_spqr_envelope(payload.data, payload.size);
            const auto &counts = outer.shard(shard).descriptor.counts;
            if (envelope.source_nodes != counts.nodes || envelope.source_edges != counts.edges ||
                counts.blocks != 1 || !outer.find_unique_section(spi::block_cut_section_type))
                throw std::invalid_argument(
                    "partitioned stats: wide shard envelope/count mismatch");
            ++wide_payload_shards;
        }
        // Indexes with 64 bit ids are allowed. Each analysis checks it can handle them before writing
        const auto preparation_end = Clock::now();
        const auto preparation_peak = preparation_sampler.finish();
        const auto shard_count = mapped->shard_count();
        const auto input_bytes = outer.file_size();
        double combined_seconds = 0;
        double factor_analysis_seconds = 0, factor_write_seconds = 0;
        std::uint64_t rows = 0, query_peak = 0;
        if (query)
        {
            const auto query_start = Clock::now();
            CurrentRssMonitor query_sampler;
            const auto artifact_path = (stage.path / "artifact").string();
            if (factor_artifact)
            {
                const auto analysis_start = Clock::now();
                auto artifact = [&]
                {
                    const auto factors = extract_partition_native_factors(*mapped, workers);
                    const auto evidence = haplotype_artifact
                                              ? partition_native_haplotype_evidence(*mapped)
                                              : haplobubble::CompactEvidence{};
                    return bfcore::batch::execute_native_factor_analysis(
                        haplotype_artifact ? Analysis::HaplotypeClassification
                                           : Analysis::ReportedSpqrSites,
                        factors, evidence);
                }();
                const auto analysis_end = Clock::now();
                artifact->publish(stage.path / "artifact");
                const auto write_end = Clock::now();
                factor_analysis_seconds = seconds(analysis_start, analysis_end);
                factor_write_seconds = seconds(analysis_end, write_end);
            }
            else if (analysis == "ultrabubbles")
                rows = haplobubble::reload_spqr_ultrabubbles_to_tsv(*mapped, artifact_path, false,
                                                                    workers);
            else
            {
                const auto count = analysis == "snarls"
                                       ? haplobubble::try_reload_spqr_snarls(*mapped, artifact_path,
                                                                             false, workers)
                                       : haplobubble::try_reload_spqr_superbubbles(
                                             *mapped, artifact_path, workers, false);
                if (!count)
                    throw std::runtime_error(
                        "partitioned query structural capability unavailable; no path fallback");
                rows = *count;
            }
            combined_seconds = seconds(query_start, Clock::now());
            query_peak = query_sampler.finish();
        }
        mapped.reset();
        if (!(before == Identity(input)))
            throw std::runtime_error("partitioned stats input changed");
        std::ofstream receipt(stage.path / "report", std::ios::binary);
        receipt
            << std::setprecision(17) << "{\"schema\":"
            << quote(query ? "bubblefinder-stats-partitioned-query/1"
                           : "bubblefinder-stats-partitioned-ready/1")
            << ",\"completed\":true,\"representation\":\"partitioned-outer-v4\",\"route\":\"index\",\"input\":"
            << quote(input.string()) << ",\"profile\":" << quote(profile)
            << ",\"threads\":" << workers
            << ",\"ready_contract\":\"partitioned-outer-v4-mmap-owner-and-structural-directory/1\""
            << ",\"input_bytes\":" << input_bytes << ",\"shards\":" << shard_count
            << ",\"wide_payload_shards\":" << wide_payload_shards;
        if (options.count("--label"))
            receipt << ",\"label\":" << quote(options.at("--label"));
        if (query)
            receipt << ",\"analysis\":" << quote(analysis)
                    << ",\"output\":" << quote(output.string()) << ",\"artifact_format\":"
                    << quote(haplotype_artifact ? "pair-index-v1-native-only-path-instances"
                             : factor_artifact  ? "native-reported-sites-json/1"
                                                : "ordinary-topology-output")
                    << ",\"artifact_bytes\":" << fs::file_size(stage.path / "artifact")
                    << ",\"artifact_sha256\":" << quote(hash_file(stage.path / "artifact"));
        if (query && !factor_artifact)
            receipt << ",\"emitted_rows\":" << rows;
        if (factor_artifact)
            receipt
                << ",\"native_factors\":\"occurrences-with-sparse-trivial-exceptions;no-raw-separator-union\"";
        if (haplotype_artifact)
            receipt
                << ",\"evidence_unit\":\"stored-sample-haplotype-first-groups-or-physical-singletons\""
                << ",\"evidence_group_eligibility\":\"all-fragments-AND\",\"evidence_visits\":\"concatenated-with-multivisits\",\"carriers_used\":false";
        receipt << ",\"metrics\":{\"preparation_time_s\":" << seconds(started, preparation_end)
                << ",\"preparation_sampled_peak_rss_bytes\":" << preparation_peak;
        if (query)
        {
            if (factor_artifact)
                receipt << ",\"analysis_time_s\":" << factor_analysis_seconds
                        << ",\"write_time_s\":" << factor_write_seconds;
            else
                receipt << ",\"analysis_time_s\":null,\"write_time_s\":null";
            receipt << ",\"analysis_and_output_time_s\":" << combined_seconds
                    << ",\"analysis_and_output_sampled_peak_rss_bytes\":" << query_peak;
        }
        receipt
            << ",\"complete_before_report_s\":" << seconds(started, Clock::now())
            << "},\"contract\":{\"single_independent_request\":true,\"retained_session\":false,\"structural_owner_opens\":1,"
               "\"preparation_scope\":\"whole_file_mmap_and_structural_directory_only\",\"all_tree_sections_retained\":true,"
               "\"query_bindings_validated_in_preparation\":false,\"source_reread\":false,\"spqr_rebuild\":false,"
               "\"persisted_bubble_answers_read\":false,\"result_index_retained_in_ready\":false,"
               "\"analysis_includes_disposable_view_binding\":true,\"query_includes_output\":true,"
            << "\"analysis_write_split_available\":" << (factor_artifact ? "true" : "false")
            << ",\"result_index_created\":" << (haplotype_artifact ? "true" : "false")
            << ",\"result_index_role\":"
            << quote(haplotype_artifact ? "requested-output-artifact-only" : "none")
            << ",\"hashing_in_query_timer\":false,"
               "\"private_output_publication_in_query_timer\":true,\"final_publication_in_query_timer\":false,"
               "\"include_trivial\":false,\"superbubbles_semantics\":\"ordinary_bidirected\",\"ultrabubbles_algorithm\":\"spqr\","
               "\"rss_peak_method\":\"sampled_current_rss_1ms_lower_bound\"}}\n";
        receipt.close();
        if (!receipt)
            throw std::runtime_error("cannot finish partitioned stats receipt");
        absent(report);
        if (query)
        {
            absent(output);
            if (::link((stage.path / "artifact").c_str(), output.c_str()))
                throw std::runtime_error(
                    "cannot publish partitioned query artifact without replacement");
        }
        // The report is written last. On failure the output stays without a report
        if (::link((stage.path / "report").c_str(), report.c_str()))
            throw std::runtime_error("cannot publish partitioned stats report without replacement");
        return 0;
    }

    int maybe_run_native_artifact_cli(int argc, char **argv, const NativeReadyFactory &prepare,
                                      const std::function<void()> &solve)
    {
        if (argc < 3 || std::string(argv[1]) != "stats" || std::string(argv[2]) != "query")
            return -1;
        bool selected = false;
        for (int i = 3; i < argc; ++i)
        {
            const std::string arg(argv[i]);
            selected |= arg == "--representation" ||
                        (arg == "--analysis" && i + 1 < argc &&
                         (std::string(argv[i + 1]) == "reported-spqr-sites" ||
                          std::string(argv[i + 1]) == "haplotype-classification"));
        }
        if (!selected)
            return -1;
        std::map<std::string, std::string> options;
        const std::set<std::string> allowed{
            "--analysis", "--representation", "--route", "--profile", "-g", "-o", "--report", "-j"};
        for (int i = 3; i < argc; ++i)
        {
            std::string key(argv[i]);
            if (key == "--input")
                key = "-g";
            else if (key == "--output")
                key = "-o";
            else if (key == "--threads")
                key = "-j";
            if (!allowed.count(key) || i + 1 >= argc || options.count(key))
                throw std::invalid_argument("native stats query: invalid/repeated option " + key);
            options.emplace(key, argv[++i]);
        }
        for (const char *key :
             {"--analysis", "--representation", "--route", "--profile", "-g", "-o", "--report"})
            if (!options.count(key) || options.at(key).empty())
                throw std::invalid_argument(std::string("native stats query requires ") + key);
        if (options.at("--representation") != "raw-monolithic")
            throw std::invalid_argument("unsupported native query representation");
        const std::map<std::string, Analysis> analyses{
            {"snarls", Analysis::Snarls},
            {"superbubbles", Analysis::Superbubbles},
            {"ultrabubbles", Analysis::Ultrabubbles},
            {"reported-spqr-sites", Analysis::ReportedSpqrSites},
            {"haplotype-classification", Analysis::HaplotypeClassification}};
        const auto item = analyses.find(options.at("--analysis"));
        if (item == analyses.end())
            throw std::invalid_argument("unsupported raw-monolithic analysis");
        const auto route = options.at("--route");
        if (route != "source" && route != "index")
            throw std::invalid_argument("native query route must be source or index");
        const auto profile = options.at("--profile");
        if (profile != "topology" && profile != "haplotypes")
            throw std::invalid_argument("unknown native query profile");
        if (item->second == Analysis::HaplotypeClassification && profile != "haplotypes")
            throw std::invalid_argument("haplotype-classification requires the haplotypes profile");
        ReadyRequest request;
        request.input = fs::canonical(options.at("-g")).string();
        request.haplotypes = profile == "haplotypes";
        if ((route == "index") != (fs::path(request.input).extension() == ".spqri"))
            throw std::invalid_argument("native query route disagrees with input format");
        if (options.count("-j"))
        {
            const auto &s = options.at("-j");
            const auto parsed = std::from_chars(s.data(), s.data() + s.size(), request.threads);
            if (parsed.ec != std::errc{} || parsed.ptr != s.data() + s.size() ||
                request.threads == 0 ||
                request.threads > std::uint32_t(std::numeric_limits<int>::max()))
                throw std::invalid_argument("invalid native query worker count");
        }
        const Identity before(request.input);
        const auto output = fs::absolute(options.at("-o")).lexically_normal();
        const auto report = fs::absolute(options.at("--report")).lexically_normal();
        secure_temp::PrivateDirectory output_dir(output.parent_path().string(),
                                                 "native query output");
        secure_temp::PrivateDirectory report_dir(report.parent_path().string(),
                                                 "native query report");
        if (output_dir.path() != report_dir.path() || output.filename() == report.filename())
            throw std::invalid_argument("native query output/report must be distinct siblings");
        absent(output);
        absent(report);
        Stage stage(output_dir.path());
        request.report = (stage.path / "report").string();
        const auto started = Clock::now();
        auto state = prepare(request);
        const bool loaded = state.route == bfcore::ready_state::Route::SpqriLoad;
        if ((route == "index") != loaded || !state.index)
            throw std::runtime_error("native query prepared the wrong route");
        const auto measurement = state.measurement;
        const auto analysis_start = Clock::now();
        auto artifact = bfcore::batch::execute_native_analysis(item->second, std::move(state.index),
                                                               request.threads, solve);
        const auto analysis_end = Clock::now();
        artifact->publish(stage.path / "artifact");
        const auto write_end = Clock::now();
        artifact.reset();
        if (!(before == Identity(request.input)))
            throw std::runtime_error("native query input changed");
        const auto bytes = fs::file_size(stage.path / "artifact");
        const auto digest = hash_file(stage.path / "artifact");
        std::ofstream receipt(stage.path / "report", std::ios::binary);
        receipt
            << std::setprecision(17)
            << "{\"schema\":\"bubblefinder-stats-native-query/1\",\"completed\":true,\"analysis\":"
            << quote(item->first) << ",\"input\":" << quote(request.input)
            << ",\"output\":" << quote(output.string()) << ",\"route\":" << quote(route)
            << ",\"profile\":" << quote(profile) << ",\"threads\":" << request.threads
            << ",\"ready_contract\":\"raw-monolithic-indexed-spqr-tree/1\",\"artifact_sha256\":"
            << quote(digest) << ",\"artifact_bytes\":" << bytes << ",\"artifact_format\":"
            << quote(item->second == Analysis::HaplotypeClassification
                         ? "pair-index-v1-native-only-path-instances"
                     : item->second == Analysis::ReportedSpqrSites ? "native-reported-sites-json/1"
                                                                   : "ordinary-topology-output")
            << ",\"metrics\":{\"preparation_time_s\":" << double(measurement.wall_ns) / 1e9
            << ",\"analysis_time_s\":" << seconds(analysis_start, analysis_end)
            << ",\"write_time_s\":" << seconds(analysis_end, write_end)
            << ",\"complete_before_report_s\":" << seconds(started, Clock::now())
            << ",\"preparation_sampled_peak_rss_bytes\":"
            << measurement.sampled_peak_current_rss_bytes
            << "},\"contract\":{\"single_independent_request\":true,\"bubble_answers_persisted_in_index\":false,\"retained_session\":false,"
               "\"analysis_includes_disposable_view_materialization\":true,\"hashing_in_analysis_timer\":false,\"publication_in_write_timer\":false}}\n";
        receipt.close();
        if (!receipt)
            throw std::runtime_error("cannot finish native query receipt");
        absent(output);
        absent(report);
        if (::link((stage.path / "artifact").c_str(), output.c_str()))
            throw std::runtime_error("cannot publish native artifact without replacement");
        // Write the report last, since it marks success.
        // If that fails, the result file stays without a report
        if (::link((stage.path / "report").c_str(), report.c_str()))
            throw std::runtime_error("native artifact published, report publication failed");
        return 0;
    }

    // Command line part that builds the class index and exports the pair results.
    // It reads the index, solves the bubbles and writes the output files.
    namespace
    {
        namespace p = provenance;
        namespace fs = std::filesystem;

        void require_identifier(const std::string &value, const char *name)
        {
            if (value.empty() || value.find_first_of("\t\r\n") != std::string::npos ||
                value.find('\0') != std::string::npos)
                throw std::invalid_argument(std::string(name) + " must be a nonempty identifier");
            (void)p::json_string(value);
        }
        void require_hash(const std::string &value, const char *name)
        {
            if (value.size() != 64u ||
                !std::all_of(value.begin(), value.end(), [](unsigned char c)
                             { return (c >= 'a' && c <= 'f') || (c >= '0' && c <= '9'); }))
                throw std::invalid_argument(std::string(name) + " must be a lowercase SHA-256");
        }
        struct FileStamp
        {
            struct stat value
            {
            };
            explicit FileStamp(const fs::path &path)
            {
                if (::stat(path.c_str(), &value) != 0 || !S_ISREG(value.st_mode))
                    throw std::invalid_argument(
                        "source or mapping is not a readable regular file: " + path.string());
            }
            void require_unchanged(const fs::path &path) const
            {
                const FileStamp after(path);
                const auto &a = value;
                const auto &b = after.value;
                if (a.st_dev != b.st_dev || a.st_ino != b.st_ino || a.st_size != b.st_size ||
                    a.st_mtim.tv_sec != b.st_mtim.tv_sec ||
                    a.st_mtim.tv_nsec != b.st_mtim.tv_nsec ||
                    a.st_ctim.tv_sec != b.st_ctim.tv_sec || a.st_ctim.tv_nsec != b.st_ctim.tv_nsec)
                    throw std::runtime_error("bound source changed during stats export: " +
                                             path.string());
            }
        };
        void validate_options(const ProvenanceExportOptions &options)
        {
            if (options.source.empty() || options.mapping.empty() ||
                options.output_directory.empty() || options.staging_parent.empty())
                throw std::invalid_argument(
                    "source, mapping, output and staging paths are required");
            require_identifier(options.binding.dataset_id, "dataset_id");
            require_identifier(options.binding.physical_input_id, "physical_input_id");
            if (options.binding.candidate_universe != provenance_candidate_universe &&
                options.binding.candidate_universe != current_all_candidate_universe)
                throw std::invalid_argument("unsupported stats candidate universe");
            p::validate_mapping_policy({options.binding.biological_release,
                                        options.binding.cohort_id,
                                        options.binding.required_haplotype_slots});
            require_hash(options.source_sha256, "source_sha256");
            require_hash(options.mapping_sha256, "mapping_sha256");
            if (options.threads == 0u || options.threads > static_cast<unsigned>(INT_MAX))
                throw std::invalid_argument("threads must be in [1, INT_MAX]");
            std::set<std::string> names;
            for (const auto *name : {&options.names.sites, &options.names.native_regions,
                                     &options.names.haplotype_traversals, &options.names.receipt})
            {
                require_identifier(*name, "bundle member name");
                if (*name == "." || *name == ".." ||
                    name->find_first_of("/\\") != std::string::npos || !names.insert(*name).second)
                    throw std::invalid_argument(
                        "bundle names must be distinct single filename components");
            }
            const auto leaf = options.output_directory.filename().string();
            if (leaf.empty() || leaf == "." || leaf == "..")
                throw std::invalid_argument("output must name a fresh directory");
            struct stat target
            {
            };
            if (::lstat(options.output_directory.c_str(), &target) == 0)
                throw std::invalid_argument("stats output already exists: " +
                                            options.output_directory.string());
            if (errno != ENOENT)
                throw std::runtime_error("cannot inspect stats output");
            const auto parent = options.output_directory.has_parent_path()
                                    ? options.output_directory.parent_path()
                                    : fs::path(".");
            struct stat output_parent
            {
            }, staging{};
            if (::stat(parent.c_str(), &output_parent) != 0 || !S_ISDIR(output_parent.st_mode) ||
                ::stat(options.staging_parent.c_str(), &staging) != 0 || !S_ISDIR(staging.st_mode))
                throw std::invalid_argument(
                    "output parent and staging parent must already be directories");
            if (output_parent.st_dev != staging.st_dev)
                throw std::invalid_argument("output and staging parents must be on one filesystem");
            struct statfs output_fs
            {
            }, staging_fs{};
            if (::statfs(parent.c_str(), &output_fs) != 0 ||
                ::statfs(options.staging_parent.c_str(), &staging_fs) != 0)
                throw std::runtime_error("cannot inspect stats publication filesystem");
            constexpr long lustre_magic = 0x0bd00bd0;
            if (output_fs.f_type == lustre_magic || staging_fs.f_type == lustre_magic)
                throw std::invalid_argument("stats publication staging must be non-Lustre");
            (void)FileStamp(options.source);
            (void)FileStamp(options.mapping);
        }
        std::string context_path_name(const InputHaplotypePath &path)
        {
            if (path.kind == 'P')
                return path.name;
            if (path.kind != 'W' || path.sample.empty() || path.locus.empty() ||
                path.haplotype == std::numeric_limits<std::uint64_t>::max())
                throw std::invalid_argument("Context contains an invalid physical P/W path");
            return path.sample + "#" + std::to_string(path.haplotype) + "#" + path.locus;
        }
        struct RootPolicyScope
        {
            std::uint8_t saved = ::spqr_get_canonicalize_root_enabled();
            ~RootPolicyScope() { ::spqr_set_canonicalize_root_enabled(saved); }
        };

        using StatsClock = std::chrono::steady_clock;
        double phase_seconds(StatsClock::time_point begin, StatsClock::time_point end)
        {
            return std::chrono::duration<double>(end - begin).count();
        }
        struct NativeSolvePhases
        {
            double graph_read_s = 0, native_solve_s = 0;
        };

        template <class Consume>
        auto with_native_source_solve(
            const fs::path &source, const fs::path &output, unsigned threads,
            const std::function<void()> &solve_native, Consume &&consume,
            NativeSolvePhases *phases = nullptr,
            Context::SpCompressMode mode = Context::SpCompressMode::MacroDirect,
            bool index_input = false, const std::function<void(const Context &)> &after_load = {})
        {
            if (!solve_native)
                throw std::invalid_argument("production native solver callback is required");
            Context context;
            context.bubbleType = Context::BubbleType::SNARL;
            context.strictBubbleMode = Context::StrictBubbleMode::None;
            context.spCompressMode = mode;
            context.skipCanonicalizeRoot = true;
            context.includeTrivial = true; // keep all factors, the output is filtered later
            context.spqrHaplotypes = true;
            context.inputFormat =
                index_input ? Context::InputFormat::SpqrIndex : Context::InputFormat::Gfa;
            context.compression = Context::Compression::None;
            context.gfaInput = !index_input;
            context.graphPath = source.string();
            context.outputPath = output.string();
            context.threads = threads;
            context.threadsExplicit = true;
            context.statsProvenanceExport = true;
            ContextOverride context_scope(context);
            RootPolicyScope root_scope;
            p::NativeProvenanceCollector collector;
            const auto graph_begin = StatsClock::now();
            if (GraphIO::readGraphDynamic())
                throw std::invalid_argument(
                    "stats export requires the source-owned u32 native graph route");
            const auto graph_end = StatsClock::now();
            if (index_input && (!context.spqrIndexInputLoaded || !context.spqrIndex ||
                                !spqr_index::graph_profile_is_raw(context.spqrIndex->graph_view)))
                throw std::invalid_argument(
                    "classes index route requires a loaded raw monolithic index");
            if (after_load)
                after_load(context);
            const auto solve_begin = StatsClock::now();
            solve_native();
            const auto solve_end = StatsClock::now();
            if (phases)
            {
                phases->graph_read_s = phase_seconds(graph_begin, graph_end);
                phases->native_solve_s = phase_seconds(solve_begin, solve_end);
            }
            if (!context.statsProvenanceSolverEntered || !context.fastSnarlPairsEnabled ||
                context.fastTwoSepPairsEnabled || !context.fastTwoSepPairs.empty())
                throw std::runtime_error(
                    "production stats-native solve evidence is absent or mixed with strict all");
            return consume(context, collector);
        }

        namespace ci = class_index_v2;

        // Reuse the path decoder, but keep the sample and haplotype data, not just path ids
        std::vector<p::source::Path>
        class_paths_from_index(const spqr_index::IndexedSpqrTree &index)
        {
            haplobubble::validate_spqri_haplotype_topology(index);
            std::uint64_t next_step = 0;
            for (const auto &record : index.haplotype_paths)
            {
                if ((record.sense != 1 && record.sense != 2) ||
                    record.sample == spqr_index::invalid_id ||
                    record.haplotype == spqr_index::invalid_u64 || record.reserved != 0 ||
                    (record.flags & ~spqr_index::haplotype_path_known_flags) != 0 ||
                    record.step_begin != next_step || record.step_begin >= record.step_end ||
                    record.step_end > index.haplotype_steps.size())
                    throw std::invalid_argument(
                        "classes index has incomplete or invalid carrier/path metadata");
                const auto sample = index.name(record.sample);
                if (sample.empty() || sample == "." || sample == "*")
                    throw std::invalid_argument("classes index has no biological carrier sample");
                next_step = record.step_end;
            }
            if (next_step != index.haplotype_steps.size())
                throw std::invalid_argument("classes index contains uncovered path steps");
            for (const auto &step : index.haplotype_steps)
                if (step.reserved[0] || step.reserved[1] || step.reserved[2])
                    throw std::invalid_argument("classes index has unknown path-step flags");
            auto named = haplobubble::paths_from_spqri(index);
            std::vector<p::source::Path> result;
            result.reserve(named.size());
            for (std::size_t i = 0; i < named.size(); ++i)
            {
                auto &input = named[i];
                p::source::Path path;
                path.source_record_ordinal = input.source_record_ordinal;
                path.source_thread_id = std::move(input.source_thread_id);
                path.name = std::move(input.name);
                path.sample = std::move(input.sample);
                path.haplotype = std::move(input.haplotype);
                path.contig = std::move(input.contig);
                path.eligible =
                    !(index.haplotype_paths[i].flags & spqr_index::haplotype_path_ineligible_flag);
                path.endpoints.reserve(input.endpoints.size());
                for (auto &endpoint : input.endpoints)
                    path.endpoints.push_back({std::move(endpoint.name), endpoint.reverse});
                result.push_back(std::move(path));
            }
            return result;
        }

        namespace spi = spqr_partition_index;
        namespace st = haplobubble::spqr_topology;
        namespace sv = spi::spqr_view;
        namespace tv = spi::topology_view;

        // Reads one section of the memory mapped index in place, with no reopen and no copy
        class ClassMappedStream final : public std::streambuf
        {
          public:
            explicit ClassMappedStream(spi::MappedOuterV4Index::ByteSpan bytes)
            {
                if (bytes.size >
                        static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) ||
                    (bytes.size && bytes.data == nullptr))
                    throw std::invalid_argument("classes mapped section range");
                auto *begin = const_cast<char *>(reinterpret_cast<const char *>(bytes.data));
                setg(begin, begin, begin == nullptr ? nullptr : begin + bytes.size);
            }
        };
        spi::SourceCarrierDigest class_digest(const std::string &hex)
        {
            require_hash(hex, "classes digest");
            spi::SourceCarrierDigest result{};
            const auto digit = [](char c) -> unsigned { return c <= '9' ? c - '0' : c - 'a' + 10; };
            for (std::size_t i = 0; i != result.size(); ++i)
                result[i] =
                    static_cast<std::uint8_t>((digit(hex[2 * i]) << 4) | digit(hex[2 * i + 1]));
            return result;
        }
        std::string class_name(const spi::MappedGlobalNodeNamesView &names, std::uint64_t node)
        {
            const auto name = names.name(node);
            return name.is_numeric() ? std::to_string(name.numeric_value())
                                     : std::string(name.string_view_value());
        }
        struct PartitionClassCounters
        {
            std::uint64_t shards = 0, raw_blocks = 0, raw_tree_blocks = 0, raw_tree_nodes = 0;
            std::uint64_t directed_tree_blocks = 0, parent_arc_occurrences = 0;
            std::uint64_t raw_factors_before_unique = 0, native_pair_occurrences = 0,
                          native_cut_cliques = 0;
        };
        struct PartitionClassEvidence
        {
            spi::MappedGlobalNodeNamesView names;
            spi::GlobalHaplotypes physical;
            spi::SourceCarrierMetadata carriers;
        };
        PartitionClassEvidence
        bind_partition_class_evidence(const spi::MappedPartitionViews &mapped,
                                      const std::string &source_sha256)
        {
            const auto &outer = mapped.index();
            const auto section = [&](const spi::SectionType &type)
            {
                const auto *found = outer.find_unique_section(type);
                if (!found)
                    throw std::invalid_argument(
                        "classes partitioned index lacks GLOBNAME/GLOBHAPS/CARRMETA biological evidence");
                return outer.section_payload(*found);
            };
            const auto name_bytes = section(spi::global_node_names_section_type);
            const auto path_bytes = section(spi::global_haplotypes_section_type);
            const auto carrier_bytes = section(spi::source_carrier_metadata_section_type);
            PartitionClassEvidence result;
            result.names = spi::MappedGlobalNodeNamesView::bind_shallow(name_bytes);
            if (result.names.count() > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument(
                    "historical classes require the u32 source node namespace");
            if (result.names.count() != outer.global_counts().nodes)
                throw std::invalid_argument("classes GLOBNAME/global node count mismatch");
            ClassMappedStream path_buffer(path_bytes);
            std::istream path_input(&path_buffer);
            result.physical = spi::GlobalHaplotypes::read(path_input, path_bytes.size);
            if (!result.physical.has_explicit_eligibility() ||
                result.physical.graph_nodes != result.names.count())
                throw std::invalid_argument(
                    "classes require explicit GLOBHAPS eligibility and exact names");
            spi::SourceCarrierBindings expected;
            expected.source_sha256 = class_digest(source_sha256);
            expected.globname_sha256 = class_digest(
                bfcore::sha256_hex(std::string_view(reinterpret_cast<const char *>(name_bytes.data),
                                                    static_cast<std::size_t>(name_bytes.size))));
            expected.globhaps_sha256 = class_digest(
                bfcore::sha256_hex(std::string_view(reinterpret_cast<const char *>(path_bytes.data),
                                                    static_cast<std::size_t>(path_bytes.size))));
            expected.graph_nodes = result.physical.graph_nodes;
            expected.physical_records = result.physical.paths.size();
            expected.source_steps = result.physical.steps.size();
            for (const auto &path : result.physical.paths)
                if (!path.eligible)
                    ++expected.excluded_records;
            ClassMappedStream carrier_buffer(carrier_bytes);
            std::istream carrier_input(&carrier_buffer);
            result.carriers =
                spi::read_source_carrier_metadata(carrier_input, carrier_bytes.size, expected);
            return result;
        }

        // Keeps every reported pair and clique in order, simple pairs first, then big cut vertex cliques
        class PartitionClassNativeSink final : public st::RawTopologySink,
                                               public st::SignedRawSnarlSink
        {
          public:
            explicit PartitionClassNativeSink(const spi::MappedGlobalNodeNamesView &names)
                : names_(names)
            {
            }
            std::vector<ci::NativeClique> pairs, cliques;
            st::SignedRawSnarlSink *signed_snarl_sink() noexcept override { return this; }
            bool legacy_loop_triviality() const noexcept override { return true; }
            bool wants_clique_occurrences() const noexcept override { return true; }
            // accepts_known_p is not overridden and stays false, so every occurrence is kept
            void push_pair(const st::RawTopologyPair &pair) override { st::require_valid(pair); }
            void push_clique(const st::RawTopologyCliqueView &clique) override
            {
                st::require_valid(clique);
            }
            void push_snarl(std::uint64_t a, std::uint8_t sa, std::uint64_t b, std::uint8_t sb,
                            bool nontrivial, std::uint32_t, std::uint32_t) override
            {
                if (a >= names_.count() || b >= names_.count() || sa > 1 || sb > 1)
                    throw std::invalid_argument("classes native signed endpoint");
                // Same order as pack_fast_snarl_pair_key, not name order
                if (std::make_pair(b, sb) < std::make_pair(a, sa))
                {
                    std::swap(a, b);
                    std::swap(sa, sb);
                }
                ci::NativeClique result;
                result.sides = {{class_name(names_, a), sa != 0}, {class_name(names_, b), sb != 0}};
                if (result.sides[0].name == "_trash" || result.sides[1].name == "_trash")
                    return;
                result.default_nontrivial = true;
                // Two ends with the same name are never marked trivial (as in append_trivial_pairs)
                if (!nontrivial && result.sides[0].name != result.sides[1].name)
                    result.trivial_pairs.emplace_back(0, 1);
                pairs.push_back(std::move(result));
            }
            void push_snarl_clique(const st::SignedRawSnarlSide *sides,
                                   std::uint64_t count) override
            {
                if (!sides || count < 2 || count > std::numeric_limits<std::size_t>::max())
                    throw std::invalid_argument("classes native clique span");
                ci::NativeClique result;
                std::vector<st::SignedRawSnarlSide> kept;
                kept.reserve(static_cast<std::size_t>(count));
                result.sides.reserve(static_cast<std::size_t>(count));
                for (std::uint64_t i = 0; i != count; ++i)
                {
                    const auto &side = sides[i];
                    if (side.raw_node >= names_.count() || side.sign > 1 ||
                        side.local_node == tv::invalid_id)
                        throw std::invalid_argument("classes CUT signed endpoint");
                    auto name = class_name(names_, side.raw_node);
                    if (name == "_trash")
                        continue;
                    kept.push_back(side);
                    result.sides.push_back({std::move(name), side.sign != 0});
                }
                if (kept.size() < 2)
                    return;
                if (kept.size() == 2)
                {
                    const bool nontrivial = kept[0].unique_neighbor != kept[1].local_node ||
                                            kept[1].unique_neighbor != kept[0].local_node;
                    push_snarl(kept[0].raw_node, kept[0].sign, kept[1].raw_node, kept[1].sign,
                               nontrivial, kept[0].local_node, kept[1].local_node);
                    return;
                }
                // Same lookup and loop order as append_trivial_pairs
                std::unordered_map<std::uint64_t, std::size_t> first_position;
                first_position.reserve(kept.size());
                for (std::size_t i = 0; i != kept.size(); ++i)
                    first_position.emplace((std::uint64_t{kept[i].local_node} << 1) | kept[i].sign,
                                           i);
                for (std::size_t left = 0; left != kept.size(); ++left)
                {
                    const auto neighbor = kept[left].unique_neighbor;
                    if (neighbor == tv::invalid_id)
                        continue;
                    for (std::uint8_t sign = 0; sign != 2; ++sign)
                    {
                        const auto found =
                            first_position.find((std::uint64_t{neighbor} << 1) | sign);
                        if (found == first_position.end() || found->second <= left)
                            continue;
                        const auto right = found->second;
                        if (result.sides[left].name == result.sides[right].name ||
                            kept[right].unique_neighbor != kept[left].local_node)
                            continue;
                        result.trivial_pairs.emplace_back(left, right);
                    }
                }
                cliques.push_back(std::move(result));
            }

          private:
            const spi::MappedGlobalNodeNamesView &names_;
        };

        sv::BorrowedSpqrTree
        require_partition_class_tree(const spi::MappedPartitionViews::ShardViews &bound,
                                     const tv::TopologyBlockRecord &block)
        {
            const auto stored = bound.spqr.find_block(block.block);
            if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                stored.traversal_preorder().empty() || stored.traversal_postorder().empty())
                throw std::invalid_argument(
                    "classes require complete raw SPQR with persisted navigation");
            auto tree = sv::BorrowedSpqrTree::bind(stored);
            if (!tree.has_transient_parent_edges() || !tree.has_s_memberships() ||
                tree.input_edge_count() != block.input_edge_end - block.input_edge_begin)
                throw std::invalid_argument("classes raw SPQR topology/navigation binding");
            return tree;
        }
        void collect_historical_partition_raw(
            const sv::BorrowedSpqrTree &tree, const spi::MappedPartitionViews::ShardViews &bound,
            const tv::TopologyBlockRecord &block, std::uint64_t node_count,
            std::vector<std::pair<std::uint64_t, std::uint64_t>> &raw,
            PartitionClassCounters &counts)
        {
            bool has_alt = false;
            for (std::uint32_t node = 0; node != tree.tree_node_count(); ++node)
            {
                const auto type = tree.node_type(node);
                if (type > 2)
                    throw std::invalid_argument("classes raw SPQR has an unknown node type");
                has_alt |= type == 1 || type == 2;
                if (node != tree.root())
                {
                    const auto parent = tree.raw_parent(node);
                    if (parent >= tree.tree_node_count() || parent == node)
                        throw std::invalid_argument("classes invalid raw SPQR parent");
                    if (type < 2 && tree.node_type(parent) == type)
                        throw std::invalid_argument(
                            "classes require normalized S/P raw SPQR; no rebuild allowed");
                }
            }
            const auto block_nodes = bound.topology.block_nodes();
            const auto nodes = bound.topology.nodes();
            const auto project = [&](std::uint32_t local)
            {
                if (local >= block.node_end - block.node_begin)
                    throw std::invalid_argument("classes raw pole outside block");
                const auto shard_local = block_nodes.at(block.node_begin + local);
                if (shard_local >= nodes.size)
                    throw std::invalid_argument("classes raw pole outside shard");
                const auto global = bound.topology.global_node(shard_local);
                if (global >= node_count)
                    throw std::invalid_argument("classes raw pole outside GLOBNAME");
                return std::make_pair(global,
                                      (nodes.at(shard_local).flags & tv::node_trash_flag) != 0);
            };
            for (std::uint32_t child = 0; child != tree.tree_node_count(); ++child)
            {
                if (child == tree.root())
                    continue;
                ++counts.parent_arc_occurrences;
                const auto parent = tree.raw_parent(child);
                const auto sk = tree.skeleton(child);
                const auto edge_id = tree.transient_parent_edge(child);
                if (!sk.is_virtual(edge_id))
                    throw std::invalid_argument("classes parent edge is not virtual");
                const auto edge = sk.edge(edge_id);
                const auto twin = sk.virtual_twin(edge_id);
                if (twin.tree_node != parent)
                    throw std::invalid_argument("classes parent twin mismatch");
                const auto parent_sk = tree.skeleton(parent);
                if (!parent_sk.is_virtual(twin.edge_index))
                    throw std::invalid_argument("classes reciprocal parent edge is not virtual");
                const auto back = parent_sk.virtual_twin(twin.edge_index);
                if (back.tree_node != child || back.edge_index != edge_id)
                    throw std::invalid_argument("classes nonreciprocal raw parent edge");
                const auto a = project(sk.original(edge.source)),
                           b = project(sk.original(edge.target));
                const auto parent_edge = parent_sk.edge(twin.edge_index);
                const auto pa = project(parent_sk.original(parent_edge.source));
                const auto pb = project(parent_sk.original(parent_edge.target));
                if (a.first == b.first ||
                    std::minmax(a.first, b.first) != std::minmax(pa.first, pb.first))
                    throw std::invalid_argument("classes raw parent poles differ");
                // has_alt means the tree has a P or R node. Trees with only S nodes give no candidate pairs
                if (!has_alt || a.second || b.second)
                    continue;
                raw.emplace_back(std::min(a.first, b.first), std::max(a.first, b.first));
                ++counts.raw_factors_before_unique;
            }
        }

        ci::Factors partition_class_factors(const spi::MappedPartitionViews &mapped,
                                            const spi::MappedGlobalNodeNamesView &names,
                                            unsigned threads, PartitionClassCounters &counters,
                                            bool include_raw = true)
        {
            const auto &outer = mapped.index();
            const auto *profile = outer.find_unique_section(spi::graph_profile_section_type);
            // The graph profile section may be missing, which means the default "raw" profile
            // The writer leaves it out on purpose
            if (profile)
            {
                const auto profile_bytes = outer.section_payload(*profile);
                if (profile_bytes.size != 3 || std::memcmp(profile_bytes.data, "raw", 3) != 0)
                    throw std::invalid_argument(
                        "classes partitioned index has a non-raw graph profile");
            }
            if (outer.find_unique_section(spi::oriented_shards_section_type))
                throw std::invalid_argument(
                    "classes partitioned index requires raw unoriented full shards");
            // Check every SPQR tree before writing any output
            for (std::uint64_t shard = 0; shard != mapped.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                const auto directed = spi::split_view::bind_dir_spqr_tree_for_shard(
                    outer, shard, bound.topology,
                    spi::split_view::GraphProfile::oriented_bidirected,
                    false /* no optional full_validate; mandatory binding checks remain */);
                for (std::uint64_t i = 0; i != directed.blocks().size; ++i)
                {
                    const auto record = directed.blocks().at(i);
                    if (record.vertex_end - record.vertex_begin < 3 ||
                        record.arc_end - record.arc_begin < 2)
                        continue;
                    const auto tree = directed.block(i).spqr_block();
                    if (!tree.valid() || tree.empty() || tree.node_types().empty() ||
                        tree.traversal_preorder().empty())
                        throw std::invalid_argument(
                            "classes require the complete directed SPQR family");
                    ++counters.directed_tree_blocks;
                }
                const auto blocks = bound.topology.blocks();
                for (std::uint64_t i = 0; i != blocks.size; ++i)
                {
                    const auto block = blocks.at(i);
                    if (block.node_end - block.node_begin < 3 ||
                        block.input_edge_end - block.input_edge_begin < 2)
                        continue;
                    (void)require_partition_class_tree(bound, block);
                }
            }
            ci::Factors factors;
            std::vector<ci::NativeClique> high_cliques;
            std::vector<std::pair<std::uint64_t, std::uint64_t>> raw;
            const auto append = [&](PartitionClassNativeSink &sink)
            {
                counters.native_pair_occurrences += sink.pairs.size();
                counters.native_cut_cliques += sink.cliques.size();
                for (auto &pair : sink.pairs)
                    factors.native_cliques.push_back(std::move(pair));
                for (auto &clique : sink.cliques)
                    high_cliques.push_back(std::move(clique));
            };
            for (std::uint64_t shard = 0; shard != mapped.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                PartitionClassNativeSink cut(names);
                st::SnarlWorkspace workspace;
                const auto components = bound.topology.components();
                for (std::uint64_t c = 0; c != components.size; ++c)
                    st::emit_cut_snarl_factors(bound.topology, components.at(c), c, workspace, cut);
                append(cut);
            }
            // Do the cut node snarls of every index part first, then the SPQR pairs,
            // in the same order as the normal pipeline
            for (std::uint64_t shard = 0; shard != mapped.shard_count(); ++shard)
            {
                const auto bound = mapped.bind_shard(shard);
                st::SnarlWorkspace workspace;
                const auto blocks = bound.topology.blocks();
                for (std::uint64_t i = 0; i != blocks.size; ++i)
                {
                    const auto block = blocks.at(i);
                    ++counters.raw_blocks;
                    if (block.node_end - block.node_begin < 3 ||
                        block.input_edge_end - block.input_edge_begin < 2)
                        continue;
                    const auto tree = require_partition_class_tree(bound, block);
                    ++counters.raw_tree_blocks;
                    counters.raw_tree_nodes += tree.tree_node_count();
                    if (include_raw)
                        collect_historical_partition_raw(tree, bound, block, names.count(), raw,
                                                         counters);
                    const auto plan = st::build_spqr_traversal_plan(tree);
                    const auto workers = tree.tree_node_count() >= 100000u ? threads : 1u;
                    const st::SpqrSubtreeSchedule schedule(tree, plan, workers);
                    std::vector<std::unique_ptr<PartitionClassNativeSink>> lanes;
                    std::vector<st::RawTopologySink *> sinks;
                    for (unsigned lane = 0; lane != workers; ++lane)
                    {
                        lanes.emplace_back(std::make_unique<PartitionClassNativeSink>(names));
                        sinks.push_back(lanes.back().get());
                    }
                    st::run_parallel_spqr_snarl_kernel(tree, bound.topology, block, plan, schedule,
                                                       workspace, sinks);
                    for (auto &lane : lanes)
                        append(
                            *lane); // append each worker's results in a fixed order, without removing duplicates
                }
                ++counters.shards;
            }
            for (auto &clique : high_cliques)
                factors.native_cliques.push_back(std::move(clique));
            std::sort(raw.begin(), raw.end());
            raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
            for (const auto &pair : raw)
                factors.raw_pairs.push_back({ci::FactorKind::RawSeparatorCandidate,
                                             {class_name(names, pair.first), false},
                                             {class_name(names, pair.second), false}});
            if (counters.shards != outer.shard_count() ||
                counters.raw_blocks != outer.global_counts().blocks)
                throw std::invalid_argument("classes structural block coverage mismatch");
            return factors;
        }

        ci::Index build_partition_class_index(const PartitionClassEvidence &evidence,
                                              const ci::Factors &factors, bool include_trivial)
        {
            // One record per stored path. Path steps are never turned into strings
            std::vector<p::source::Path> carrier_records(evidence.physical.paths.size());
            for (std::size_t i = 0; i != carrier_records.size(); ++i)
            {
                const auto &carrier =
                    evidence.carriers.carriers().at(evidence.carriers.record_carrier_ids().at(i));
                auto &record = carrier_records[i];
                record.source_record_ordinal = i + 1;
                record.sample = carrier.sample;
                record.haplotype = carrier.haplotype;
                record.eligible = evidence.physical.paths[i].eligible;
            }
            auto result =
                ci::build_index(carrier_records, factors, ci::Selection::All, include_trivial);
            if (result.carriers.size() != evidence.carriers.carriers().size())
                throw std::invalid_argument("classes CARRMETA carrier table mismatch");
            for (std::size_t i = 0; i != result.carriers.size(); ++i)
                if (result.carriers[i].sample != evidence.carriers.carriers()[i].sample ||
                    result.carriers[i].haplotype != evidence.carriers.carriers()[i].haplotype)
                    throw std::invalid_argument(
                        "classes CARRMETA canonical carrier order mismatch");
            const auto absent = std::numeric_limits<std::uint64_t>::max();
            std::unordered_map<std::string, std::uint64_t> endpoints;
            endpoints.reserve(result.endpoints.size());
            for (std::size_t i = 0; i != result.endpoints.size(); ++i)
                endpoints.emplace(result.endpoints[i].name, i);
            std::vector<std::uint64_t> raw_to_endpoint(
                static_cast<std::size_t>(evidence.names.count()), absent);
            for (std::uint64_t raw = 0; raw != evidence.names.count(); ++raw)
            {
                const auto found = endpoints.find(class_name(evidence.names, raw));
                if (found != endpoints.end())
                    raw_to_endpoint[static_cast<std::size_t>(raw)] = found->second;
            }
            std::vector<std::uint64_t> seen(result.endpoints.size(), absent);
            for (std::size_t p = 0; p != evidence.physical.paths.size(); ++p)
            {
                const auto &path = evidence.physical.paths[p];
                if (!path.eligible)
                    continue;
                const auto carrier = evidence.carriers.record_carrier_ids()[p];
                for (std::uint64_t step = path.step_begin; step != path.step_end; ++step)
                {
                    const auto raw = evidence.physical.steps.nodes[static_cast<std::size_t>(step)];
                    if (raw >= raw_to_endpoint.size())
                        throw std::invalid_argument("classes GLOBHAPS node outside names");
                    const auto endpoint = raw_to_endpoint[static_cast<std::size_t>(raw)];
                    if (endpoint == absent || seen[static_cast<std::size_t>(endpoint)] == carrier)
                        continue;
                    seen[static_cast<std::size_t>(endpoint)] = carrier;
                    result.endpoints[static_cast<std::size_t>(endpoint)].carriers.push_back(
                        carrier);
                }
            }
            for (auto &endpoint : result.endpoints)
            {
                std::sort(endpoint.carriers.begin(), endpoint.carriers.end());
                endpoint.carriers.erase(
                    std::unique(endpoint.carriers.begin(), endpoint.carriers.end()),
                    endpoint.carriers.end());
            }
            ci::validate_index(result);
            return result;
        }

        void require_absent_at(const secure_temp::PrivateDirectory &directory,
                               const std::string &name)
        {
            struct stat status
            {
            };
            if (::fstatat(directory.fd(), name.c_str(), &status, AT_SYMLINK_NOFOLLOW) == 0)
                throw std::invalid_argument("classes publication target already exists: " +
                                            directory.child_path(name));
            if (errno != ENOENT)
                throw std::runtime_error("cannot inspect classes publication target");
        }
        fs::path publication_parent(const fs::path &path)
        {
            return path.has_parent_path() ? path.parent_path() : fs::path(".");
        }
        void validate_class_options(const ClassExportOptions &options)
        {
            if (options.source.empty() == options.index.empty())
                throw std::invalid_argument("classes requires exactly one of --source or --index");
            const auto &input = options.index.empty() ? options.source : options.index;
            require_identifier(input.string(), "input");
            if (!options.index.empty())
                require_hash(options.index_sha256, "index_sha256");
            else if (!options.index_sha256.empty())
                throw std::invalid_argument("--index-sha256 requires --index");
            require_identifier(options.output.string(), "output");
            require_identifier(options.report.string(), "report");
            require_hash(options.source_sha256, "source_sha256");
            if (options.candidate_universe != provenance_candidate_universe)
                throw std::invalid_argument(
                    "classes export requires the explicit historical candidate universe");
            if (options.selection != "all")
                throw std::invalid_argument(
                    "classes export currently supports only --selection all");
            if (options.sp_compress != "macro-direct" && options.sp_compress != "on")
                throw std::invalid_argument(
                    "classes --sp-compress requires macro-direct or on; off discards the raw separator factor stream");
            if (options.threads == 0u || options.threads > static_cast<unsigned>(INT_MAX))
                throw std::invalid_argument("threads must be in [1, INT_MAX]");
            const auto output_name = options.output.filename().string();
            const auto report_name = options.report.filename().string();
            for (const auto &name : {output_name, report_name})
                if (name.empty() || name == "." || name == "..")
                    throw std::invalid_argument("classes output/report must name files");
            secure_temp::PrivateDirectory directory(publication_parent(options.output).string(),
                                                    "classes publication");
            secure_temp::PrivateDirectory report_directory(
                publication_parent(options.report).string(), "classes report");
            if (directory.path() != report_directory.path() || output_name == report_name)
                throw std::invalid_argument("--report must be a distinct sibling of --output");
            require_absent_at(directory, output_name);
            require_absent_at(directory, report_name);
            struct statfs filesystem
            {
            };
            if (::fstatfs(directory.fd(), &filesystem) != 0 || filesystem.f_type == 0x0bd00bd0)
                throw std::invalid_argument(
                    "classes publication requires a verified non-Lustre filesystem");
            (void)FileStamp(input);
        }

        class StagedClassFile
        {
          public:
            explicit StagedClassFile(const secure_temp::PrivateDirectory &directory)
                : directory_(directory),
                  created_(directory.create_temp(".bf-stats-classes-", ".partial"))
            {
                stream_ = ::fdopen(created_.fd, "w+b");
                if (!stream_)
                {
                    ::close(created_.fd);
                    created_.fd = -1;
                    ::unlinkat(directory_.fd(), created_.name.c_str(), 0);
                    throw std::runtime_error("cannot open classes staging stream");
                }
            }
            ~StagedClassFile()
            {
                if (stream_)
                    std::fclose(stream_);
                if (!created_.name.empty())
                    ::unlinkat(directory_.fd(), created_.name.c_str(), 0);
            }
            StagedClassFile(const StagedClassFile &) = delete;
            StagedClassFile &operator=(const StagedClassFile &) = delete;
            std::FILE *stream() const { return stream_; }
            void seal()
            {
                if (!stream_ || sealed_)
                    throw std::logic_error("invalid classes staging state");
                if (std::fflush(stream_) != 0 || std::ferror(stream_) || ::fsync(created_.fd) != 0)
                    throw std::runtime_error("cannot durably flush classes staging file");
                struct stat status
                {
                };
                if (::fstat(created_.fd, &status) != 0 || !S_ISREG(status.st_mode) ||
                    status.st_size < 0)
                    throw std::runtime_error("cannot inspect classes staging file");
                bytes = static_cast<std::uint64_t>(status.st_size);
                bfcore::Sha256 digest;
                std::array<char, 65536u> buffer{};
                off_t offset = 0;
                while (offset < status.st_size)
                {
                    const auto requested = static_cast<std::size_t>(std::min<std::uint64_t>(
                        buffer.size(), static_cast<std::uint64_t>(status.st_size - offset)));
                    const auto count = ::pread(created_.fd, buffer.data(), requested, offset);
                    if (count < 0 && errno == EINTR)
                        continue;
                    if (count <= 0)
                        throw std::runtime_error("cannot hash complete classes staging file");
                    digest.update(std::string_view(buffer.data(), static_cast<std::size_t>(count)));
                    offset += count;
                }
                sha256 = digest.finish_hex();
                auto *closing = std::exchange(stream_, nullptr);
                created_.fd = -1;
                if (std::fclose(closing) != 0)
                    throw std::runtime_error("cannot close classes staging file");
                sealed_ = true;
            }
            void publish(const std::string &name)
            {
                if (!sealed_)
                    throw std::logic_error("unsealed classes publication");
                // Never replace a file, even one that shows up after the first check
                if (::linkat(directory_.fd(), created_.name.c_str(), directory_.fd(), name.c_str(),
                             0) != 0)
                    throw std::runtime_error("cannot publish classes file without replacement: " +
                                             name);
                // A published file stays on later errors, and no report means the run did not finish
                if (::unlinkat(directory_.fd(), created_.name.c_str(), 0) != 0 ||
                    ::fsync(directory_.fd()) != 0)
                    throw std::runtime_error("cannot finish durable classes publication: " + name);
                created_.name.clear();
            }
            std::string sha256;
            std::uint64_t bytes = 0;

          private:
            const secure_temp::PrivateDirectory &directory_;
            secure_temp::CreatedFile created_;
            std::FILE *stream_ = nullptr;
            bool sealed_ = false;
        };

        // Uses the path dictionary of the query output as is, with no renumbering
        // Keeps only per path and per group data
        class QueryCohortSupport
        {
          public:
            QueryCohortSupport(const p::IndividualHaplotypeMapping &mapping, std::FILE *output,
                               std::string source_sha, std::string mapping_sha)
                : mapping_(mapping), output_(output)
            {
                for (const auto &[name, record] : mapping.records())
                    if (record.path_role == p::MappingPathRole::CohortHaplotype)
                        carrier_ids_.emplace(
                            p::CohortCarrierKey{record.individual_id, record.haplotype_slot}, 0u);
                if (carrier_ids_.empty())
                    throw std::invalid_argument(
                        "query-factors: cohort support mapping has no cohort carriers");
                std::uint32_t index = 0u;
                for (auto &[key, id] : carrier_ids_)
                {
                    if (index == UINT32_MAX)
                        throw std::overflow_error("query-factors: cohort carrier domain");
                    id = index++;
                }
                std::string header = "[\"header\",\"BFCSP1\"," + p::json_string(source_sha) + "," +
                                     p::json_string(mapping_sha) + "," +
                                     p::json_string(mapping.biological_release()) + "," +
                                     p::json_string(mapping.cohort_id()) + ",[";
                bool first = true;
                for (const auto &[key, id] : carrier_ids_)
                {
                    if (!first)
                        header += ',';
                    first = false;
                    header += '[' + p::json_string(key.individual_id) + ',' +
                              p::json_string(key.haplotype_slot) + ']';
                }
                put(header + "]]\n");
            }

            void
            bind(const gfa_wide::Graph &graph,
                 const spqr_partition_index::logical_haplotypes::LogicalHaplotypePartition &logical)
            {
                namespace lh = spqr_partition_index::logical_haplotypes;
                if (bound_ ||
                    logical.eligibility_provenance != lh::EligibilityProvenance::ExplicitSource ||
                    logical.record_to_logical.size() != graph.haplotype_paths.size() ||
                    logical.fragment_record_indices.size() != graph.haplotype_paths.size())
                    throw std::runtime_error(
                        "query-factors: cohort logical binding absent or replayed");
                std::set<std::string> seen;
                for (std::size_t group_id = 0; group_id < logical.groups.size(); ++group_id)
                {
                    const auto &group = logical.groups[group_id];
                    if (group.fragment_begin >= group.fragment_end ||
                        group.fragment_end > logical.fragment_record_indices.size())
                        throw std::runtime_error("query-factors: cohort fragment domain");
                    std::optional<std::uint32_t> carrier;
                    bool noncohort = false;
                    for (auto i = group.fragment_begin; i < group.fragment_end; ++i)
                    {
                        const auto record_id = logical.fragment_record_indices[i];
                        if (record_id >= graph.haplotype_paths.size() ||
                            logical.record_to_logical[record_id] != group_id)
                            throw std::runtime_error(
                                "query-factors: cohort physical/logical binding");
                        const auto &path = graph.haplotype_paths[record_id];
                        std::string name;
                        if (path.kind == 'P')
                            name = path.name;
                        else if (path.kind == 'W' && !path.sample.empty() && !path.locus.empty() &&
                                 path.haplotype != std::numeric_limits<std::uint64_t>::max())
                            name = path.sample + "#" + std::to_string(path.haplotype) + "#" +
                                   path.locus;
                        else
                            throw std::invalid_argument(
                                "query-factors: physical P/W identity is incomplete");
                        const auto found = mapping_.records().find(name);
                        if (found == mapping_.records().end() ||
                            found->second.record_type != std::string(1u, path.kind) ||
                            !seen.insert(name).second)
                            throw std::invalid_argument(
                                "query-factors: mapping does not exactly cover physical P/W paths");
                        if (!path.eligible)
                            continue;
                        const auto &record = found->second;
                        if (record.path_role == p::MappingPathRole::CohortHaplotype)
                        {
                            const auto id =
                                carrier_ids_.at({record.individual_id, record.haplotype_slot});
                            if (noncohort || (carrier && *carrier != id))
                                throw std::invalid_argument(
                                    "query-factors: logical fragments have ambiguous cohort mappings");
                            carrier = id;
                        }
                        else
                        {
                            if (carrier)
                                throw std::invalid_argument(
                                    "query-factors: logical fragments mix cohort and noncohort paths");
                            noncohort = true;
                        }
                    }
                    if (group.eligible)
                        eligible_carriers_.push_back(carrier);
                }
                if (seen.size() != mapping_.records().size())
                    throw std::invalid_argument(
                        "query-factors: mapping contains absent physical P/W paths");
                bound_ = true;
            }

            void profile(std::uint32_t id, const std::vector<std::uint64_t> &words)
            {
                if (!bound_ || id != profiles_ ||
                    words.size() != (eligible_carriers_.size() + 63u) / 64u)
                    throw std::runtime_error(
                        "query-factors: BFQF1 support profile identity/order changed");
                projected_.clear();
                for (std::size_t i = 0; i < words.size(); ++i)
                {
                    auto bits = words[i];
                    if (id == 0u && bits)
                        throw std::runtime_error("query-factors: source profile zero is not empty");
                    while (bits)
                    {
                        const auto bit = i * 64u + static_cast<unsigned>(__builtin_ctzll(bits));
                        if (bit >= eligible_carriers_.size())
                            throw std::runtime_error(
                                "query-factors: source profile padding is nonzero");
                        if (eligible_carriers_[bit])
                            projected_.push_back(*eligible_carriers_[bit]);
                        bits &= bits - 1u;
                    }
                }
                std::sort(projected_.begin(), projected_.end());
                projected_.erase(std::unique(projected_.begin(), projected_.end()),
                                 projected_.end());
                std::string line = "[\"profile\"," + std::to_string(id) + ",[";
                for (std::size_t i = 0; i < projected_.size(); ++i)
                {
                    if (i)
                        line += ',';
                    line += std::to_string(projected_[i]);
                }
                put(line + "]]\n");
                ++profiles_;
            }

            void finish()
            {
                if (!bound_ || profiles_ == 0u)
                    throw std::runtime_error("query-factors: incomplete cohort support dictionary");
                put("[\"footer\"," + std::to_string(profiles_) + "]\n");
            }

            std::uint64_t profiles() const { return profiles_; }
            std::uint64_t carriers() const { return carrier_ids_.size(); }

          private:
            void put(const std::string &text)
            {
                if (std::fwrite(text.data(), 1u, text.size(), output_) != text.size())
                    throw std::runtime_error("query-factors: cohort support write");
            }
            const p::IndividualHaplotypeMapping &mapping_;
            std::FILE *output_ = nullptr;
            std::map<p::CohortCarrierKey, std::uint32_t> carrier_ids_;
            std::vector<std::optional<std::uint32_t>> eligible_carriers_;
            std::vector<std::uint32_t> projected_;
            bool bound_ = false;
            std::uint64_t profiles_ = 0;
        };

        std::optional<int> maybe_run_query_factor_export(int argc, char **argv)
        {
            if (argc < 3 || std::string_view(argv[1]) != "stats" ||
                std::string_view(argv[2]) != "export")
                return std::nullopt;
            bool requested = false;
            for (int i = 3; i + 1 < argc; ++i)
                if (std::string_view(argv[i]) == "--records" &&
                    (std::string_view(argv[i + 1]) == "query-factors" ||
                     std::string_view(argv[i + 1]) == "query-sites"))
                    requested = true;
            if (!requested)
                return std::nullopt;
            std::map<std::string, std::string> opts;
            for (int i = 3; i < argc; ++i)
            {
                std::string key = argv[i];
                if (key == "-g")
                    key = "--source";
                if (key == "-o")
                    key = "--output";
                if (key == "-j")
                    key = "--threads";
                if (key != "--records" && key != "--source" && key != "--output" &&
                    key != "--report" && key != "--source-sha256" && key != "--threads" &&
                    key != "--minimality" && key != "--mapping" && key != "--mapping-sha256" &&
                    key != "--support-output" && key != "--biological-release" &&
                    key != "--cohort-id" && key != "--required-haplotype-slots")
                    throw std::invalid_argument("query-factors: unknown option " + key);
                if (++i == argc || !opts.emplace(key, argv[i]).second)
                    throw std::invalid_argument("query-factors: missing/repeated option " + key);
            }
            for (const auto *key : {"--source", "--output", "--report", "--source-sha256"})
                if (!opts.count(key) || opts.at(key).empty())
                    throw std::invalid_argument("query-factors: missing required option");
            const bool sites = opts.at("--records") == "query-sites";
            const auto minimality_mode =
                opts.count("--minimality") ? opts.at("--minimality") : "on";
            if (minimality_mode != "on" && minimality_mode != "off")
                throw std::invalid_argument("query-factors: minimality must be on or off");
            const bool minimality = minimality_mode == "on";
            const std::array<const char *, 6> support_options = {
                "--mapping",        "--mapping-sha256",
                "--support-output", "--biological-release",
                "--cohort-id",      "--required-haplotype-slots"};
            const bool cohort_support =
                std::any_of(support_options.begin(), support_options.end(),
                            [&](const auto *key) { return opts.count(key) != 0u; });
            if (cohort_support)
            {
                if (sites)
                    throw std::invalid_argument(
                        "query-factors: cohort support requires query-factors records");
                for (const auto *key : support_options)
                    if (!opts.count(key) || opts.at(key).empty())
                        throw std::invalid_argument(
                            std::string("query-factors: cohort support requires ") + key);
            }
            unsigned threads = 1;
            if (opts.count("--threads"))
            {
                const auto &text = opts.at("--threads");
                const auto r = std::from_chars(text.data(), text.data() + text.size(), threads);
                if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || !threads ||
                    threads > unsigned(INT_MAX))
                    throw std::invalid_argument("query-factors: invalid threads");
            }
            const auto source = fs::absolute(opts.at("--source")).lexically_normal();
            const auto output = fs::absolute(opts.at("--output")).lexically_normal();
            const auto report = fs::absolute(opts.at("--report")).lexically_normal();
            const auto support_output =
                cohort_support ? fs::absolute(opts.at("--support-output")).lexically_normal()
                               : fs::path{};
            const auto mapping_path =
                cohort_support ? fs::absolute(opts.at("--mapping")).lexically_normal() : fs::path{};
            if (output.parent_path() != report.parent_path() || output == report ||
                source == output || source == report)
                throw std::invalid_argument("query-factors: distinct sibling outputs required");
            if (cohort_support &&
                (support_output.parent_path() != output.parent_path() || support_output == output ||
                 support_output == report || support_output == source || mapping_path == output ||
                 mapping_path == report || mapping_path == support_output))
                throw std::invalid_argument(
                    "query-factors: distinct sibling support output required");
            require_hash(opts.at("--source-sha256"), "source_sha256");
            const FileStamp source_stamp(source);
            if (bfcore::sha256_file_hex(source) != opts.at("--source-sha256"))
                throw std::invalid_argument("query-factors: source binding mismatch");
            std::optional<FileStamp> mapping_stamp;
            std::optional<p::IndividualHaplotypeMapping> mapping;
            if (cohort_support)
            {
                require_hash(opts.at("--mapping-sha256"), "mapping_sha256");
                mapping_stamp.emplace(mapping_path);
                if (bfcore::sha256_file_hex(mapping_path) != opts.at("--mapping-sha256"))
                    throw std::invalid_argument("query-factors: mapping binding mismatch");
                std::vector<std::string> slots;
                const auto &text = opts.at("--required-haplotype-slots");
                for (std::size_t begin = 0u;;)
                {
                    const auto end = text.find(',', begin);
                    slots.push_back(text.substr(begin, end - begin));
                    if (end == std::string::npos)
                        break;
                    begin = end + 1u;
                }
                mapping.emplace(p::IndividualHaplotypeMapping::read_tsv(
                    mapping_path,
                    {opts.at("--biological-release"), opts.at("--cohort-id"), slots}));
                mapping_stamp->require_unchanged(mapping_path);
            }
            secure_temp::PrivateDirectory directory(output.parent_path().string(),
                                                    "query factor publication");
            require_absent_at(directory, output.filename().string());
            require_absent_at(directory, report.filename().string());
            if (cohort_support)
                require_absent_at(directory, support_output.filename().string());
            struct statfs filesystem
            {
            };
            if (::fstatfs(directory.fd(), &filesystem) != 0 || filesystem.f_type == 0x0bd00bd0)
                throw std::invalid_argument("query-factors: non-Lustre publication required");
            std::array<char, 65536> buffer{};
            StagedClassFile artifact(directory);
            if (std::setvbuf(artifact.stream(), buffer.data(), _IOFBF, buffer.size()) != 0)
                throw std::runtime_error("query-factors: buffer binding");
            std::array<char, 65536> support_buffer{};
            std::unique_ptr<StagedClassFile> support_file;
            std::unique_ptr<QueryCohortSupport> support;
            if (cohort_support)
            {
                support_file = std::make_unique<StagedClassFile>(directory);
                if (std::setvbuf(support_file->stream(), support_buffer.data(), _IOFBF,
                                 support_buffer.size()) != 0)
                    throw std::runtime_error("query-factors: support buffer binding");
                support = std::make_unique<QueryCohortSupport>(*mapping, support_file->stream(),
                                                               opts.at("--source-sha256"),
                                                               opts.at("--mapping-sha256"));
            }
            secure_temp::PrivateDirectory scratch(output.parent_path().string(),
                                                  "query factor scratch");
            struct Descriptor
            {
                const secure_temp::PrivateDirectory &dir;
                secure_temp::CreatedFile file;
                ~Descriptor()
                {
                    if (file.fd >= 0)
                        ::close(file.fd);
                    ::unlinkat(dir.fd(), file.name.c_str(), 0);
                }
            } descriptor{scratch, scratch.create_temp(".bf-query-factors-", ".scratch")};
            const bool previous_minimality = bf_private_minimality::query_enabled();
            bf_private_minimality::configure_query(minimality);
            struct RestoreMinimality
            {
                bool previous;
                ~RestoreMinimality() { bf_private_minimality::configure_query(previous); }
            } restore_minimality{previous_minimality};
            bf_private_minimality::ScopedQuery minimum_query_lifetime;
            bool consumed = false;
            ::spqr_set_thread_count(threads);
            haplobubble::signed_endpoints::BareFactScope bare_facts;
            spqr_index::build_transient_top_view_in_memory(
                source.string(), scratch.child_path(descriptor.file.name), threads, 0u, "raw",
                false, true,
                [&](const gfa_wide::Graph &graph,
                    const spi::haplotype_postings::PreparedProfileView &profiles,
                    const std::vector<spi::top_view::TopViewData> &views)
                {
                    if (consumed)
                        throw std::logic_error("query-factors: producer replay");
                    consumed = true;
                    if (sites)
                        haplobubble::export_prepared_top_view_query_sites(views, graph, profiles,
                                                                          artifact.stream());
                    else
                        haplobubble::export_prepared_top_view_query_factors(
                            views, graph, profiles, artifact.stream(),
                            support ? haplobubble::PreparedQueryProfileConsumer(
                                          [&](auto id, const auto &words)
                                          { support->profile(id, words); })
                                    : haplobubble::PreparedQueryProfileConsumer{});
                },
                {},
                support ? spqr_index::TransientLogicalHaplotypeConsumer(
                              [&](const auto &graph, const auto &logical)
                              { support->bind(graph, logical); })
                        : spqr_index::TransientLogicalHaplotypeConsumer{});
            if (!consumed)
                throw std::runtime_error("query-factors: missing producer");
            if (support)
            {
                support->finish();
                support_file->seal();
            }
            artifact.seal();
            source_stamp.require_unchanged(source);
            if (mapping_stamp)
                mapping_stamp->require_unchanged(mapping_path);
            std::string support_receipt;
            if (support)
            {
                support_receipt =
                    ",\"mapping\":" + p::json_string(mapping_path.string()) +
                    ",\"mapping_sha256\":" + p::json_string(opts.at("--mapping-sha256")) +
                    ",\"biological_release\":" + p::json_string(mapping->biological_release()) +
                    ",\"cohort_id\":" + p::json_string(mapping->cohort_id()) +
                    ",\"support_output\":" + p::json_string(support_output.string()) +
                    ",\"support_sha256\":" + p::json_string(support_file->sha256) +
                    ",\"support_bytes\":" + std::to_string(support_file->bytes) +
                    ",\"support_profiles\":" + std::to_string(support->profiles()) +
                    ",\"support_carriers\":" + std::to_string(support->carriers()) +
                    ",\"support_profile_identity\":\"BFQF1-source-presence-dictionary/v1\"" +
                    ",\"population_filtered\":" + std::string(minimality ? "true" : "false") +
                    ",\"candidate_universe\":" +
                    p::json_string(minimality ? "structural-minima-union-native-families-all/v2"
                                              : "current-all-oriented-nontrivial-pairs/v1");
                support_receipt += ",\"required_haplotype_slots\":[";
                for (std::size_t i = 0; i < mapping->policy().required_haplotype_slots.size(); ++i)
                {
                    if (i)
                        support_receipt += ',';
                    support_receipt +=
                        p::json_string(mapping->policy().required_haplotype_slots[i]);
                }
                support_receipt += ']';
                if (!minimality)
                    support_receipt +=
                        ",\"minimality\":\"off\",\"selected_universe\":\"current-all-oriented-nontrivial-pairs/v1\"";
            }
            const std::string receipt =
                "{\"schema\":" +
                p::json_string(sites ? "bubblefinder.query-sites/v1"
                                     : "bubblefinder.query-factors/v1") +
                ",\"status\":\"PASS\",\"completed\":true,\"analysis\":\"all\",\"pair_output\":" +
                p::json_string(sites ? "native-classified-sites" : "native-classified-factors") +
                ",\"include_trivial\":false,\"input\":" + p::json_string(source.string()) +
                ",\"source_sha256\":" + p::json_string(opts.at("--source-sha256")) +
                ",\"output\":" + p::json_string(output.string()) +
                ",\"output_sha256\":" + p::json_string(artifact.sha256) +
                ",\"output_bytes\":" + std::to_string(artifact.bytes) +
                ",\"threads\":" + std::to_string(threads) + ",\"global_pair_count\":null" +
                (minimality
                     ? ",\"minimality\":\"on\",\"selected_universe\":\"structural-minima-union-native-families-all/v2\""
                     : "") +
                support_receipt + "}\n";
            StagedClassFile receipt_file(directory);
            if (std::fwrite(receipt.data(), 1, receipt.size(), receipt_file.stream()) !=
                receipt.size())
                throw std::runtime_error("query-factors: receipt write");
            receipt_file.seal();
            source_stamp.require_unchanged(source);
            if (mapping_stamp)
                mapping_stamp->require_unchanged(mapping_path);
            artifact.publish(output.filename().string());
            if (support_file)
                support_file->publish(support_output.filename().string());
            receipt_file.publish(report.filename().string());
            return 0;
        }

        ci::Factors class_factors_before_products(const Context &context)
        {
            const auto native = haplobubble::extract_snarl_factors(context);
            ci::Factors factors;
            factors.native_cliques.reserve(native.snarls.size() + native.explicit_pairs.size());
            for (const auto &clique : native.snarls)
            {
                if (clique.endpoints.size() < 2u)
                    continue;
                ci::NativeClique output;
                output.kind = ci::FactorKind::NativeSnarl;
                output.default_nontrivial = clique.default_nontrivial;
                for (const auto &side : clique.endpoints)
                    output.sides.push_back({side.name, side.reverse});
                for (const auto &exception : clique.trivial_pairs)
                    output.trivial_pairs.emplace_back(exception.first, exception.second);
                factors.native_cliques.push_back(std::move(output));
            }
            for (const auto &pair : native.explicit_pairs)
            {
                if (pair.topology_mask != haplobubble::TopologySnarl ||
                    (pair.nontrivial_topology_mask & ~pair.topology_mask) != 0u)
                    throw std::runtime_error(
                        "classes native extractor exposed an unexpected factor kind");
                ci::NativeClique output;
                output.kind = ci::FactorKind::NativeSnarl;
                output.sides = {{pair.first.name, pair.first.reverse},
                                {pair.second.name, pair.second.reverse}};
                output.default_nontrivial = pair.nontrivial_topology_mask != 0u;
                factors.native_cliques.push_back(std::move(output));
            }
            // Keep graph id order. Sorting by name would change the output order
            auto raw = context.statsProvenanceRawPairs;
            for (auto &pair : raw)
            {
                if (pair.first == pair.second)
                    throw std::runtime_error("classes raw separator has equal poles");
                if (pair.second < pair.first)
                    std::swap(pair.first, pair.second);
            }
            std::sort(raw.begin(), raw.end());
            raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
            for (const auto &pair : raw)
            {
                ci::RawPair output;
                output.kind = ci::FactorKind::RawSeparatorCandidate;
                output.first = {
                    GraphIO::contextGraphNodeName(context, spqr_compat::node{pair.first}), false};
                output.second = {
                    GraphIO::contextGraphNodeName(context, spqr_compat::node{pair.second}), false};
                factors.raw_pairs.push_back(std::move(output));
            }
            return factors;
        }

        struct Products
        {
            std::vector<p::SiteExportRecord> sites;
            std::vector<p::NativeRegionExportRecord> natives;
            std::string atom_universe;
        };

        struct CurrentAllSite
        {
            std::string haplotype_class;
            bool native_snarl = false;
            p::TraversalBoundaryContext traversal;
        };
        using CurrentAllSites = std::map<p::Pair, CurrentAllSite>;

        CurrentAllSites collect_current_all_sites(const ProvenanceExportOptions &options)
        {
            secure_temp::PrivateDirectory directory(options.staging_parent.string(),
                                                    "current all export scratch");
            struct Temporary
            {
                const secure_temp::PrivateDirectory &directory;
                secure_temp::CreatedFile file;
                ~Temporary()
                {
                    if (file.fd >= 0)
                        ::close(file.fd);
                    ::unlinkat(directory.fd(), file.name.c_str(), 0);
                }
                std::string path() const { return directory.child_path(file.name); }
            } descriptor{directory, directory.create_temp(".bf-native-all-", ".scratch")};
            CurrentAllSites result;
            bool consumed = false;
            ::spqr_set_thread_count(options.threads);
            haplobubble::signed_endpoints::BareFactScope bare_facts;
            spqr_index::build_transient_top_view_in_memory(
                options.source.string(), descriptor.path(), options.threads, 0u, "raw", false, true,
                [&](const gfa_wide::Graph &graph,
                    const spqr_partition_index::haplotype_postings::PreparedProfileView &profiles,
                    const std::vector<spqr_partition_index::top_view::TopViewData> &views)
                {
                    if (consumed)
                        throw std::logic_error("current all export replay");
                    consumed = true;
                    haplobubble::visit_prepared_top_view_pairs(
                        views, graph, profiles,
                        [&](const haplobubble::PartitionAllRow &row, std::string_view first_name,
                            std::string_view second_name)
                        {
                            const p::Endpoint first{std::string(first_name), row.first_reverse};
                            const p::Endpoint second{std::string(second_name), row.second_reverse};
                            const auto pair = p::canonical_pair(first, second);
                            CurrentAllSite site;
                            switch (row.strength)
                            {
                            case haplobubble::StrengthClass::Iso:
                                site.haplotype_class = "isobubble";
                                break;
                            case haplobubble::StrengthClass::Allo:
                                site.haplotype_class = "allobubble";
                                break;
                            case haplobubble::StrengthClass::Unknown:
                                site.haplotype_class = "unknown";
                                break;
                            default:
                                throw std::runtime_error("current all haplotype class changed");
                            }
                            // Use the same mask rules as the nontrivial TSV output
                            const auto mask = row.nontrivial_topology_mask;
                            namespace tv = spqr_partition_index::top_view;
                            site.native_snarl = (mask & tv::predicate_snarl) != 0u;
                            site.traversal.kind =
                                (mask & (tv::predicate_snarl | tv::predicate_two_sep))
                                    ? p::TraversalBoundaryContext::Kind::UnorientedNodes
                                    : p::TraversalBoundaryContext::Kind::DirectedWalkStates;
                            site.traversal.walk_source_is_first = first == pair.first;
                            if (!result.emplace(pair, std::move(site)).second)
                                throw std::runtime_error(
                                    "current all export contains a duplicate oriented pair");
                        });
                });
            if (!consumed)
                throw std::runtime_error("current all explicit export did not complete");
            return result;
        }

        p::ExportBundlePublication collect_and_export_products(
            const Context &context, const ProvenanceExportOptions &options,
            const p::IndividualHaplotypeMapping &mapping,
            const std::vector<p::source::Path> &physical, p::NativeProvenanceCollector &collector,
            CurrentAllSites *current_all, const std::function<void()> &before_commit)
        {
            if (!context.statsProvenanceSolverEntered || !context.fastSnarlPairsEnabled ||
                context.fastTwoSepPairsEnabled || !context.fastTwoSepPairs.empty())
                throw std::runtime_error(
                    "production stats-native solve evidence is absent or mixed with strict all");

            // Only the supports are needed below, so free the rest before building regions
            auto support = [&]
            {
                std::set<p::SourceCarrierKey> carrier_set;
                std::vector<p::SourcePathCarrierBinding> bindings;
                for (const auto &path : physical)
                {
                    const p::SourceCarrierKey key{path.sample, path.haplotype};
                    carrier_set.insert(key);
                    bindings.push_back({std::string(1u, path.record_type),
                                        path.source_record_ordinal, path.name, key, path.eligible});
                }
                const std::vector<p::SourceCarrierKey> carriers(carrier_set.begin(),
                                                                carrier_set.end());
                const auto projection = p::project_source_carriers(mapping, carriers, bindings);
                const p::CarrierSupportProjector support_projector(carriers, projection);
                std::map<std::string, std::vector<p::SourceCarrierKey>> endpoint_source;
                for (const auto &path : physical)
                {
                    if (!path.eligible)
                        continue;
                    const p::SourceCarrierKey key{path.sample, path.haplotype};
                    for (const auto &step : path.endpoints)
                    {
                        auto &keys = endpoint_source[step.name];
                        if (keys.empty() || !(keys.back() == key))
                            keys.push_back(key);
                    }
                }
                std::map<std::string, std::vector<p::CohortCarrierKey>> support;
                for (auto &item : endpoint_source)
                {
                    auto &keys = item.second;
                    std::sort(keys.begin(), keys.end());
                    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
                    support.emplace(item.first, support_projector.project(keys));
                }
                return support;
            }();

            Products products;
            std::vector<p::Pair> pairs;
            std::vector<p::TraversalBoundaryContext> traversal_contexts;
            // Inner scope so these tables are freed before path matching and export
            {
                // Use this extractor because it keeps the original graph, which later steps need
                const auto factors = haplobubble::extract_snarl_factors(context);
                std::map<p::Pair, bool> sites;
                std::set<p::Pair> native_pairs;
                p::NativePairFactors native_context;
                const auto add =
                    [&](const p::Pair &pair, bool nontrivial, bool native, bool evaluated)
                {
                    p::validate_canonical_pair(pair);
                    if (evaluated)
                    {
                        auto inserted = sites.emplace(pair, nontrivial);
                        if (!inserted.second)
                            inserted.first->second |= nontrivial;
                    }
                    if (native)
                        native_pairs.insert(pair);
                };
                for (const auto &clique : factors.snarls)
                {
                    if (current_all)
                    {
                        if (clique.default_nontrivial && clique.endpoints.size() > 1u)
                            for (const auto &exception : clique.trivial_pairs)
                                if (exception.first >= clique.endpoints.size() ||
                                    exception.second >= clique.endpoints.size() ||
                                    exception.first == exception.second)
                                    throw std::invalid_argument("invalid trivial-pair exception");
                        std::vector<p::Endpoint> endpoints;
                        endpoints.reserve(clique.endpoints.size());
                        for (const auto &endpoint : clique.endpoints)
                            endpoints.push_back({endpoint.name, endpoint.reverse});
                        native_context.cliques.push_back(std::move(endpoints));
                        continue;
                    }
                    for (std::size_t i = 0; i < clique.endpoints.size(); ++i)
                    {
                        for (std::size_t j = i + 1; j < clique.endpoints.size(); ++j)
                        {
                            const auto &a = clique.endpoints[i];
                            const auto &b = clique.endpoints[j];
                            add(p::canonical_pair({a.name, a.reverse}, {b.name, b.reverse}),
                                p::clique_pair_nontrivial(clique.endpoints.size(),
                                                          clique.default_nontrivial,
                                                          clique.trivial_pairs, i, j),
                                true, current_all == nullptr);
                        }
                    }
                }
                for (const auto &candidate : factors.explicit_pairs)
                {
                    if (candidate.topology_mask != haplobubble::TopologySnarl)
                        throw std::runtime_error(
                            "named native factor extractor exposed an unexpected factor kind");
                    const auto pair =
                        p::canonical_pair({candidate.first.name, candidate.first.reverse},
                                          {candidate.second.name, candidate.second.reverse});
                    const auto nontrivial = p::explicit_pair_nontrivial(
                        pair, p::FactorKind::NativeSnarl, candidate.topology_mask,
                        candidate.nontrivial_topology_mask);
                    if (current_all)
                        native_context.explicit_pairs.push_back(pair);
                    else
                        add(pair, nontrivial, true, true);
                }
                for (const auto &raw : context.statsProvenanceRawPairs)
                {
                    const auto pair = p::canonical_pair(
                        {GraphIO::contextGraphNodeName(context, spqr_compat::node{raw.first}),
                         false},
                        {GraphIO::contextGraphNodeName(context, spqr_compat::node{raw.second}),
                         false});
                    add(pair,
                        p::explicit_pair_nontrivial(pair, p::FactorKind::RawSeparatorCandidate, 0u,
                                                    0u),
                        false, current_all == nullptr);
                }
                // current_all is used directly below, don't copy its map into sites
                if (!current_all && sites.empty())
                {
                    throw std::runtime_error("source solve produced no export site pairs");
                }
                // The graph is still in memory here, so build the incidence index now
                // Only the optional geometry output uses it
                std::map<std::string, std::uint32_t> source_nodes;
                std::set<std::string> ambiguous_names;
                if (current_all)
                    for (auto node : context.G.nodes)
                    {
                        auto name = GraphIO::contextGraphNodeName(context, node);
                        if (!source_nodes.emplace(name, node.idx).second)
                            ambiguous_names.insert(name);
                    }
                std::vector<p::RegionSourceEdge> source_edges;
                if (current_all)
                    source_edges.reserve(context.G.numberOfEdges());
                if (current_all)
                    for (auto edge : context.G.edges)
                    {
                        const auto sides = edgePartTypes(context, edge);
                        if (sides.first == EdgePartType::NONE || sides.second == EdgePartType::NONE)
                            throw std::runtime_error(
                                "region source graph has an unoriented incidence");
                        source_edges.push_back({edge.idx, context.G.source(edge).idx,
                                                context.G.target(edge).idx,
                                                sides.first == EdgePartType::MINUS,
                                                sides.second == EdgePartType::MINUS});
                    }
                p::ClosedRegionIndex geometry(current_all ? context.G.numberOfNodes() : 0,
                                              std::move(source_edges));
                const auto resolve = [&](const p::Pair &pair, const CurrentAllSite *current)
                {
                    const auto a = source_nodes.find(pair.first.node),
                               b = source_nodes.find(pair.second.node);
                    if (a == source_nodes.end() || b == source_nodes.end() ||
                        ambiguous_names.count(pair.first.node) ||
                        ambiguous_names.count(pair.second.node))
                        return p::incomplete_region_evidence(
                            "BOUNDARY", {}, "region_source_node_mapping_ambiguous_or_missing");
                    if (current && current->traversal.kind ==
                                       p::TraversalBoundaryContext::Kind::UnorientedNodes)
                        return geometry.resolve_unoriented(a->second, b->second);
                    bool ar = pair.first.reverse, br = pair.second.reverse;
                    if (current)
                    {
                        // The target side is the opposite of the inward side. Which endpoint flips depends on where the walk starts
                        if (current->traversal.walk_source_is_first)
                            br = !br;
                        else
                            ar = !ar;
                    }
                    return geometry.resolve(a->second, ar, b->second, br);
                };
                auto native =
                    current_all
                        ? collector.finish_stream(
                              [&](const p::NativePairVisitor &consume)
                              {
                                  // Borrow the pairs from current_all. Copying them would cost too much memory
                                  auto next = current_all->begin();
                                  const auto skip_non_native = [&]
                                  {
                                      while (next != current_all->end() &&
                                             !next->second.native_snarl)
                                          ++next;
                                  };
                                  skip_non_native();
                                  native_context.visit(
                                      [&](const p::Pair &pair)
                                      {
                                          while (next != current_all->end() && next->first < pair)
                                          {
                                              consume(next->first);
                                              ++next;
                                              skip_non_native();
                                          }
                                          if (next != current_all->end() && next->first == pair)
                                          {
                                              ++next;
                                              skip_non_native();
                                          }
                                          consume(pair);
                                      });
                                  while (next != current_all->end())
                                  {
                                      consume(next->first);
                                      ++next;
                                      skip_non_native();
                                  }
                              },
                              [&](const p::Pair &pair) { return resolve(pair, nullptr); })
                        : collector.finish(
                              std::vector<p::Pair>(native_pairs.begin(), native_pairs.end()));
                std::vector<const p::NativeRegionExportRecord *> native_by_pair;
                native_by_pair.reserve(native.native_regions.size());
                for (const auto &record : native.native_regions)
                    native_by_pair.push_back(&record);
                std::sort(native_by_pair.begin(), native_by_pair.end(),
                          [](const auto *a, const auto *b)
                          { return a->boundaries < b->boundaries; });
                for (std::size_t i = 1; i < native_by_pair.size(); ++i)
                    if (native_by_pair[i - 1u]->boundaries == native_by_pair[i]->boundaries)
                        throw std::logic_error("duplicate native provenance pair");

                products.atom_universe = native.region_atom_universe_sha256;
                const auto site_count = current_all ? current_all->size() : sites.size();
                pairs.reserve(site_count);
                products.sites.reserve(site_count);
                if (current_all)
                    traversal_contexts.reserve(site_count);
                std::size_t native_cursor = 0;
                const auto append_site =
                    [&](const p::Pair &pair, bool nontrivial, const CurrentAllSite *current)
                {
                    p::SiteExportRecord site;
                    site.site_id = p::pair_id(pair);
                    site.boundaries = pair;
                    if (current != nullptr)
                    {
                        const auto &traversal = current->traversal;
                        traversal_contexts.push_back(traversal);
                        site.boundary_convention =
                            traversal.kind == p::TraversalBoundaryContext::Kind::UnorientedNodes
                                ? "unoriented_nodes"
                                : "directed_walk_states";
                        site.walk_source_is_boundary_1 = traversal.walk_source_is_first;
                    }
                    site.nontrivial = nontrivial;
                    site.boundary_1_carrier_keys = support[pair.first.node];
                    site.boundary_2_carrier_keys = support[pair.second.node];
                    site.haplotype_class = p::classify_boundary_support(
                        site.boundary_1_carrier_keys, site.boundary_2_carrier_keys);
                    if (current != nullptr && site.haplotype_class != current->haplotype_class)
                        throw std::runtime_error(
                            "cohort carrier support differs from current all; population cannot be relabelled");
                    site.support_sets_complete = true;
                    // Both lists are sorted by Pair, so merge without copying strings
                    while (native_cursor < native_by_pair.size() &&
                           native_by_pair[native_cursor]->boundaries < pair)
                        ++native_cursor;
                    const auto *region = native_cursor < native_by_pair.size() &&
                                                 native_by_pair[native_cursor]->boundaries == pair
                                             ? native_by_pair[native_cursor]
                                             : nullptr;
                    if (region && region->complete_region_atoms && region->complete_hierarchy)
                    {
                        // current_all fills its own region data below, so don't copy it here
                        if (!current)
                            site.region_atoms = region->region_atoms;
                        site.complete_region_atoms = true;
                    }
                    else
                    {
                        site.technical_exclusions = {"site_region_atoms_unavailable"};
                        if (region)
                        {
                            site.technical_exclusions.insert(site.technical_exclusions.end(),
                                                             region->technical_exclusions.begin(),
                                                             region->technical_exclusions.end());
                            std::sort(site.technical_exclusions.begin(),
                                      site.technical_exclusions.end());
                            site.technical_exclusions.erase(
                                std::unique(site.technical_exclusions.begin(),
                                            site.technical_exclusions.end()),
                                site.technical_exclusions.end());
                        }
                    }
                    if (current != nullptr)
                    {
                        // Two endpoints with the same name can still be different boundaries, so always resolve the pair
                        auto proven = resolve(pair, current);
                        if (proven.complete_region_atoms)
                        {
                            site.region_atoms = std::move(proven.stable_atom_ids);
                            site.complete_region_atoms = true;
                            site.technical_exclusions.clear();
                        }
                        else
                        {
                            site.region_atoms.clear();
                            site.complete_region_atoms = false;
                            site.technical_exclusions.insert(
                                site.technical_exclusions.end(),
                                proven.technical_exclusion_codes.begin(),
                                proven.technical_exclusion_codes.end());
                            std::sort(site.technical_exclusions.begin(),
                                      site.technical_exclusions.end());
                            site.technical_exclusions.erase(
                                std::unique(site.technical_exclusions.begin(),
                                            site.technical_exclusions.end()),
                                site.technical_exclusions.end());
                        }
                    }
                    pairs.push_back(pair);
                    products.sites.push_back(std::move(site));
                };
                if (current_all)
                {
                    for (const auto &item : *current_all)
                        append_site(item.first, true, &item.second);
                }
                else
                {
                    for (const auto &item : sites)
                        append_site(item.first, item.second, nullptr);
                }
                products.natives = std::move(native.native_regions);
                if (current_all)
                {
                    std::vector<std::string_view> all_atoms;
                    for (const auto &site : products.sites)
                        if (site.complete_region_atoms)
                            all_atoms.insert(all_atoms.end(), site.region_atoms.begin(),
                                             site.region_atoms.end());
                    for (const auto &region : products.natives)
                        if (region.complete_region_atoms)
                            all_atoms.insert(all_atoms.end(), region.region_atoms.begin(),
                                             region.region_atoms.end());
                    products.atom_universe =
                        p::region_atom_universe_sha256_views(std::move(all_atoms));
                }
            }
            support.clear();
            // nothing reads current_all after this, so clear it
            if (current_all)
                current_all->clear();

            if (context.inputHaplotypePaths.size() != physical.size() ||
                context.inputHaplotypeSteps.empty())
                throw std::invalid_argument(
                    "Context/source physical path cardinality differs or steps are absent");
            std::map<std::uint64_t, const p::source::Path *> by_ordinal;
            for (const auto &path : physical)
                if (!by_ordinal.emplace(path.source_record_ordinal, &path).second)
                    throw std::logic_error("duplicate source physical ordinal");
            p::HaplotypeCorpus corpus;
            std::uint32_t maximum_node = 0u;
            for (const auto &step : context.inputHaplotypeSteps)
                maximum_node = std::max(maximum_node, step.node);
            corpus.node_names.reserve(static_cast<std::size_t>(maximum_node) + 1u);
            for (std::uint64_t node = 0; node <= maximum_node; ++node)
                corpus.node_names.push_back(GraphIO::contextGraphNodeName(
                    context, spqr_compat::node{static_cast<std::uint32_t>(node)}));
            const p::HaplotypeCorpusView corpus_view{
                corpus.node_names, corpus.paths, context.inputHaplotypeSteps.size(),
                [&](std::uint64_t position)
                {
                    const auto &step = context.inputHaplotypeSteps.at(position);
                    return p::HaplotypeStep{step.node, step.is_reverse != 0u};
                }};
            std::set<std::string> required_nodes;
            std::set<std::uint64_t> seen;
            for (const auto &path : context.inputHaplotypePaths)
            {
                if (path.input_ordinal == std::numeric_limits<std::uint64_t>::max())
                    throw std::invalid_argument("Context physical ordinal overflows");
                const auto ordinal = path.input_ordinal + 1u;
                const auto found = by_ordinal.find(ordinal);
                if (!seen.insert(ordinal).second || found == by_ordinal.end())
                    throw std::invalid_argument("Context physical ordinal is duplicate or unbound");
                const auto &observed = *found->second;
                if (path.kind != observed.record_type || context_path_name(path) != observed.name ||
                    path.eligible != observed.eligible || path.step_begin > path.step_end ||
                    path.step_end > corpus_view.step_count ||
                    path.step_end - path.step_begin != observed.endpoints.size())
                    throw std::invalid_argument("Context/source physical path binding differs");
                for (std::size_t i = 0; i < observed.endpoints.size(); ++i)
                {
                    const auto step = corpus_view.step_at(path.step_begin + i);
                    const auto &evidence = observed.endpoints[i];
                    if (corpus.node_names.at(step.node) != evidence.name ||
                        step.reverse != evidence.reverse)
                        throw std::invalid_argument(
                            "Context/source path step or orientation differs");
                }
                const auto authority = mapping.records().find(observed.name);
                if (authority == mapping.records().end())
                    throw std::logic_error("mapped physical path vanished");
                if (!observed.eligible ||
                    authority->second.path_role != p::MappingPathRole::CohortHaplotype)
                    continue;
                corpus.paths.push_back({observed.name, path.step_begin, path.step_end});
                for (const auto &step : observed.endpoints)
                    required_nodes.insert(step.name);
            }
            if (corpus.paths.empty())
                throw std::invalid_argument("mapping selects no eligible cohort paths");
            const auto sequences = p::GfaSequenceIndex::build_required(
                options.source,
                std::vector<std::string>(required_nodes.begin(), required_nodes.end()));
            auto binding = options.binding;
            binding.source_sha256 = options.source_sha256;
            binding.mapping_sha256 = options.mapping_sha256;
            binding.region_atom_universe_sha256 = products.atom_universe;
            return p::write_export_bundle_streamed_no_clobber(
                options.output_directory, options.staging_parent, binding, options.names,
                products.sites, products.natives,
                [&](const p::PairTraversalVisitor &visitor) {
                    p::visit_pair_traversals(pairs, corpus_view, sequences, visitor,
                                             traversal_contexts);
                },
                before_commit);
        }
    }

    // Factors come straight from the decomposition, in order cut pairs, SPQR pairs, big cliques
    // Parts with 64 bit ids need full block cut data. Each component is read once
    static ci::Factors wide_partition_native_factors(const spi::MappedPartitionViews &mapped,
                                                     const spi::MappedGlobalNodeNamesView &names,
                                                     unsigned threads)
    {
        const auto &outer = mapped.index();
        if (outer.find_unique_section(spi::oriented_shards_section_type))
            throw std::invalid_argument("native wide factors require raw shards");
        if (const auto *profile = outer.find_unique_section(spi::graph_profile_section_type))
        {
            const auto bytes = outer.section_payload(*profile);
            if (bytes.size != 3u || std::memcmp(bytes.data, "raw", 3u) != 0)
                throw std::invalid_argument("native wide factors require raw profile");
        }
        spi::WidePartitionQuerySource source(mapped, names.trash_begin());
        ci::Factors result;
        std::vector<ci::NativeClique> block_pairs, cut_cliques, block_cliques;
        std::uint64_t edge_count = 0u, block_count = 0u;
        const auto append = [&](PartitionClassNativeSink &sink, bool cut)
        {
            auto &destination = cut ? result.native_cliques : block_pairs;
            for (auto &pair : sink.pairs)
                destination.push_back(std::move(pair));
            auto &cliques = cut ? cut_cliques : block_cliques;
            for (auto &clique : sink.cliques)
                cliques.push_back(std::move(clique));
        };
        for (std::size_t shard = 0; shard < source.shard_count(); ++shard)
        {
            const auto bound = source.bind_shard(shard);
            edge_count += bound.topology.counts().edges;
            st::SnarlWorkspace workspace;
            PartitionClassNativeSink cut(names);
            const auto components = bound.topology.components();
            for (std::uint64_t c = 0; c < components.size; ++c)
                st::emit_cut_snarl_factors(bound.topology, components.at(c), c, workspace, cut);
            append(cut, true);
            const auto blocks = bound.topology.blocks();
            for (std::uint64_t i = 0; i < blocks.size; ++i)
            {
                const auto block = blocks.at(i);
                ++block_count;
                if (block.node_end - block.node_begin < 3u ||
                    block.input_edge_end - block.input_edge_begin < 2u)
                    continue;
                const auto tree = bound.tree(block.block, i);
                if (!tree || !tree->has_transient_parent_edges() || !tree->has_s_memberships() ||
                    tree->input_edge_count() != block.input_edge_end - block.input_edge_begin)
                    throw std::invalid_argument(
                        "native wide factors require bound complete raw tree");
                const auto plan = st::build_spqr_traversal_plan(*tree);
                const auto workers = tree->tree_node_count() >= 100000u ? threads : 1u;
                const st::SpqrSubtreeSchedule schedule(*tree, plan, workers);
                std::vector<std::unique_ptr<PartitionClassNativeSink>> lanes;
                std::vector<st::RawTopologySink *> sinks;
                for (unsigned lane = 0; lane < workers; ++lane)
                {
                    lanes.emplace_back(std::make_unique<PartitionClassNativeSink>(names));
                    sinks.push_back(lanes.back().get());
                }
                st::run_parallel_spqr_snarl_kernel(*tree, bound.topology, block, plan, schedule,
                                                   workspace, sinks);
                for (auto &lane : lanes)
                    append(*lane, false);
            }
            if (block_count < bound.bridge_blocks)
                throw std::logic_error("native wide bridge coverage underflow");
            block_count -= bound.bridge_blocks; // bridges are not stored as SPQR blocks
        }
        if (edge_count != outer.global_counts().edges ||
            block_count != outer.global_counts().blocks)
            throw std::invalid_argument("native wide factors incomplete structural coverage");
        for (auto &pair : block_pairs)
            result.native_cliques.push_back(std::move(pair));
        for (auto &clique : cut_cliques)
            result.native_cliques.push_back(std::move(clique));
        for (auto &clique : block_cliques)
            result.native_cliques.push_back(std::move(clique));
        return result;
    }

    haplobubble::CompactCandidates
    extract_partition_native_factors(const spi::MappedPartitionViews &mapped, unsigned threads)
    {
        if (!mapped.valid() || threads == 0)
            throw std::invalid_argument("native partition factor owner/workers");
        const auto &outer = mapped.index();
        const auto *section = outer.find_unique_section(spi::global_node_names_section_type);
        if (!section)
            throw std::invalid_argument("native partition factors require GLOBNAME");
        const auto names =
            spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*section));
        if (names.count() != outer.global_counts().nodes ||
            names.count() > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("native partition factor name domain");
        PartitionClassCounters counts;
        bool wide = spi::wide_query_detail::has_complete_components(outer);
        if (const auto *section = outer.find_unique_section(spi::block_cut_section_type))
        {
            const auto bytes = outer.section_payload(*section);
            const auto manifest = spi::wide_query_detail::read(
                bytes, [&](std::istream &input)
                { return spi::BlockCutManifest::read(input, bytes.size); });
            for (const auto &block : manifest.blocks)
                wide |= (block.flags & spi::block_cut_wide_spqr_flag) != 0u;
        }
        auto factors = wide ? wide_partition_native_factors(mapped, names, threads)
                            : partition_class_factors(mapped, names, threads, counts, false);
        if (!factors.raw_pairs.empty())
            throw std::logic_error("native partition factors acquired raw separators");
        haplobubble::CompactCandidates result;
        result.snarls.reserve(factors.native_cliques.size());
        for (auto &input : factors.native_cliques)
        {
            if (input.kind != ci::FactorKind::NativeSnarl)
                throw std::logic_error("native partition factor kind changed");
            haplobubble::CompactSnarlClique output;
            output.default_nontrivial = input.default_nontrivial;
            output.trivial_pairs = std::move(input.trivial_pairs);
            output.endpoints.reserve(input.sides.size());
            for (auto &side : input.sides)
                output.endpoints.push_back({std::move(side.name), side.reverse});
            result.snarls.push_back(std::move(output));
        }
        return result;
    }

    haplobubble::CompactEvidence
    partition_native_haplotype_evidence(const spi::MappedPartitionViews &mapped)
    {
        const auto &outer = mapped.index();
        const auto *names_section = outer.find_unique_section(spi::global_node_names_section_type);
        const auto *paths_section = outer.find_unique_section(spi::global_haplotypes_section_type);
        if (!names_section || !paths_section)
            throw std::invalid_argument(
                "native partition haplotypes require GLOBNAME and explicit GLOBHAPS");
        const auto names =
            spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*names_section));
        const auto bytes = outer.section_payload(*paths_section);
        ClassMappedStream buffer(bytes);
        std::istream input(&buffer);
        const auto physical = spi::GlobalHaplotypes::read(input, bytes.size);
        if (names.count() != outer.global_counts().nodes || !physical.has_explicit_eligibility())
            throw std::invalid_argument(
                "native partition haplotypes require exact names and explicit eligibility");
        physical.validate();
        if (!physical.has_explicit_eligibility() || names.count() != physical.graph_nodes ||
            names.count() > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument(
                "native partition evidence requires u32 names and explicit eligibility");
        if (physical.paths.empty() != physical.steps.empty())
            throw std::invalid_argument("native partition evidence has incomplete paths/steps");
        if (physical.paths.empty())
            return {};
        const auto node_count = static_cast<std::uint32_t>(names.count());
        haplobubble::CompactEvidence result;
        std::vector<haplobubble::NameId> node_name_ids(node_count);
        std::vector<std::uint8_t> generated(node_count);
        std::unordered_map<std::string, haplobubble::NameId> name_ids;
        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            const auto view = names.name(node);
            const std::string name = view.is_numeric() ? std::to_string(view.numeric_value())
                                                       : std::string(view.string_view_value());
            auto found = name_ids.find(name);
            if (found == name_ids.end())
            {
                if (result.names.size() >= std::numeric_limits<haplobubble::NameId>::max())
                    throw std::length_error("too many native partition graph names");
                const auto id = static_cast<haplobubble::NameId>(result.names.size());
                result.names.push_back(name);
                found = name_ids.emplace(name, id).first;
            }
            node_name_ids[node] = found->second;
            generated[node] = name == "_trash" || spqr_generated_name::is_trash_name(name, node);
        }
        // Fill records from the global haplotype data only, and path names are not parsed
        // An empty sample name means none was given
        std::unordered_map<std::string, std::uint32_t> samples;
        std::vector<spqr_index::HaplotypePathRecord> records;
        records.reserve(physical.paths.size());
        for (const auto &path : physical.paths)
        {
            spqr_index::HaplotypePathRecord record;
            if (!path.sample.empty())
            {
                auto found = samples.find(path.sample);
                if (found == samples.end())
                {
                    if (samples.size() >= spqr_index::invalid_id)
                        throw std::length_error("too many native partition samples");
                    found = samples.emplace(path.sample, static_cast<std::uint32_t>(samples.size()))
                                .first;
                }
                record.sample = found->second;
            }
            record.haplotype = path.haplotype;
            record.sense = path.sense;
            record.flags = path.eligible ? 0 : spqr_index::haplotype_path_ineligible_flag;
            record.step_begin = path.step_begin;
            record.step_end = path.step_end;
            records.push_back(record);
        }
        return haplobubble::compact_evidence_from_native_records(
            std::move(result), node_name_ids, generated, records,
            static_cast<std::uint64_t>(physical.steps.size()),
            [&](std::size_t i)
            {
                const auto node = physical.steps.nodes[i];
                if (node > std::numeric_limits<std::uint32_t>::max())
                    throw std::invalid_argument("native partition evidence node exceeds u32");
                spqr_index::HaplotypeStepRecord step;
                step.node = static_cast<std::uint32_t>(node);
                step.is_reverse = physical.steps.reverse[i];
                return step;
            });
    }

    std::optional<ProvenanceExportOptions> parse_provenance_export_cli(int argc, char **argv)
    {
        if (argc < 3 || std::string_view(argv[1]) != "stats" ||
            std::string_view(argv[2]) != "export")
            return std::nullopt;
        bool requested = false;
        for (int i = 3; i + 1 < argc; ++i)
            if (std::string_view(argv[i]) == "--records" &&
                std::string_view(argv[i + 1]) == "regions")
                requested = true;
        if (!requested)
            return std::nullopt;
        std::map<std::string, std::string> values;
        const std::set<std::string> allowed{"--records",
                                            "--source",
                                            "--mapping",
                                            "--output-directory",
                                            "--staging-parent",
                                            "--source-sha256",
                                            "--mapping-sha256",
                                            "--dataset-id",
                                            "--biological-release",
                                            "--cohort-id",
                                            "--physical-input-id",
                                            "--required-haplotype-slots",
                                            "--threads",
                                            "--candidate-universe",
                                            "--sites-name",
                                            "--native-regions-name",
                                            "--traversals-name",
                                            "--receipt-name"};
        for (int i = 3; i < argc; ++i)
        {
            const std::string flag(argv[i]);
            if (!allowed.count(flag))
                throw std::invalid_argument("unknown regions export option: " + flag);
            if (++i >= argc || argv[i] == nullptr || std::string_view(argv[i]).empty())
                throw std::invalid_argument("missing value after " + flag);
            if (!values.emplace(flag, argv[i]).second)
                throw std::invalid_argument("duplicate regions export option: " + flag);
        }
        for (const auto &flag : allowed)
            if (!values.count(flag))
                throw std::invalid_argument("required regions export option: " + flag);
        if (values.at("--records") != "regions")
            throw std::invalid_argument("regions record type is required");
        ProvenanceExportOptions options;
        options.source = values.at("--source");
        options.mapping = values.at("--mapping");
        options.output_directory = values.at("--output-directory");
        options.staging_parent = values.at("--staging-parent");
        options.source_sha256 = values.at("--source-sha256");
        options.mapping_sha256 = values.at("--mapping-sha256");
        options.binding.dataset_id = values.at("--dataset-id");
        options.binding.biological_release = values.at("--biological-release");
        options.binding.cohort_id = values.at("--cohort-id");
        options.binding.physical_input_id = values.at("--physical-input-id");
        options.binding.candidate_universe = values.at("--candidate-universe");
        const auto &slots = values.at("--required-haplotype-slots");
        std::size_t begin = 0u;
        do
        {
            const auto end = slots.find(',', begin);
            options.binding.required_haplotype_slots.push_back(slots.substr(begin, end - begin));
            if (end == std::string::npos)
                break;
            begin = end + 1u;
        } while (begin <= slots.size());
        options.names = {values.at("--sites-name"), values.at("--native-regions-name"),
                         values.at("--traversals-name"), values.at("--receipt-name")};
        const auto &threads = values.at("--threads");
        const auto parsed =
            std::from_chars(threads.data(), threads.data() + threads.size(), options.threads);
        if (parsed.ec != std::errc{} || parsed.ptr != threads.data() + threads.size())
            throw std::invalid_argument("invalid --threads");
        validate_options(options);
        return options;
    }

    provenance::ExportBundlePublication
    run_provenance_export(const ProvenanceExportOptions &options,
                          const std::function<void()> &solve_native)
    {
        validate_options(options);
        if (!solve_native)
            throw std::invalid_argument("production native solver callback is required");
        const FileStamp source_stamp(options.source), mapping_stamp(options.mapping);
        if (bfcore::sha256_file_hex(options.source) != options.source_sha256 ||
            bfcore::sha256_file_hex(options.mapping) != options.mapping_sha256)
            throw std::invalid_argument(
                "source or mapping SHA-256 does not match explicit binding");
        const auto mapping = p::IndividualHaplotypeMapping::read_tsv(
            options.mapping, {options.binding.biological_release, options.binding.cohort_id,
                              options.binding.required_haplotype_slots});
        const auto physical = p::source::read_gfa_paths(options.source);
        if (physical.empty())
            throw std::invalid_argument("source GFA has no physical P/W evidence");
        std::optional<CurrentAllSites> current_all;
        if (options.binding.candidate_universe == current_all_candidate_universe)
            current_all.emplace(collect_current_all_sites(options));
        return with_native_source_solve(
            options.source, options.output_directory, options.threads, solve_native,
            [&](const Context &context, p::NativeProvenanceCollector &collector)
            {
                return collect_and_export_products(
                    context, options, mapping, physical, collector,
                    current_all ? &*current_all : nullptr,
                    [&]
                    {
                        source_stamp.require_unchanged(options.source);
                        mapping_stamp.require_unchanged(options.mapping);
                    });
            });
    }

    std::optional<ClassExportOptions> parse_class_export_cli(int argc, char **argv)
    {
        if (argc < 3 || std::string_view(argv[1]) != "stats" ||
            std::string_view(argv[2]) != "export")
            return std::nullopt;
        bool requested = false;
        for (int i = 3; i + 1 < argc; ++i)
            if (std::string_view(argv[i]) == "--records" &&
                std::string_view(argv[i + 1]) == "classes")
                requested = true;
        if (!requested)
            return std::nullopt;
        const std::set<std::string> allowed{
            "--records",         "--source",      "--source-sha256", "--candidate-universe",
            "--output",          "--report",      "--threads",       "--selection",
            "--include-trivial", "--sp-compress", "--index",         "--index-sha256"};
        std::map<std::string, std::string> values;
        for (int i = 3; i < argc; ++i)
        {
            std::string flag(argv[i]);
            if (flag == "-o")
                flag = "--output";
            if (!allowed.count(flag))
                throw std::invalid_argument("unknown classes export option: " + flag);
            if (++i >= argc || argv[i] == nullptr || std::string_view(argv[i]).empty())
                throw std::invalid_argument("missing value after " + flag);
            if (!values.emplace(flag, argv[i]).second)
                throw std::invalid_argument("duplicate classes export option: " + flag);
        }
        for (const auto &flag : allowed)
            if (flag != "--sp-compress" && flag != "--source" && flag != "--index" &&
                flag != "--index-sha256" && !values.count(flag))
                throw std::invalid_argument("required classes export option: " + flag);
        if (values.at("--records") != "classes")
            throw std::invalid_argument("classes record type is required");
        ClassExportOptions options;
        if (values.count("--source"))
            options.source = values.at("--source");
        if (values.count("--index"))
            options.index = values.at("--index");
        if (values.count("--index-sha256"))
            options.index_sha256 = values.at("--index-sha256");
        options.source_sha256 = values.at("--source-sha256");
        options.candidate_universe = values.at("--candidate-universe");
        options.output = values.at("--output");
        options.report = values.at("--report");
        options.selection = values.at("--selection");
        if (values.count("--sp-compress"))
            options.sp_compress = values.at("--sp-compress");
        const auto &trivial = values.at("--include-trivial");
        if (trivial != "true" && trivial != "false")
            throw std::invalid_argument("--include-trivial requires true or false");
        options.include_trivial = trivial == "true";
        const auto &threads = values.at("--threads");
        const auto parsed =
            std::from_chars(threads.data(), threads.data() + threads.size(), options.threads);
        if (parsed.ec != std::errc{} || parsed.ptr != threads.data() + threads.size())
            throw std::invalid_argument("invalid --threads");
        validate_class_options(options);
        return options;
    }

    ClassExportPublication run_class_export(const ClassExportOptions &options,
                                            const std::function<void()> &solve_native)
    {
        validate_class_options(options);
        if (!solve_native)
            throw std::invalid_argument("production native solver callback is required");
        const auto wall_start = std::chrono::system_clock::now();
        const auto mono_start = std::chrono::steady_clock::now();
        const bool index_input = !options.index.empty();
        const auto &input = index_input ? options.index : options.source;
        const FileStamp source_stamp(input);
        if (bfcore::sha256_file_hex(input) !=
            (index_input ? options.index_sha256 : options.source_sha256))
            throw std::invalid_argument("classes input SHA-256 does not match explicit binding");
        const auto source_verified = StatsClock::now();
        std::vector<p::source::Path> physical;
        double paths_read_s = 0;
        std::uint64_t loaded_blocks = 0;
        if (!index_input)
        {
            physical = p::source::read_gfa_paths(input);
            paths_read_s = phase_seconds(source_verified, StatsClock::now());
        }
        NativeSolvePhases native_phases;
        double factor_and_profile_build_s = 0;
        const bool partitioned_input = index_input && spi::is_partitioned(input.string());
        PartitionClassCounters partition_counts;
        auto index = [&]() -> ci::Index
        {
            if (partitioned_input)
            {
                const auto open_begin = StatsClock::now();
                spi::MappedPartitionViews mapped(input.string());
                native_phases.graph_read_s = phase_seconds(open_begin, StatsClock::now());
                const auto evidence_begin = StatsClock::now();
                auto evidence = bind_partition_class_evidence(mapped, options.source_sha256);
                paths_read_s = phase_seconds(evidence_begin, StatsClock::now());
                const auto factors_begin = StatsClock::now();
                auto factors = partition_class_factors(mapped, evidence.names, options.threads,
                                                       partition_counts);
                native_phases.native_solve_s = phase_seconds(factors_begin, StatsClock::now());
                const auto profile_begin = StatsClock::now();
                auto built =
                    build_partition_class_index(evidence, factors, options.include_trivial);
                factor_and_profile_build_s = phase_seconds(profile_begin, StatsClock::now());
                return built;
            }
            return with_native_source_solve(
                input, options.output, options.threads, solve_native,
                [&](const Context &context, p::NativeProvenanceCollector &)
                {
                    const auto begin = StatsClock::now();
                    loaded_blocks = context.statsProvenanceLoadedBlocks;
                    auto built = ci::build_index(physical, class_factors_before_products(context),
                                                 ci::Selection::All, options.include_trivial);
                    factor_and_profile_build_s = phase_seconds(begin, StatsClock::now());
                    return built;
                },
                &native_phases,
                options.sp_compress == "on" ? Context::SpCompressMode::On
                                            : Context::SpCompressMode::MacroDirect,
                index_input,
                [&](const Context &context)
                {
                    if (index_input)
                    {
                        const auto begin = StatsClock::now();
                        physical = class_paths_from_index(*context.spqrIndex);
                        paths_read_s = phase_seconds(begin, StatsClock::now());
                    }
                });
        }();
        const auto classify_begin = StatsClock::now();
        const auto counts = ci::count_classes(index);
        const auto classify_end = StatsClock::now();
        source_stamp.require_unchanged(input);
        validate_class_options(options);

        secure_temp::PrivateDirectory directory(publication_parent(options.output).string(),
                                                "classes publication");
        const auto output_name = options.output.filename().string();
        const auto report_name = options.report.filename().string();
        require_absent_at(directory, output_name);
        require_absent_at(directory, report_name);
        StagedClassFile artifact(directory);
        const auto write_begin = StatsClock::now();
        ci::write_index(artifact.stream(), index);
        const auto serialized = StatsClock::now();
        artifact.seal();
        const auto mono_end = std::chrono::steady_clock::now();
        const auto wall_end = std::chrono::system_clock::now();
        const auto unix_ns = [](auto time) {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch())
                .count();
        };
        const auto elapsed_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(mono_end - mono_start).count();
        std::string receipt =
            "{\"schema\":\"bubblefinder.stats.classes-export-receipt/v1\","
            "\"status\":\"PASS\",\"producer\":\"BubbleFinder\",\"records\":\"classes\","
            "\"format\":\"pair-index-v2\",\"carrier_semantics\":\"source-sample-haplotype-fragment-or/v1\"";
        receipt += ",\"source_path\":" + p::json_string(options.source.string());
        receipt += ",\"source_sha256\":" + p::json_string(options.source_sha256);
        receipt += ",\"route\":" + p::json_string(index_input ? "index" : "source");
        receipt += ",\"index_path\":" + (index_input ? p::json_string(input.string()) : "null");
        receipt +=
            ",\"index_sha256\":" + (index_input ? p::json_string(options.index_sha256) : "null");
        receipt += ",\"source_binding\":" +
                   p::json_string(
                       partitioned_input
                           ? "CARRMETA-strict-source-v1;verified-GLOBNAME-GLOBHAPS-payload-sha256"
                       : index_input ? "caller-declared;requires-external-index-creation-receipt"
                                     : "verified-input-sha256");
        receipt += ",\"input_layout\":" + p::json_string(partitioned_input ? "partitioned-outer-v4"
                                                         : index_input     ? "raw-monolithic"
                                                                           : "source");
        if (partitioned_input)
        {
            receipt +=
                ",\"partitioned_classes\":{\"contract\":\"historical-native-occurrences-plus-alt-filtered-parent-arcs/v1\"";
            receipt += ",\"structural_owner_opens\":1,\"source_reads\":0,\"spqr_builds\":0";
            receipt += ",\"snapshot_reconstructions\":0,\"persisted_bubble_sections_consumed\":0";
            receipt +=
                ",\"sp_compress_effective\":\"not-applied;borrow-stored-normalized-raw-trees\"";
            receipt +=
                ",\"structural_preflight\":\"fresh-section-binding-and-all-block-navigation-checks;not-constant-time;included-native_solve\"";
            receipt +=
                ",\"native_order\":\"pairs-first-then-original-CUT-cliques;shard-block-lane-order;no-factor-dedup\"";
            receipt += ",\"shards\":" + std::to_string(partition_counts.shards);
            receipt += ",\"raw_blocks\":" + std::to_string(partition_counts.raw_blocks);
            receipt += ",\"raw_tree_blocks\":" + std::to_string(partition_counts.raw_tree_blocks);
            receipt += ",\"raw_tree_nodes\":" + std::to_string(partition_counts.raw_tree_nodes);
            receipt += ",\"directed_tree_blocks\":" +
                       std::to_string(partition_counts.directed_tree_blocks);
            receipt += ",\"parent_arc_occurrences\":" +
                       std::to_string(partition_counts.parent_arc_occurrences);
            receipt += ",\"raw_factors_before_unique\":" +
                       std::to_string(partition_counts.raw_factors_before_unique);
            receipt += ",\"native_pair_occurrences\":" +
                       std::to_string(partition_counts.native_pair_occurrences);
            receipt +=
                ",\"native_cut_cliques\":" + std::to_string(partition_counts.native_cut_cliques) +
                "}";
        }
        receipt += ",\"loaded_macro_blocks\":" + std::to_string(loaded_blocks);
        receipt += ",\"index_rebuild_fallback_allowed\":false";
        receipt += ",\"candidate_universe\":" + p::json_string(options.candidate_universe);
        receipt += ",\"sp_compress\":" + p::json_string(options.sp_compress);
        receipt += ",\"selection\":\"all\",\"include_trivial\":";
        receipt += options.include_trivial ? "true" : "false";
        receipt += ",\"threads\":" + std::to_string(options.threads);
        receipt += ",\"artifact_path\":" + p::json_string(directory.child_path(output_name));
        receipt += ",\"artifact_sha256\":" + p::json_string(artifact.sha256);
        receipt += ",\"artifact_bytes\":" + std::to_string(artifact.bytes);
        receipt +=
            ",\"counters\":{\"source_path_count\":" + std::to_string(index.source_path_count);
        receipt +=
            ",\"excluded_source_path_count\":" + std::to_string(index.excluded_source_path_count);
        receipt += ",\"source_carrier_count\":" + std::to_string(index.carriers.size());
        receipt += ",\"candidate_endpoint_count\":" + std::to_string(index.endpoints.size());
        receipt += ",\"native_clique_count\":" + std::to_string(index.native_cliques.size());
        receipt +=
            ",\"raw_separator_factor_count\":" + std::to_string(index.raw_pairs.size()) + "}";
        receipt +=
            ",\"class_counts\":{\"identity\":\"unordered-bare-endpoint-union\",\"isobubble_count\":" +
            std::to_string(counts.iso);
        receipt += ",\"allobubble_count\":" + std::to_string(counts.allo);
        receipt += ",\"unknown_count\":" + std::to_string(counts.unknown) + "}";
        receipt += ",\"phase_times_s\":{\"source_validation\":" +
                   std::to_string(phase_seconds(mono_start, source_verified));
        receipt += ",\"source_paths\":" + std::to_string(paths_read_s);
        receipt += ",\"graph_read\":" + std::to_string(native_phases.graph_read_s);
        receipt += ",\"native_solve\":" + std::to_string(native_phases.native_solve_s);
        receipt += ",\"factor_and_profile_build\":" + std::to_string(factor_and_profile_build_s);
        receipt +=
            ",\"class_count\":" + std::to_string(phase_seconds(classify_begin, classify_end));
        receipt += ",\"serialization\":" + std::to_string(phase_seconds(write_begin, serialized));
        receipt +=
            ",\"artifact_flush_and_hash\":" + std::to_string(phase_seconds(serialized, mono_end)) +
            "}";
        receipt +=
            ",\"phase_contract\":\"disjoint-exclusive-intervals;complete-window-also-includes-context-lifetime-and-safety-checks;no-legacy-timer-substitution\"";
        receipt += ",\"timer_window\":{\"scope\":\"input-hash-through-index-staging-fsync-and-hash;"
                   "excludes-publication-and-report\",\"start_unix_ns\":" +
                   std::to_string(unix_ns(wall_start));
        receipt += ",\"end_unix_ns\":" + std::to_string(unix_ns(wall_end));
        receipt += ",\"elapsed_ns\":" + std::to_string(elapsed_ns) + "}";
        receipt +=
            ",\"publication_contract\":\"artifact-first-report-last-no-replace;missing-report-is-incomplete\"}\n";
        StagedClassFile report(directory);
        if (std::fwrite(receipt.data(), 1u, receipt.size(), report.stream()) != receipt.size())
            throw std::runtime_error("cannot write classes report staging file");
        report.seal();
        source_stamp.require_unchanged(input);
        require_absent_at(directory, output_name);
        require_absent_at(directory, report_name);
        artifact.publish(output_name);
        report.publish(report_name);
        ClassExportPublication publication;
        publication.output = directory.child_path(output_name);
        publication.report = directory.child_path(report_name);
        publication.artifact_sha256 = artifact.sha256;
        publication.artifact_bytes = artifact.bytes;
        publication.report_sha256 = report.sha256;
        publication.report_bytes = report.bytes;
        return publication;
    }

    std::optional<int> maybe_run_structure_build(int argc, char **argv,
                                                 const std::function<void()> &solve)
    {
        if (argc < 3 || std::string_view(argv[1]) != "stats" ||
            std::string_view(argv[2]) != "build")
            return std::nullopt;
        const std::set<std::string> allowed{"--source",  "--source-sha256", "--representation",
                                            "--profile", "--output",        "--report",
                                            "--threads"};
        std::map<std::string, std::string> values;
        for (int i = 3; i < argc; ++i)
        {
            const std::string flag(argv[i]);
            if (!allowed.count(flag) || i + 1 >= argc || !values.emplace(flag, argv[i + 1]).second)
                throw std::invalid_argument("stats build: unknown, repeated or incomplete option " +
                                            flag);
            ++i;
        }
        for (const auto &flag : allowed)
            if (!values.count(flag) || values.at(flag).empty())
                throw std::invalid_argument("stats build requires " + flag);
        const bool partitioned = values.at("--representation") == "partitioned";
        if (!partitioned && values.at("--representation") != "raw-monolithic")
            throw std::invalid_argument("stats build: unsupported structure representation");
        const bool carriers = values.at("--profile") == "carriers";
        if (!carriers && values.at("--profile") != "topology")
            throw std::invalid_argument("stats build --profile requires topology or carriers");
        const fs::path source = values.at("--source"), output = values.at("--output"),
                       report = values.at("--report");
        if (output.extension() != ".spqri")
            throw std::invalid_argument("stats build output must end with .spqri");
        const auto extension = source.extension().string();
        if (extension != ".gfa" && extension != ".gfa1" && extension != ".gfa2" &&
            !(partitioned && extension == ".gbz"))
            throw std::invalid_argument(
                "stats build requires GFA, or GBZ with partitioned representation");
        unsigned threads = 0;
        const auto &number = values.at("--threads");
        const auto parsed = std::from_chars(number.data(), number.data() + number.size(), threads);
        if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size() || !threads ||
            threads > INT_MAX)
            throw std::invalid_argument("stats build has an invalid worker count");
        require_hash(values.at("--source-sha256"), "source_sha256");
        secure_temp::PrivateDirectory directory(publication_parent(output).string(),
                                                "structure publication");
        secure_temp::PrivateDirectory report_directory(publication_parent(report).string(),
                                                       "structure report");
        if (directory.path() != report_directory.path() || output.filename() == report.filename())
            throw std::invalid_argument("stats build output and report must be distinct siblings");
        require_absent_at(directory, output.filename().string());
        require_absent_at(directory, report.filename().string());
        bfcore::require_regular_file_publication(directory);
        if (!solve)
            throw std::invalid_argument("stats build requires the production structure builder");
        const FileStamp before(source);
        const auto begin = StatsClock::now();
        if (bfcore::sha256_file_hex(source) != values.at("--source-sha256"))
            throw std::invalid_argument("stats build source SHA mismatch");
        const auto verified = StatsClock::now();
        if (partitioned)
        {
            spqr_index::NativeStructuralReadyRequest request;
            request.input_path = source.string();
            request.scratch_anchor_path = output.string();
            request.threads = threads;
            request.include_haplotypes = carriers;
            request.include_directed = true;
            request.retain_serialization_state = true;
            request.allow_wide_components = true;
            auto ready = spqr_index::build_native_gfa_structural_ready(request);
            const auto prepared = StatsClock::now();
            before.require_unchanged(source);
            struct PrivateOutput
            {
                const secure_temp::PrivateDirectory &directory;
                secure_temp::CreatedFile file;
                ~PrivateOutput()
                {
                    if (file.fd >= 0)
                        ::close(file.fd);
                    if (!file.name.empty())
                        ::unlinkat(directory.fd(), file.name.c_str(), 0);
                }
            } staged{directory, directory.create_temp(".bf-structure-", ".spqri")};
            const int reservation = std::exchange(staged.file.fd, -1);
            if (::close(reservation) != 0)
                throw std::runtime_error("cannot close structure reservation");
            const auto path = directory.child_path(staged.file.name);
            const auto resident_bytes = []() -> std::uint64_t
            {
                std::ifstream statm("/proc/self/statm");
                std::uint64_t virtual_pages = 0, resident_pages = 0;
                const long page_size = ::sysconf(_SC_PAGESIZE);
                if (!(statm >> virtual_pages >> resident_pages) || page_size <= 0 ||
                    resident_pages > std::numeric_limits<std::uint64_t>::max() /
                                         static_cast<std::uint64_t>(page_size))
                    throw std::runtime_error("cannot observe serialization resident memory");
                return resident_pages * static_cast<std::uint64_t>(page_size);
            };
            const auto rss_before = resident_bytes();
            const auto write_begin = StatsClock::now();
            ready.write_partitioned(path, threads);
            // Time includes flush and close, but not hashing or report writing
            const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
            if (fd < 0)
                throw std::runtime_error("cannot reopen serialized structure");
            const int sync_status = ::fsync(fd);
            const int close_status = ::close(fd);
            if (sync_status || close_status)
                throw std::runtime_error("cannot durably close serialized structure");
            const auto written = StatsClock::now();
            const auto rss_after = resident_bytes();
            const auto bytes = fs::file_size(path);
            const auto digest = bfcore::sha256_file_hex(path);
            const auto &cert = ready.certificate();
            struct rusage usage
            {
            };
            if (::getrusage(RUSAGE_SELF, &usage) != 0)
                throw std::runtime_error("cannot read process RSS");
            const auto mono_ns = [](auto point) {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(
                           point.time_since_epoch())
                    .count();
            };
            std::string receipt =
                "{\"schema\":\"bubblefinder.stats.structure-build-receipt/v1\",\"status\":\"PASS\"";
            receipt += ",\"representation\":\"partitioned\",\"format\":\"outer-v4\",\"profile\":" +
                       p::json_string(values.at("--profile"));
            receipt += ",\"source_path\":" + p::json_string(source.string()) +
                       ",\"source_sha256\":" + p::json_string(values.at("--source-sha256"));
            receipt += ",\"artifact_path\":" +
                       p::json_string(directory.child_path(output.filename().string()));
            receipt += ",\"artifact_sha256\":" + p::json_string(digest) +
                       ",\"artifact_bytes\":" + std::to_string(bytes);
            receipt +=
                ",\"threads\":" + std::to_string(threads) + ",\"bubble_answers_persisted\":false";
            receipt += ",\"raw_tree_blocks\":" + std::to_string(cert.raw_tree_blocks) +
                       ",\"directed_tree_blocks\":" + std::to_string(cert.directed_blocks);
            receipt += ",\"bubble_kernel_calls\":" + std::to_string(cert.bubble_kernel_calls);
            receipt += ",\"wide_components\":" + std::to_string(cert.wide_components);
            receipt += ",\"directed_omitted_wide_components\":" +
                       std::to_string(cert.directed_omitted_wide_components);
            receipt +=
                ",\"directed_coverage\":" +
                p::json_string(cert.directed_omitted_wide_components
                                   ? "narrow-components-only;wide-raw-WBSPQR-and-WGRAPH-complete"
                                   : "complete");
            receipt +=
                ",\"serialization_begin_monotonic_ns\":" + std::to_string(mono_ns(write_begin));
            receipt += ",\"serialization_end_monotonic_ns\":" + std::to_string(mono_ns(written));
            receipt += ",\"phase_times_s\":{\"source_validation\":" +
                       std::to_string(phase_seconds(begin, verified));
            receipt += ",\"prepare_complete_structure\":" +
                       std::to_string(phase_seconds(verified, prepared));
            receipt +=
                ",\"serialization\":" + std::to_string(phase_seconds(write_begin, written)) + "}";
            receipt += ",\"write_time_s\":" + std::to_string(phase_seconds(write_begin, written));
            receipt += ",\"process_peak_rss_bytes\":" +
                       std::to_string(static_cast<std::uint64_t>(usage.ru_maxrss) * 1024u);
            receipt += ",\"serialization_rss_before_bytes\":" + std::to_string(rss_before);
            receipt += ",\"serialization_rss_after_bytes\":" + std::to_string(rss_after);
            receipt +=
                ",\"rss_scope\":\"whole-process-including-preparation;not-serialization-only\"";
            receipt +=
                ",\"timing_scope\":\"complete-prepared-structures-through-file-fsync-and-close;excludes-source-read-decomposition-hash-owner-release\"}\n";
            StagedClassFile report_file(directory);
            if (std::fwrite(receipt.data(), 1, receipt.size(), report_file.stream()) !=
                receipt.size())
                throw std::runtime_error("cannot write partitioned structure report");
            report_file.seal();
            before.require_unchanged(source);
            if (::linkat(directory.fd(), staged.file.name.c_str(), directory.fd(),
                         output.filename().c_str(), 0) != 0)
                throw std::runtime_error(
                    "cannot publish partitioned structure without replacement");
            if (::fsync(directory.fd()) != 0)
                throw std::runtime_error("cannot sync structure publication");
            report_file.publish(report.filename().string());
            return 0;
        }
        auto physical =
            carriers ? p::source::read_gfa_paths(source) : std::vector<p::source::Path>{};
        const auto evidence_read = StatsClock::now();
        std::unique_ptr<spqr_index::IndexedSpqrTree> structure;
        double read_s = 0, evidence_binding_s = 0, decomposition_s = 0;
        {
            Context context;
            context.graphPath = source.string();
            context.outputPath = output.string();
            context.inputFormat = Context::InputFormat::Gfa;
            context.compression = Context::Compression::None;
            context.gfaInput = true;
            context.bubbleType = Context::BubbleType::SPQR_TREE_ONLY;
            context.spqrTreeView = "raw";
            context.spqrTreeViewExplicit = true;
            context.spqrHaplotypes = carriers;
            context.retainSpqrReadyState = true;
            context.spqriMacroTreeCache = true;
            context.statsBuildCompleteMacroCache = true;
            context.threads = threads;
            context.threadsExplicit = true;
            ContextOverride context_scope(context);
            RootPolicyScope root_scope;
            const auto reading = StatsClock::now();
            if (GraphIO::readGraphDynamic())
                throw std::invalid_argument("stats build raw-monolithic source exceeds u32");
            const auto read_done = StatsClock::now();
            read_s = phase_seconds(reading, read_done);
            if (carriers)
            {
                if (physical.size() != context.inputHaplotypePaths.size())
                    throw std::runtime_error(
                        "stats build source path count differs between parsers");
                std::uint64_t step_end = 0;
                for (std::size_t i = 0; i < physical.size(); ++i)
                {
                    const auto &path = physical[i];
                    auto &record = context.inputHaplotypePaths[i];
                    if (path.source_record_ordinal != record.input_ordinal + 1 ||
                        path.record_type != record.kind || path.name != context_path_name(record) ||
                        path.eligible != record.eligible || record.step_begin != step_end ||
                        record.step_end < record.step_begin ||
                        record.step_end > context.inputHaplotypeSteps.size() ||
                        record.step_end - record.step_begin != path.endpoints.size())
                        throw std::runtime_error(
                            "stats build cannot bind source carrier evidence to parsed paths");
                    for (std::size_t k = 0; k < path.endpoints.size(); ++k)
                    {
                        const auto &step = context.inputHaplotypeSteps[record.step_begin + k];
                        if (step.is_reverse > 1 ||
                            bool(step.is_reverse) != path.endpoints[k].reverse ||
                            GraphIO::contextGraphNodeName(context, spqr_compat::node{step.node}) !=
                                path.endpoints[k].name)
                            throw std::runtime_error(
                                "stats build source path step binding differs");
                    }
                    std::uint64_t hap = spqr_index::invalid_u64;
                    const auto value = std::from_chars(
                        path.haplotype.data(), path.haplotype.data() + path.haplotype.size(), hap);
                    if (value.ec != std::errc{} ||
                        value.ptr != path.haplotype.data() + path.haplotype.size() ||
                        hap == spqr_index::invalid_u64)
                        throw std::invalid_argument(
                            "stats build carrier haplotype is not representable in this index");
                    record.sample = path.sample;
                    record.haplotype = hap;
                    record.locus = path.contig;
                    record.sense = 2;
                    step_end = record.step_end;
                }
                if (step_end != context.inputHaplotypeSteps.size())
                    throw std::runtime_error("stats build source steps are not fully covered");
            }
            std::vector<p::source::Path>().swap(physical);
            const auto bound = StatsClock::now();
            evidence_binding_s = phase_seconds(read_done, bound);
            solve();
            const auto solved = StatsClock::now();
            decomposition_s = phase_seconds(bound, solved);
            if (!context.spqrIndex ||
                !spqr_index::graph_profile_is_raw(context.spqrIndex->graph_view))
                throw std::runtime_error("stats build did not produce the requested raw structure");
            structure = context.takeUniqueSpqrIndex();
        }
        before.require_unchanged(source);
        // The writer seeks back to fix headers, so the output must be a real file
        class FileBuffer final : public std::streambuf
        {
            std::FILE *file_;

          protected:
            std::streamsize xsputn(const char *data, std::streamsize n) override
            {
                return n <= 0 ? 0
                              : static_cast<std::streamsize>(
                                    std::fwrite(data, 1, static_cast<std::size_t>(n), file_));
            }
            int_type overflow(int_type value) override
            {
                if (traits_type::eq_int_type(value, traits_type::eof()))
                    return traits_type::not_eof(value);
                return std::fputc(traits_type::to_char_type(value), file_) == EOF
                           ? traits_type::eof()
                           : value;
            }
            int sync() override { return std::fflush(file_); }
            pos_type seekoff(off_type offset, std::ios_base::seekdir direction,
                             std::ios_base::openmode mode) override
            {
                if (!(mode & std::ios_base::out))
                    return pos_type(off_type(-1));
                const int origin = direction == std::ios_base::beg   ? SEEK_SET
                                   : direction == std::ios_base::cur ? SEEK_CUR
                                                                     : SEEK_END;
                if (::fseeko(file_, offset, origin) != 0)
                    return pos_type(off_type(-1));
                const auto position = ::ftello(file_);
                return position < 0 ? pos_type(off_type(-1)) : pos_type(position);
            }
            pos_type seekpos(pos_type position, std::ios_base::openmode mode) override
            {
                return seekoff(off_type(position), std::ios_base::beg, mode);
            }

          public:
            explicit FileBuffer(std::FILE *file) : file_(file) {}
        };
        StagedClassFile artifact(directory);
        const auto write_begin = StatsClock::now();
        {
            FileBuffer buffer(artifact.stream());
            std::ostream stream(&buffer);
            structure->save_binary(stream);
            stream.flush();
            if (!stream)
                throw std::runtime_error("stats build structure serialization failed");
        }
        const auto serialized = StatsClock::now();
        const auto macro_blocks = structure->macro_cache_blocks.size();
        const auto paths = structure->haplotype_paths.size();
        structure.reset();
        artifact.seal();
        const auto sealed = StatsClock::now();
        std::string receipt =
            "{\"schema\":\"bubblefinder.stats.structure-build-receipt/v1\",\"status\":\"PASS\"";
        receipt += ",\"representation\":\"raw-monolithic\",\"profile\":" +
                   p::json_string(values.at("--profile"));
        receipt += ",\"source_path\":" + p::json_string(source.string()) +
                   ",\"source_sha256\":" + p::json_string(values.at("--source-sha256"));
        receipt += ",\"artifact_path\":" +
                   p::json_string(directory.child_path(output.filename().string()));
        receipt += ",\"artifact_sha256\":" + p::json_string(artifact.sha256) +
                   ",\"artifact_bytes\":" + std::to_string(artifact.bytes);
        receipt += ",\"threads\":" + std::to_string(threads) +
                   ",\"macro_cache_blocks\":" + std::to_string(macro_blocks);
        receipt += ",\"source_path_count\":" + std::to_string(paths) +
                   ",\"bubble_answers_persisted\":false";
        receipt += ",\"phase_times_s\":{\"source_validation\":" +
                   std::to_string(phase_seconds(begin, verified));
        receipt += ",\"source_evidence\":" + std::to_string(phase_seconds(verified, evidence_read));
        receipt += ",\"graph_read\":" + std::to_string(read_s) +
                   ",\"evidence_binding\":" + std::to_string(evidence_binding_s);
        receipt += ",\"decomposition\":" + std::to_string(decomposition_s) +
                   ",\"serialization\":" + std::to_string(phase_seconds(write_begin, serialized));
        receipt +=
            ",\"release_flush_hash\":" + std::to_string(phase_seconds(serialized, sealed)) + "}";
        receipt +=
            ",\"complete_before_publication_s\":" + std::to_string(phase_seconds(begin, sealed));
        receipt +=
            ",\"contract\":\"raw-tree-and-generic-source-evidence;no-bubble-catalogue;artifact-first-report-last-no-replace\"}\n";
        StagedClassFile report_file(directory);
        if (std::fwrite(receipt.data(), 1, receipt.size(), report_file.stream()) != receipt.size())
            throw std::runtime_error("stats build report write failed");
        report_file.seal();
        before.require_unchanged(source);
        require_absent_at(directory, output.filename().string());
        require_absent_at(directory, report.filename().string());
        artifact.publish(output.filename().string());
        report_file.publish(report.filename().string());
        return 0;
    }
    std::optional<int> maybe_run_provenance_cli(int argc, char **argv,
                                                const std::function<void()> &solve_native)
    {
        if (const auto factors = maybe_run_query_factor_export(argc, argv))
            return factors;
        if (const auto build = maybe_run_structure_build(argc, argv, solve_native))
            return build;
        if (const auto classes = parse_class_export_cli(argc, argv))
        {
            const auto publication = run_class_export(*classes, solve_native);
            std::cerr << "[stats] classes export published " << publication.output
                      << " report=" << publication.report << "\n";
            return 0;
        }
        const auto options = parse_provenance_export_cli(argc, argv);
        if (!options)
            return std::nullopt;
        const auto publication = run_provenance_export(*options, solve_native);
        std::cerr << "[stats] regions export published " << publication.output_directory << "\n";
        return 0;
    }
}
