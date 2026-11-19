// Loads SPQR indexes for stats and runs one bubble search per query.
#include "stats/haplotype_commands.hpp"

#include "batch/batch.hpp"
#include "stats/current_rss_monitor.hpp"
#include "util/safe_files.hpp"
#include "util/spqr64_index_reader.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/spqr_rust_all.hpp"
#include "util/top_view.hpp"

#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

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

        namespace spi = spqr_partition_index;
        namespace st = haplobubble::spqr_topology;
        namespace sv = spi::spqr_view;
        namespace tv = spi::topology_view;

        std::string snarl_node_name(const spi::MappedGlobalNodeNamesView &names, std::uint64_t node)
        {
            const auto name = names.name(node);
            return name.is_numeric() ? std::to_string(name.numeric_value())
                                     : std::string(name.string_view_value());
        }

        class SnarlSiteCounter final : public st::RawTopologySink,
                                      public st::SignedRawSnarlSink
        {
          public:
            explicit SnarlSiteCounter(const spi::MappedGlobalNodeNamesView &names) : names_(names) {}

            st::SignedRawSnarlSink *signed_snarl_sink() noexcept override { return this; }
            bool legacy_loop_triviality() const noexcept override { return true; }
            bool wants_clique_occurrences() const noexcept override { return true; }
            void push_pair(const st::RawTopologyPair &pair) override { st::require_valid(pair); }
            void push_clique(const st::RawTopologyCliqueView &clique) override
            {
                st::require_valid(clique);
            }

            void push_snarl(std::uint64_t a, std::uint8_t sa, std::uint64_t b, std::uint8_t sb,
                            bool nontrivial, std::uint32_t, std::uint32_t) override
            {
                if (a >= names_.count() || b >= names_.count() || sa > 1 || sb > 1)
                    throw std::invalid_argument("snarl endpoint falls outside the index");
                const auto first = snarl_node_name(names_, a);
                const auto second = snarl_node_name(names_, b);
                if (first == "_trash" || second == "_trash")
                    return;
                counts.add_clique(2, !nontrivial && first != second ? 1u : 0u);
            }

            void push_snarl_clique(const st::SignedRawSnarlSide *sides,
                                  std::uint64_t count) override
            {
                if (!sides || count < 2 || count > std::numeric_limits<std::size_t>::max())
                    throw std::invalid_argument("invalid snarl clique size");
                std::vector<st::SignedRawSnarlSide> kept;
                std::vector<std::string> names;
                kept.reserve(static_cast<std::size_t>(count));
                names.reserve(static_cast<std::size_t>(count));
                for (std::uint64_t i = 0; i != count; ++i)
                {
                    const auto &side = sides[i];
                    if (side.raw_node >= names_.count() || side.sign > 1 ||
                        side.local_node == tv::invalid_id)
                        throw std::invalid_argument("snarl clique endpoint falls outside the index");
                    auto name = snarl_node_name(names_, side.raw_node);
                    if (name == "_trash")
                        continue;
                    kept.push_back(side);
                    names.push_back(std::move(name));
                }
                if (kept.size() < 2)
                    return;

                // Each end has at most one neighbor for a trivial pair.
                std::unordered_map<std::uint64_t, std::size_t> first_position;
                first_position.reserve(kept.size());
                for (std::size_t i = 0; i != kept.size(); ++i)
                    first_position.emplace((std::uint64_t{kept[i].local_node} << 1) | kept[i].sign,
                                           i);
                std::uint64_t trivial_pairs = 0;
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
                        if (names[left] != names[right] &&
                            kept[right].unique_neighbor == kept[left].local_node)
                            ++trivial_pairs;
                    }
                }
                counts.add_clique(kept.size(), trivial_pairs);
            }

            bfcore::batch::ReportedSites counts;

          private:
            const spi::MappedGlobalNodeNamesView &names_;
        };

        sv::BorrowedSpqrTree bind_snarl_tree(
            const spi::MappedPartitionViews::ShardViews &bound, const tv::TopologyBlockRecord &block)
        {
            const auto stored = bound.spqr.find_block(block.block);
            if (!stored.valid() || stored.empty() || stored.node_types().empty() ||
                stored.traversal_preorder().empty() || stored.traversal_postorder().empty())
                throw std::invalid_argument("reported sites require complete SPQR trees");
            auto tree = sv::BorrowedSpqrTree::bind(stored);
            if (!tree.has_transient_parent_edges() || !tree.has_s_memberships() ||
                tree.input_edge_count() != block.input_edge_end - block.input_edge_begin)
                throw std::invalid_argument("SPQR tree does not match the snarl block");
            return tree;
        }

        template <class Tree, class Topology, class Block>
        void count_block_sites(const Tree &tree, const Topology &topology, const Block &block,
                               const spi::MappedGlobalNodeNamesView &names, unsigned threads,
                               st::SnarlWorkspace &workspace, bfcore::batch::ReportedSites &counts)
        {
            const auto plan = st::build_spqr_traversal_plan(tree);
            const auto workers = tree.tree_node_count() >= 100000u ? threads : 1u;
            const st::SpqrSubtreeSchedule schedule(tree, plan, workers);
            std::vector<std::unique_ptr<SnarlSiteCounter>> counters;
            std::vector<st::RawTopologySink *> outputs;
            for (unsigned i = 0; i < workers; ++i)
            {
                counters.emplace_back(std::make_unique<SnarlSiteCounter>(names));
                outputs.push_back(counters.back().get());
            }
            st::run_parallel_spqr_snarl_kernel(tree, topology, block, plan, schedule,
                                               workspace, outputs);
            for (const auto &counter : counters)
                counts.add(counter->counts);
        }

        bfcore::batch::ReportedSites count_partition_sites(
            const spi::MappedPartitionViews &mapped, unsigned threads)
        {
            if (!mapped.valid() || threads == 0)
                throw std::invalid_argument("reported sites require an index and worker threads");
            const auto &outer = mapped.index();
            const auto *section = outer.find_unique_section(spi::global_node_names_section_type);
            if (!section)
                throw std::invalid_argument("reported sites require index node names");
            const auto names =
                spi::MappedGlobalNodeNamesView::bind_shallow(outer.section_payload(*section));
            if (names.count() != outer.global_counts().nodes ||
                names.count() > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("reported sites require 32 bit node names");

            bool wide = spi::wide_query_detail::has_complete_components(outer);
            if (const auto *blocks = outer.find_unique_section(spi::block_cut_section_type))
            {
                const auto bytes = outer.section_payload(*blocks);
                const auto manifest = spi::wide_query_detail::read(
                    bytes, [&](std::istream &in)
                    { return spi::BlockCutManifest::read(in, bytes.size); });
                for (const auto &block : manifest.blocks)
                    wide |= (block.flags & spi::block_cut_wide_spqr_flag) != 0;
            }

            bfcore::batch::ReportedSites counts;
            std::uint64_t block_count = 0;
            if (wide)
            {
                spi::WidePartitionQuerySource source(mapped, names.trash_begin());
                std::uint64_t edge_count = 0;
                for (std::size_t shard = 0; shard < source.shard_count(); ++shard)
                {
                    const auto bound = source.bind_shard(shard);
                    edge_count += bound.topology.counts().edges;
                    st::SnarlWorkspace workspace;
                    SnarlSiteCounter cut(names);
                    const auto components = bound.topology.components();
                    for (std::uint64_t c = 0; c < components.size; ++c)
                        st::emit_cut_snarl_factors(bound.topology, components.at(c), c, workspace, cut);
                    counts.add(cut.counts);

                    const auto blocks = bound.topology.blocks();
                    for (std::uint64_t i = 0; i < blocks.size; ++i)
                    {
                        const auto block = blocks.at(i);
                        ++block_count;
                        if (block.node_end - block.node_begin < 3 ||
                            block.input_edge_end - block.input_edge_begin < 2)
                            continue;
                        const auto tree = bound.tree(block.block, i);
                        if (!tree || !tree->has_transient_parent_edges() || !tree->has_s_memberships() ||
                            tree->input_edge_count() != block.input_edge_end - block.input_edge_begin)
                            throw std::invalid_argument("SPQR tree does not match the snarl block");
                        count_block_sites(*tree, bound.topology, block, names, threads, workspace, counts);
                    }
                    if (block_count < bound.bridge_blocks)
                        throw std::logic_error("bridge count exceeds block count");
                    block_count -= bound.bridge_blocks;
                }
                if (edge_count != outer.global_counts().edges)
                    throw std::invalid_argument("index parts do not cover the graph edges");
            }
            else
            {
                for (std::uint64_t shard = 0; shard < mapped.shard_count(); ++shard)
                {
                    const auto bound = mapped.bind_shard(shard);
                    const auto directed = spi::split_view::bind_dir_spqr_tree_for_shard(
                        outer, shard, bound.topology, spi::split_view::GraphProfile::oriented_bidirected,
                        false);
                    for (std::uint64_t i = 0; i < directed.blocks().size; ++i)
                    {
                        const auto record = directed.blocks().at(i);
                        if (record.vertex_end - record.vertex_begin < 3 ||
                            record.arc_end - record.arc_begin < 2)
                            continue;
                        const auto tree = directed.block(i).spqr_block();
                        if (!tree.valid() || tree.empty() || tree.node_types().empty() ||
                            tree.traversal_preorder().empty())
                            throw std::invalid_argument("reported sites require complete directed SPQR trees");
                    }

                    st::SnarlWorkspace workspace;
                    SnarlSiteCounter cut(names);
                    const auto components = bound.topology.components();
                    for (std::uint64_t c = 0; c < components.size; ++c)
                        st::emit_cut_snarl_factors(bound.topology, components.at(c), c, workspace, cut);
                    counts.add(cut.counts);

                    const auto blocks = bound.topology.blocks();
                    for (std::uint64_t i = 0; i < blocks.size; ++i)
                    {
                        const auto block = blocks.at(i);
                        ++block_count;
                        if (block.node_end - block.node_begin < 3 ||
                            block.input_edge_end - block.input_edge_begin < 2)
                            continue;
                        const auto tree = bind_snarl_tree(bound, block);
                        count_block_sites(tree, bound.topology, block, names, threads, workspace, counts);
                    }
                }
            }
            if (block_count != outer.global_counts().blocks)
                throw std::invalid_argument("index parts do not cover the graph blocks");
            return counts;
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
        const bool factor_artifact = analysis == "reported-spqr-sites";
        if (query && analysis != "snarls" && analysis != "superbubbles" &&
            analysis != "ultrabubbles" && !factor_artifact)
            throw std::invalid_argument("partitioned stats: unsupported native analysis");
        const std::string profile =
            options.count("--profile") ? options.at("--profile") : "topology";
        if (profile != "topology")
            throw std::invalid_argument("partitioned stats: unknown profile");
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
                auto artifact = bfcore::batch::make_reported_sites_artifact(
                    count_partition_sites(*mapped, workers));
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
                    << quote(factor_artifact ? "native-reported-sites-json/1"
                                             : "ordinary-topology-output")
                    << ",\"artifact_bytes\":" << fs::file_size(stage.path / "artifact")
                    << ",\"artifact_sha256\":" << quote(hash_file(stage.path / "artifact"));
        if (query && !factor_artifact)
            receipt << ",\"emitted_rows\":" << rows;
        if (factor_artifact)
            receipt
                << ",\"native_factors\":\"occurrences-with-sparse-trivial-exceptions;no-raw-separator-union\"";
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
            << ",\"result_index_created\":false,\"result_index_role\":\"none\""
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
                         std::string(argv[i + 1]) == "reported-spqr-sites");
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
            {"reported-spqr-sites", Analysis::ReportedSpqrSites}};
        const auto item = analyses.find(options.at("--analysis"));
        if (item == analyses.end())
            throw std::invalid_argument("unsupported raw-monolithic analysis");
        const auto route = options.at("--route");
        if (route != "source" && route != "index")
            throw std::invalid_argument("native query route must be source or index");
        const auto profile = options.at("--profile");
        if (profile != "topology")
            throw std::invalid_argument("unknown native query profile");
        ReadyRequest request;
        request.input = fs::canonical(options.at("-g")).string();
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
            << quote(item->second == Analysis::ReportedSpqrSites ? "native-reported-sites-json/1"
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

}
