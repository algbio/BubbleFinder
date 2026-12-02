// Command line for the graph and block stats commands. Reads a graph and writes stats files.
#include "stats/commands.hpp"
#include "stats/local_nodes.hpp"
#include "io/partitioned_input.hpp"
#include "io/gbz_parser.hpp"
#include "util/safe_files.hpp"
#include "util/logger.hpp"
#include "util/run_reports.hpp"
#include "util/spqr_stats_io.hpp"
#include "util/spqr64_bubbles.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string_view>

namespace bubblefinder::stats
{
    namespace
    {
        using Clock = std::chrono::steady_clock;
        namespace fs = std::filesystem;

        struct Options
        {
            std::string command, input, output, blocks, unitigs;
            std::string backend = "rust", mode = "solve-only";
            std::string select = "all";
            bool unitig_paths = false;
            std::uint32_t threads = 1;
        };

        void help()
        {
            std::cout
                << "Usage: BubbleFinder stats <graph|blocks|spqr|build|index|ready|session|query|compression|export> ...\n"
                   "  graph   Raw undirected topology of GFA/GFA.gz/GBZ; connected and biconnected components.\n"
                   "          --blocks-out FILE also exports BFSPQRB v1 in the same BC-tree pass.\n"
                   "          --select all|largest selects exported blocks (default all).\n"
                   "          --unitigs-out FILE exports source oriented unitigs as TSV (no SPQR solve).\n"
                   "          --unitig-paths appends ordered source node names and orientations to each unitig.\n"
                   "  blocks  Validate and summarize an existing BFSPQRB v1 stream without solving it.\n"
                   "          --select largest --blocks-out FILE extracts one already-built block.\n"
                   "  spqr    Run --backend rust|ogdf|sagemath on a BFSPQRB v1 stream.\n"
                   "          --mode solve-only (default), solve, or prepare-only; requires -j 1.\n"
                   "          solve measures conversion and SPQR separately, building each graph once.\n"
                   "          Emits REPORT.json plus REPORT.json.progress.json[.helper.json].\n"
                   "  build   Create a structural .spqri through the production constructor.\n"
                   "  index   Inspect a partitioned .spqri and its stored section counts.\n"
                   "  ready   Measure preparation of a retained monolithic SPQR state.\n"
                   "  session Measure source/index preparation in explicit order (not a query bundle).\n"
                   "  query   Run a normal bubble analysis with TSV and JSON metrics.\n"
                   "  export  Export indexed nodes or haplotype profiles as JSONL.\n"
                   "Use stats COMMAND --help for options. Outputs must not exist.\n"
                   "Build stores structural indexes, never bubble answers; query/export compute requested results.\n"
                   "Graph counts preserve parallel links and self-loops; exported blocks omit self-loops.\n";
        }

        std::uint32_t thread_count(const std::string &value)
        {
            std::uint32_t result = 0;
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
                result == 0 || result > static_cast<std::uint32_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("stats: threads must be an integer in [1, INT_MAX]");
            return result;
        }

        Options parse(int argc, char **argv)
        {
            Options o;
            o.command = argv[2];
            if (o.command != "graph" && o.command != "blocks" && o.command != "spqr")
                throw std::runtime_error("stats: unknown command '" + o.command +
                                         "' (use stats --help)");
            std::set<std::string> seen;
            for (int i = 3; i < argc; ++i)
            {
                std::string key = argv[i];
                if (key == "--input")
                    key = "-g";
                if (key == "--output")
                    key = "-o";
                if (key == "--threads")
                    key = "-j";
                if (key == "--unitig-paths")
                {
                    if (!seen.insert(key).second)
                        throw std::runtime_error("stats: repeated --unitig-paths");
                    o.unitig_paths = true;
                    continue;
                }
                if (key != "-g" && key != "-o" && key != "-j" && key != "--blocks-out" &&
                    key != "--backend" && key != "--mode" && key != "--select" &&
                    key != "--unitigs-out")
                    throw std::runtime_error("stats: unknown option '" + key + "'");
                if (!seen.insert(key).second)
                    throw std::runtime_error("stats: repeated option " + key);
                if (++i == argc || std::string_view(argv[i]).empty())
                    throw std::runtime_error("stats: missing value for " + key);
                if (key == "-g")
                    o.input = argv[i];
                else if (key == "-o")
                    o.output = argv[i];
                else if (key == "-j")
                    o.threads = thread_count(argv[i]);
                else if (key == "--backend")
                    o.backend = argv[i];
                else if (key == "--mode")
                    o.mode = argv[i];
                else if (key == "--select")
                    o.select = argv[i];
                else if (key == "--unitigs-out")
                    o.unitigs = argv[i];
                else
                    o.blocks = argv[i];
            }
            if (o.input.empty() || o.output.empty())
                throw std::runtime_error("stats: -g INPUT and -o REPORT.json are required");
            if (o.unitig_paths && (o.unitigs.empty() || o.command != "graph"))
                throw std::runtime_error(
                    "stats: --unitig-paths requires stats graph --unitigs-out");
            if (!o.unitigs.empty() && o.command != "graph")
                throw std::runtime_error("stats: --unitigs-out requires stats graph");
            if ((seen.count("--select") || !o.blocks.empty()) && o.command == "spqr")
                throw std::runtime_error(
                    "stats: --select/--blocks-out require stats graph or blocks");
            if (o.select != "all" && o.select != "largest")
                throw std::runtime_error("stats: --select expects all or largest");
            if (o.select != "all" && o.blocks.empty())
                throw std::runtime_error("stats: --select largest requires --blocks-out");
            if (o.command == "blocks" && !o.blocks.empty() && o.select != "largest")
                throw std::runtime_error("stats blocks: --blocks-out requires --select largest");
            if (o.command != "spqr" && (seen.count("--backend") || seen.count("--mode")))
                throw std::runtime_error("stats: --backend/--mode require stats spqr");
            if (o.command == "spqr" &&
                ((o.mode != "solve-only" && o.mode != "solve") ||
                 (o.backend != "rust" && o.backend != "ogdf" && o.backend != "sagemath")))
                throw std::runtime_error(
                    "stats spqr: use --mode solve-only|solve and --backend rust|ogdf|sagemath");
            if (o.command == "blocks" && seen.count("-j"))
                throw std::runtime_error("stats blocks is a serial stream validation; omit -j");
            if (o.command == "spqr" && o.threads != 1)
                throw std::runtime_error(
                    "stats spqr uses the existing single-thread backend measurement contract; use -j 1");
            return o;
        }

        // Hold the lock files for the whole run
        // Output is written atomically, so a failed run never replaces an existing result
        class Outputs
        {
            std::vector<fs::path> locks_;

          public:
            explicit Outputs(const Options &o)
            {
                std::vector<fs::path> paths{fs::absolute(o.output).lexically_normal()};
                if (!o.blocks.empty())
                    paths.push_back(fs::absolute(o.blocks).lexically_normal());
                if (!o.unitigs.empty())
                    paths.push_back(fs::absolute(o.unitigs).lexically_normal());
                if (o.command == "spqr")
                {
                    paths.emplace_back(paths[0].string() + ".progress.json");
                    paths.emplace_back(paths[0].string() + ".progress.json.helper.json");
                }
                std::set<fs::path> unique;
                for (const auto &path : paths)
                {
                    const auto canonical = fs::weakly_canonical(path);
                    if (!unique.insert(canonical).second || canonical == fs::canonical(o.input))
                        throw std::runtime_error("stats: input and output paths must be distinct");
                    if (fs::symlink_status(path).type() != fs::file_type::not_found)
                        throw std::runtime_error("stats: output already exists: " + path.string());
                    if (!fs::is_directory(path.parent_path()))
                        throw std::runtime_error("stats: output directory does not exist: " +
                                                 path.parent_path().string());
                }
                try
                {
                    for (const auto &path : paths)
                    {
                        const auto lock = fs::path(path.string() + ".stats-lock");
                        if (!fs::create_directory(lock))
                            throw std::runtime_error("stats: output is reserved by another run: " +
                                                     path.string());
                        locks_.push_back(lock);
                        if (fs::symlink_status(path).type() != fs::file_type::not_found)
                            throw std::runtime_error(
                                "stats: output appeared while acquiring reservation: " +
                                path.string());
                    }
                }
                catch (...)
                {
                    release();
                    throw;
                }
            }
            void release() noexcept
            {
                for (const auto &p : locks_)
                {
                    std::error_code ec;
                    fs::remove(p, ec);
                }
                locks_.clear();
            }
            ~Outputs() { release(); }
        };

        void json_string(std::ostream &out, std::string_view value)
        {
            static const char hex[] = "0123456789abcdef";
            out << '"';
            for (unsigned char c : value)
            {
                if (c == '"' || c == '\\')
                    out << '\\' << c;
                else if (c < 32)
                    out << "\\u00" << hex[c >> 4] << hex[c & 15];
                else
                    out << c;
            }
            out << '"';
        }

        struct Summary
        {
            std::uint64_t vertices = 0, edges = 0, components = 0, blocks = 0;
            std::uint64_t largest_nodes = 0, largest_edges = 0, eligible = 0;
            std::uint64_t largest_ordinal = 0;
            std::uint64_t exported_edges = 0, exported_nodes = 0;
            void block(std::uint64_t n, std::uint64_t e, std::uint64_t ordinal)
            {
                if (ordinal == 0 || e > largest_edges || (e == largest_edges && n > largest_nodes))
                {
                    largest_nodes = n;
                    largest_edges = e;
                    largest_ordinal = ordinal;
                }
            }
        };

        // Buffer the writes instead of 16 put() calls per edge
        class BlockWriter
        {
            std::ostream &out_;
            std::array<char, 65536> buffer_{};
            std::size_t used_ = 0;

          public:
            explicit BlockWriter(std::ostream &out) : out_(out) {}
            void u64(std::uint64_t value)
            {
                if (used_ + 8 > buffer_.size())
                    flush();
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
                std::memcpy(buffer_.data() + used_, &value, 8);
                used_ += 8;
#else
                for (unsigned shift = 0; shift < 64; shift += 8)
                    buffer_[used_++] = static_cast<char>(value >> shift);
#endif
            }
            void flush()
            {
                out_.write(buffer_.data(), static_cast<std::streamsize>(used_));
                if (!out_)
                    throw std::runtime_error("stats: cannot write block stream");
                used_ = 0;
            }
        };

        gfa_wide::Graph read_graph(const Options &o, double &unitig_s, bool &unitigs_written)
        {
            const auto ext = fs::path(o.input).extension().string();
            if (ext == ".gfa")
                return gfa_wide::read_mmap(o.input, o.threads, false);
            if (ext == ".gz" && fs::path(o.input).stem().extension() == ".gfa")
                return gfa_wide::read_gzip(o.input, o.threads, false);
            if (ext != ".gbz")
                throw std::runtime_error(
                    "stats graph accepts .gfa, .gfa.gz or .gbz source files; indexes are excluded");
            auto parsed =
                GBZParser::parse_dynamic_file(o.input, static_cast<int>(o.threads), false, false);
            if (auto *wide = std::get_if<gfa_wide::Graph>(&parsed))
                return std::move(*wide);
            auto &legacy = std::get<BiGraph>(parsed);
            if (!o.unitigs.empty())
            {
                const auto begin = Clock::now();
                atomic_output::write_stream(
                    o.unitigs, "stats unitigs", [&](std::ostream &out)
                    { bfcore::metrics_topology::write_unitigs(legacy, out, o.unitig_paths); });
                unitig_s = std::chrono::duration<double>(Clock::now() - begin).count();
                unitigs_written = true;
            }
            gfa_wide::Graph graph;
            graph.nodes = legacy.n_nodes;
            graph.edges.source.resize(legacy.links.size(), legacy.n_nodes);
            graph.edges.target.resize(legacy.links.size(), legacy.n_nodes);
            for (std::size_t i = 0; i < legacy.links.size(); ++i)
            {
                graph.edges.source[i] = legacy.links[i].src;
                graph.edges.target[i] = legacy.links[i].dst;
            }
            return graph;
        }

        void write_report(const Options &o, const Summary &s, double read_s, double bc_s,
                          double write_s, double unitig_s = 0.0)
        {
            atomic_output::write_stream(
                o.output, "stats report",
                [&](std::ostream &out)
                {
                    out << std::setprecision(12) << "{\n  \"schema\": \"bubblefinder-stats-"
                        << o.command << "-v1\",\n  \"status\": \"PASS\",\n  \"input\": ";
                    json_string(out, o.input);
                    out << ",\n  \"input_bytes\": " << fs::file_size(o.input)
                        << ",\n  \"threads\": " << o.threads << ",\n  \"solve_calls\": 0";
                    if (o.command == "graph")
                    {
                        out << ",\n  \"graph_profile\": \"raw-undirected-multigraph\""
                            << ",\n  \"vertices\": " << s.vertices << ",\n  \"edges\": " << s.edges
                            << ",\n  \"connected_components\": " << s.components
                            << ",\n  \"largest_block_edge_fraction\": "
                            << (s.edges ? static_cast<double>(s.largest_edges) / s.edges : 0.0);
                    }
                    out << ",\n  \"biconnected_blocks\": " << s.blocks
                        << ",\n  \"largest_block_vertices\": " << s.largest_nodes
                        << ",\n  \"largest_block_edges\": " << s.largest_edges
                        << ",\n  \"largest_block_ordinal\": ";
                    if (s.blocks)
                        out << s.largest_ordinal;
                    else
                        out << "null";
                    out << ",\n  \"block_ordinal_space\": \"input_block_stream_or_source_bc_order_zero_based\""
                        << ",\n  \"largest_block_selection\": \"max_edges_then_vertices\""
                        << ",\n  \"read_time_s\": " << read_s << ",\n  \"bc_tree_time_s\": " << bc_s
                        << ",\n  \"block_write_time_s\": " << write_s;
                    if (!o.blocks.empty() || o.command == "blocks")
                    {
                        out << ",\n  \"block_format\": \"BFSPQRB-v1\""
                            << ",\n  \"block_node_occurrences\": " << s.exported_nodes
                            << ",\n  \"block_edges\": " << s.exported_edges
                            << ",\n  \"eligible_blocks\": " << s.eligible;
                        if (!o.blocks.empty())
                        {
                            out << ",\n  \"blocks_file\": ";
                            json_string(out, o.blocks);
                            out << ",\n  \"exported_block_selection\": ";
                            json_string(out, o.select);
                            out << ",\n  \"exported_block_count\": "
                                << (o.select == "largest" ? std::min<std::uint64_t>(s.blocks, 1)
                                                          : s.blocks);
                            out << ",\n  \"exported_block_ordinal_in_input\": ";
                            if (o.select == "largest" && s.blocks)
                                out << s.largest_ordinal;
                            else
                                out << "null";
                            out << ",\n  \"block_local_vertex_order_preserved\": true";
                        }
                    }
                    if (!o.unitigs.empty())
                    {
                        out << ",\n  \"unitigs_file\": ";
                        json_string(out, o.unitigs);
                        out << ",\n  \"unitig_scope\": \"source-maximal-oriented-nonbranching-paths-rc-canonical\""
                            << ",\n  \"unitig_parallel_transition_policy\": \"set-degree-physical-links-preserved-in-graph-count\""
                            << ",\n  \"unitig_export_included_in_command_wall\": true"
                            << ",\n  \"unitig_export_time_s\": " << unitig_s;
                    }
                    out << "\n}\n";
                });
        }

        double seconds(Clock::time_point a, Clock::time_point b)
        {
            return std::chrono::duration<double>(b - a).count();
        }

        void graph_stats(const Options &o)
        {
            const auto started = Clock::now();
            double unitig_s = 0.0;
            bool unitigs_written = false;
            auto graph = read_graph(o, unitig_s, unitigs_written);
            if (!o.unitigs.empty() && !unitigs_written)
            {
                const auto begin = Clock::now();
                atomic_output::write_stream(
                    o.unitigs, "stats unitigs", [&](std::ostream &out)
                    { bfcore::metrics_topology::write_unitigs(graph, out, o.unitig_paths); });
                unitig_s = seconds(begin, Clock::now());
            }
            // Only the topology is needed below. Free names and the rest before the BC tree
            std::vector<std::uint64_t>().swap(graph.node_name_offsets);
            std::vector<char>().swap(graph.node_name_bytes);
            std::vector<std::uint64_t>().swap(graph.node_bp_lengths);
            std::vector<std::uint8_t>().swap(graph.node_bp_length_known);
            std::vector<std::uint8_t>().swap(graph.edges.orientation);
            const auto read_done = Clock::now();
            // Reuse the BC tree's component count, so no second pass and no extra adjacency copy
            auto blocks =
                graph.edges.source.uses_u32()
                    ? spqr_index::build_wide_blocks(
                          graph.node_count(), graph.edges.source.u32_data(),
                          graph.edges.target.u32_data(), graph.edge_count(), o.blocks.empty())
                : graph.edges.source.uses_u64()
                    ? spqr_index::build_wide_blocks(
                          graph.node_count(), graph.edges.source.u64_data(),
                          graph.edges.target.u64_data(), graph.edge_count())
                    : spqr_index::build_wide_blocks(
                          graph.node_count(), graph.edges.source.low_data(),
                          graph.edges.source.high_data(), graph.edges.target.low_data(),
                          graph.edges.target.high_data(), graph.edge_count(), o.blocks.empty());
            const auto bc_done = Clock::now();
            Summary s;
            s.vertices = graph.node_count();
            s.edges = graph.edge_count();
            s.components = blocks.component_count;
            if (blocks.node_offsets.size() != blocks.edge_offsets.size() ||
                blocks.node_offsets.empty())
                throw std::runtime_error("stats: invalid BC-tree offsets");
            s.blocks = blocks.node_offsets.size() - 1;
            for (std::size_t b = 0; b < s.blocks; ++b)
                s.block(blocks.node_offsets[b + 1] - blocks.node_offsets[b],
                        blocks.edge_offsets[b + 1] - blocks.edge_offsets[b], b);
            if (!o.blocks.empty())
            {
                LocalNodes local;
                atomic_output::write_stream(
                    o.blocks, "stats block stream",
                    [&](std::ostream &out)
                    {
                        spqr_stats_io::write_header(out, o.select == "largest"
                                                             ? std::min<std::uint64_t>(s.blocks, 1)
                                                             : s.blocks);
                        BlockWriter writer(out);
                        for (std::size_t b = 0; b < s.blocks; ++b)
                        {
                            if (o.select == "largest" && b != s.largest_ordinal)
                                continue;
                            const auto nb = blocks.node_offsets[b], ne = blocks.node_offsets[b + 1];
                            const auto eb = blocks.edge_offsets[b], ee = blocks.edge_offsets[b + 1];
                            local.reset(blocks.nodes, nb, ne);
                            // WideBCTree puts each self loop in its own one node block. Those blocks are written with 0 edges
                            const std::uint64_t edges = ne - nb <= 1 ? 0 : ee - eb;
                            writer.u64(ne - nb);
                            writer.u64(edges);
                            for (auto i = eb; i < ee; ++i)
                            {
                                const auto e = blocks.edges[i];
                                const auto u = graph.edges.source[e], v = graph.edges.target[e];
                                if (u == v)
                                {
                                    if (ne - nb != 1)
                                        throw std::runtime_error(
                                            "stats: loop in non-singleton BC block");
                                    continue;
                                }
                                if (ne - nb <= 1)
                                    throw std::runtime_error("stats: edge in singleton BC block");
                                writer.u64(local[u]);
                                writer.u64(local[v]);
                            }
                            spqr_stats_io::add(s.exported_nodes, ne - nb, "block nodes");
                            spqr_stats_io::add(s.exported_edges, edges, "block edges");
                            if (spqr_stats_io::eligible(ne - nb, edges))
                                ++s.eligible;
                        }
                        writer.flush();
                    });
            }
            const auto blocks_written = Clock::now();
            write_report(o, s, seconds(started, read_done) - unitig_s, seconds(read_done, bc_done),
                         seconds(bc_done, blocks_written), unitig_s);
        }

        void block_stats(const Options &o)
        {
            const auto started = Clock::now();
            BlockReader in(o.input);
            Summary s;
            s.blocks = in.header();
            std::uint64_t selected_offset = 0;
            for (std::uint64_t b = 0; b < s.blocks; ++b)
            {
                const auto block_offset = in.position();
                const auto [n, e] = in.block_header();
                s.block(n, e, b);
                if (s.largest_ordinal == b)
                    selected_offset = block_offset;
                spqr_stats_io::add(s.exported_nodes, n, "block node occurrences");
                spqr_stats_io::add(s.exported_edges, e, "block edges");
                if (spqr_stats_io::eligible(n, e))
                    ++s.eligible;
                in.validate_edges(n, e);
            }
            in.finish();
            const auto validated = Clock::now();
            if (!o.blocks.empty())
            {
                s.exported_nodes = s.exported_edges = s.eligible = 0;
                atomic_output::write_stream(
                    o.blocks, "selected stats block",
                    [&](std::ostream &out)
                    {
                        spqr_stats_io::write_header(out, std::min<std::uint64_t>(s.blocks, 1));
                        if (!s.blocks)
                            return;
                        in.seek_block(selected_offset);
                        const auto [n, e] = in.block_header();
                        if (n != s.largest_nodes || e != s.largest_edges)
                            throw std::runtime_error(
                                "stats: selected block changed after validation");
                        BlockWriter writer(out);
                        writer.u64(n);
                        writer.u64(e);
                        in.edges(n, e,
                                 [&](std::uint64_t, std::uint64_t u, std::uint64_t v)
                                 {
                                     writer.u64(u);
                                     writer.u64(v);
                                 });
                        writer.flush();
                        s.exported_nodes = n;
                        s.exported_edges = e;
                        s.eligible = spqr_stats_io::eligible(n, e) ? 1 : 0;
                    });
            }
            write_report(o, s, seconds(started, validated), 0, seconds(validated, Clock::now()));
        }
    }

    int maybe_run(int argc, char **argv, const SpqrRunner &spqr)
    {
        if (argc < 2 || std::string_view(argv[1]) != "stats")
            return -1;
        if (argc == 2 ||
            (argc == 3 &&
             (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) ||
            (argc == 4 &&
             (std::string_view(argv[3]) == "--help" || std::string_view(argv[3]) == "-h")))
        {
            help();
            return 0;
        }
        const auto o = parse(argc, argv);
        if (!fs::is_regular_file(o.input))
            throw std::runtime_error("stats: input must be a regular file");
        if (o.command == "spqr" && !spqr)
            throw std::runtime_error("stats spqr requires BUBBLEFINDER_ENABLE_SPQR_STATS=ON");
        Outputs outputs(o);
        logger::init();
        ::spqr_set_thread_count(o.threads);
        if (o.command == "graph")
            graph_stats(o);
        else if (o.command == "blocks")
            block_stats(o);
        else
            spqr(o.input, o.output, o.threads, o.backend, o.mode == "solve");
        return 0;
    }
}
