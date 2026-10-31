// The stats commands that report on a .spqri index. index writes a JSON summary of it, and the other commands time
// the steps that prepare a query.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <set>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "stats/commands.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/index_haplotypes.hpp"
#include "stats/haplotype_commands.hpp"
#include "stats/current_rss_monitor.hpp"
#include "util/mem_time.hpp"
#include "util/top_view.hpp"
#include "util/spqr_rust_all.hpp"
#include "util/spqri_builder.hpp"
#include "io/partitioned_input.hpp"
#include "util/spqr_stats_io.hpp"
#include "../../external/spqr-rust/include/spqr_tree.h"

// Command line tool to build, read and check the index file.
namespace bubblefinder::stats
{
    namespace
    {
        namespace fs = std::filesystem;
        namespace spi = spqr_partition_index;
        using Clock = std::chrono::steady_clock;
        constexpr spi::SectionType names_type{'G', 'L', 'O', 'B', 'N', 'A', 'M', 'E'};

        struct Options
        {
            std::string command, input, output, profile = "topology", records;
            std::uint64_t shard = 0, block = 0;
            bool example = false;
        };

        void help(const std::string &command)
        {
            if (command == "index")
            {
                std::cout
                    << "Usage: BubbleFinder stats index -g INPUT.spqri -o REPORT.json "
                       "[--profile topology|haplotypes]\n"
                       "Inventory an existing outer-v4 partitioned index using mmap.\n"
                       "topology reports stored counts/sections; it does not certify topology.\n"
                       "haplotypes additionally requires and shallow-binds haplotype postings.\n"
                       "Opening and view binding are timed separately; no solver or TOPVIEW construction.\n";
            }
            else
            {
                std::cout
                    << "Usage: BubbleFinder stats export -g INPUT.spqri -o RECORDS.jsonl "
                       "--records nodes|profiles|structure\n"
                       "structure requires --shard N --block N, or --select example.\n"
                       "It exports the full chosen raw block, skeleton twins and reduction references.\n"
                       "nodes exports raw global ordinals, names, and optional haplotype postings profile IDs.\n"
                       "profiles exports the haplotype postings dictionary with eligible-haplotype ordinal IDs.\n"
                       "IDs are local to this index, not sample names or physical path IDs.\n"
                       "This is not a regions, variants, sequences, or traversal export.\n";
            }
            std::cout
                << "Only outer-v4 partitioned indexes are supported. Outputs must not exist.\n"
                   "No deep validation or input fingerprint recomputation is performed.\n";
        }

        Options parse(int argc, char **argv)
        {
            Options o;
            o.command = argv[2];
            std::set<std::string> seen;
            for (int i = 3; i < argc; ++i)
            {
                if (!argv[i])
                    throw std::runtime_error("stats: null argument");
                std::string key = argv[i];
                if (key == "--input")
                    key = "-g";
                if (key == "--output")
                    key = "-o";
                if (key != "-g" && key != "-o" && !(key == "--profile" && o.command == "index") &&
                    !(o.command == "export" && (key == "--records" || key == "--shard" ||
                                                key == "--block" || key == "--select")))
                    throw std::runtime_error("stats " + o.command + ": unknown option " + key);
                if (!seen.insert(key).second)
                    throw std::runtime_error("stats: repeated option " + key);
                if (++i == argc || !argv[i] || std::string_view(argv[i]).empty() ||
                    argv[i][0] == '-')
                    throw std::runtime_error("stats: missing value for " + key);
                if (key == "-g")
                    o.input = argv[i];
                else if (key == "-o")
                    o.output = argv[i];
                else if (key == "--profile")
                    o.profile = argv[i];
                else if (key == "--records")
                    o.records = argv[i];
                else if (key == "--select")
                {
                    if (std::string_view(argv[i]) != "example")
                        throw std::runtime_error("stats export: --select expects example");
                    o.example = true;
                }
                else
                {
                    const std::string value = argv[i];
                    if (value.find_first_not_of("0123456789") != std::string::npos)
                        throw std::runtime_error("stats export: invalid ordinal");
                    const auto ordinal = std::stoull(value);
                    if (key == "--shard")
                        o.shard = ordinal;
                    else
                        o.block = ordinal;
                }
            }
            if (o.input.empty() || o.output.empty())
                throw std::runtime_error("stats: -g INPUT and -o OUTPUT are required");
            if (o.command == "index" && o.profile != "topology" && o.profile != "haplotypes")
                throw std::runtime_error("stats index: --profile must be topology or haplotypes");
            if (o.command == "export" && o.records != "nodes" && o.records != "profiles" &&
                o.records != "structure")
                throw std::runtime_error("stats export: --records nodes or profiles is required");
            if (o.records == "structure")
            {
                if (o.example ? (seen.count("--shard") || seen.count("--block"))
                              : !(seen.count("--shard") && seen.count("--block")))
                    throw std::runtime_error(
                        "stats export structure: choose explicit --shard/--block OR --select example");
            }
            else if (o.example || seen.count("--shard") || seen.count("--block"))
                throw std::runtime_error(
                    "stats export: block selection requires --records structure");
            return o;
        }

        void quoted(std::ostream &out, std::string_view value)
        {
            static constexpr char hex[] = "0123456789abcdef";
            out.put('"');
            for (unsigned char c : value)
            {
                if (c == '"' || c == '\\')
                {
                    out.put('\\');
                    out.put(static_cast<char>(c));
                }
                else if (c < 32)
                {
                    out << "\\u00" << hex[c >> 4] << hex[c & 15];
                }
                else
                    out.put(static_cast<char>(c));
            }
            out.put('"');
        }

        std::runtime_error io_error(const char *action)
        {
            return std::runtime_error(std::string("stats: ") + action + ": " +
                                      std::strerror(errno));
        }

        // write through the mkstemp fd and never reopen the file by name
        class DescriptorBuffer final : public std::streambuf
        {
            int fd_;
            std::array<char, 65536> bytes_{};
            int flush_buffer()
            {
                std::ptrdiff_t remaining = pptr() - pbase();
                const char *cursor = pbase();
                while (remaining > 0)
                {
                    const auto n = ::write(fd_, cursor, static_cast<std::size_t>(remaining));
                    if (n < 0 && errno == EINTR)
                        continue;
                    if (n <= 0)
                        return -1;
                    cursor += n;
                    remaining -= n;
                }
                setp(bytes_.data(), bytes_.data() + bytes_.size());
                return 0;
            }

          protected:
            int sync() override { return flush_buffer(); }
            int_type overflow(int_type value) override
            {
                if (flush_buffer() != 0)
                    return traits_type::eof();
                if (!traits_type::eq_int_type(value, traits_type::eof()))
                {
                    *pptr() = traits_type::to_char_type(value);
                    pbump(1);
                }
                return traits_type::not_eof(value);
            }

          public:
            explicit DescriptorBuffer(int fd) : fd_(fd)
            {
                setp(bytes_.data(), bytes_.data() + bytes_.size());
            }
        };

        class Output
        {
            fs::path target_, temporary_;
            int fd_ = -1;

          public:
            explicit Output(const Options &o)
            {
                if (!fs::is_regular_file(o.input))
                    throw std::runtime_error("stats: input must be an existing regular file");
                target_ = fs::absolute(o.output).lexically_normal();
                if (fs::weakly_canonical(target_) == fs::canonical(o.input))
                    throw std::runtime_error("stats: input and output must be distinct");
                if (fs::symlink_status(target_).type() != fs::file_type::not_found)
                    throw std::runtime_error("stats: output already exists: " + target_.string());
                if (!fs::is_directory(target_.parent_path()))
                    throw std::runtime_error("stats: output parent must already exist");
                // resolve the real parent dir before making the temp file there
                target_ = fs::canonical(target_.parent_path()) / target_.filename();
                std::string pattern =
                    (target_.parent_path() / ".bubblefinder-stats-XXXXXX").string();
                std::vector<char> writable(pattern.begin(), pattern.end());
                writable.push_back('\0');
                fd_ = ::mkstemp(writable.data());
                if (fd_ < 0)
                    throw io_error("cannot reserve temporary output");
                temporary_ = writable.data();
            }
            Output(const Output &) = delete;
            Output &operator=(const Output &) = delete;
            ~Output()
            {
                if (fd_ >= 0)
                    ::close(fd_);
                if (!temporary_.empty())
                    ::unlink(temporary_.c_str());
            }
            template <class Writer> void publish(Writer writer)
            {
                DescriptorBuffer buffer(fd_);
                std::ostream out(&buffer);
                out.exceptions(std::ios::badbit | std::ios::failbit);
                writer(out);
                out.flush();
                if (::fsync(fd_) != 0)
                    throw io_error("cannot sync output");
                // link() fails if the target exists, even as a symlink, so nothing is overwritten
                if (::link(temporary_.c_str(), target_.c_str()) != 0)
                    throw io_error("cannot publish output without replacement");
                if (::unlink(temporary_.c_str()) != 0)
                    throw io_error("output published but temporary cleanup failed");
                temporary_.clear();
                const int directory = ::open(target_.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
                if (directory < 0)
                    throw io_error("output published but directory open failed");
                const int synced = ::fsync(directory);
                const int saved_errno = errno;
                ::close(directory);
                if (synced != 0)
                {
                    errno = saved_errno;
                    throw io_error("output published but directory sync failed");
                }
            }
        };

        template <class Counts> void counts(std::ostream &out, const Counts &c)
        {
            out << "{\"nodes\":" << c.nodes << ",\"edges\":" << c.edges
                << ",\"components\":" << c.components << ",\"blocks\":" << c.blocks << '}';
        }

        struct Bindings
        {
            std::optional<spi::MappedGlobalNodeNamesView> names;
            std::optional<spi::haplotype_postings::View> haplotypes;
        };

        Bindings bind(const spi::MappedOuterV4Index &index, const Options &o)
        {
            Bindings result;
            if (const auto *section = index.find_unique_section(names_type))
            {
                result.names.emplace(index.section_payload(*section));
                if (result.names->count() != index.global_counts().nodes)
                    throw std::runtime_error("stats: GLOBNAME/global node count mismatch");
            }
            if (o.profile == "haplotypes" || o.command == "export")
            {
                if (index.find_unique_section(spi::haplotype_postings_section_type))
                    result.haplotypes.emplace(spi::haplotype_postings::bind_unique(index));
                else if (o.profile == "haplotypes" || o.records == "profiles")
                    throw std::runtime_error(
                        "stats: requested operation requires a haplotype postings section");
            }
            if (o.records == "nodes" && !result.names)
                throw std::runtime_error(
                    "stats export nodes: requires a GLOBNAME section; names cannot be inferred");
            return result;
        }

        void validation(std::ostream &out, const Bindings &b)
        {
            out << "{\"outer_directory_and_shard_envelopes\":true,"
                   "\"globname_shallow_bound\":"
                << (b.names ? "true" : "false")
                << ",\"happosts_shallow_bound\":" << (b.haplotypes ? "true" : "false")
                << ",\"deep_validation\":false,\"fingerprints_recomputed\":false,"
                   "\"cross_section_fingerprints_verified\":false,"
                   "\"name_aliases_certified\":false,\"topology_semantics_verified\":false,"
                   "\"spqr_recomputed\":false,\"topview_constructed\":false}";
        }

        // Prints what each section type of the .spqri file means. It reads no data,
        // so unknown types stay unknown
        void section_contract(std::ostream &out, std::string_view type)
        {
            struct Description
            {
                std::string_view type, content, requirement, dependencies, layout;
            };
            static constexpr Description descriptions[] = {
                {"GLOBNAME", "global raw ordinal to source node name",
                 "required by named structural queries", "[]", "versioned direct name columns"},
                {"NAMESIDX", "canonical name permutation and inverse aliases",
                 "optional acceleration; no bubble results", "[\"GLOBNAME\",\"HAPPOSTS\"]",
                 "fixed-width ranks and alias offsets; implicit singleton aliases supported"},
                {"GLOBHAPS", "physical source paths and oriented steps",
                 "source evidence for haplotype index construction", "[\"GLOBNAME\"]",
                 "versioned path/step columns or embedded GBWT representation"},
                {"HAPPOSTS", "node to eligible-haplotype profile and profile dictionary",
                 "required by boundary haplotype classification", "[\"GLOBNAME\",\"GLOBHAPS\"]",
                 "versioned profile encodings; no bubble classifications"},
                {"CARRMETA", "sample and haplotype identities for physical source paths",
                 "optional biological source evidence", "[\"GLOBNAME\",\"GLOBHAPS\"]",
                 "versioned source metadata bound by fingerprints"},
                {"HAPGBWT", "embedded GBWT haplotype paths",
                 "optional alternative path representation", "[\"GLOBNAME\",\"GLOBHAPS\"]",
                 "GBWT simple-sds; internal compression, not an outer codec"},
                {"SPQRVIEW", "complete raw SPQR trees, skeletons, twins and mappings",
                 "required by raw structural queries", "[\"shard envelope\",\"TOPOLOGY\"]",
                 "versioned block catalogue; static, snapshot or indexed compact representation"},
                {"TOPOLOGY", "raw block input graph, incidence and source mappings",
                 "required by structural queries", "[\"shard envelope\",\"GLOBNAME\"]",
                 "versioned fixed-width columns; packed local fields in v3"},
                {"DIRSPQR", "directed split graph block catalogue and complete directed SPQR trees",
                 "required by the directed-tree superbubble route",
                 "[\"shard envelope\",\"TOPOLOGY\"]",
                 "versioned split catalogue with embedded SPQRVIEW; tree-only mode supported"},
                {"GRAPHVIE", "raw or oriented graph profile",
                 "optional profile marker checked when present", "[]", "profile string"},
                {"ORIENTED", "legacy oriented shard metadata",
                 "legacy profile; rejected by generic raw query route", "[\"shard envelope\"]",
                 "oriented shard metadata"},
                {"RESEDGES", "residual input graph edges", "optional residual graph support",
                 "[\"shard envelope\"]", "residual edge records"},
                {"WIDECOMP", "wide graph component support", "optional wide graph support",
                 "[\"shard envelope\"]", "wide component records"},
                {"BLOCKCUT", "block-cut structure", "optional structural manifest",
                 "[\"shard envelope\"]", "block-cut records"},
                {"CUTDEGRE", "articulation incidence degrees", "optional structural manifest",
                 "[\"BLOCKCUT\"]", "degree records"},
                {"TOPVIEW", "legacy precomputed topology answer catalogue",
                 "legacy only; forbidden in newly produced generic indexes", "[\"GLOBNAME\"]",
                 "legacy answer columns; not used by current structural computation"},
            };
            const Description *found = nullptr;
            for (const auto &d : descriptions)
                if (d.type == type)
                {
                    found = &d;
                    break;
                }
            out << ",\"outer_codec\":\"none\",\"outer_chunked\":false,\"contract\":";
            if (!found)
            {
                out << "null";
                return;
            }
            out << "{\"content\":";
            quoted(out, found->content);
            out << ",\"requirement\":";
            quoted(out, found->requirement);
            out << ",\"dependencies\":" << found->dependencies;
            out << ",\"layout\":";
            quoted(out, found->layout);
            out << '}';
        }

        void report(std::ostream &out, const Options &o, const spi::MappedOuterV4Index &index,
                    const Bindings &b, double open_s, double bind_s)
        {
            out << std::setprecision(17)
                << "{\"schema\":\"bubblefinder.stats.index/v1\",\"status\":\"PASS\",\"input\":";
            quoted(out, o.input);
            out << ",\"profile\":";
            quoted(out, o.profile);
            out << ",\"format\":\"partitioned-outer-v4\",\"file_bytes\":" << index.file_size()
                << ",\"open_s\":" << open_s << ",\"bind_s\":" << bind_s
                << ",\"timing_scope\":\"open_mmap_directory_then_selected_shallow_views_excludes_output\","
                   "\"counts_source\":\"stored_outer_header_not_recomputed\",\"counts\":";
            counts(out, index.global_counts());
            out << ",\"validation\":";
            validation(out, b);
            out << ",\"shards\":[";
            for (std::uint64_t i = 0; i < index.shard_count(); ++i)
            {
                const auto &shard = index.shard(i);
                if (i)
                    out << ',';
                out << "{\"ordinal\":" << i << ",\"offset\":" << shard.descriptor.offset
                    << ",\"bytes\":" << shard.descriptor.size
                    << ",\"payload_bytes\":" << shard.payload_size
                    << ",\"mapping_count\":" << shard.mapping_count
                    << ",\"identity_mapping\":" << (shard.identity_mapping ? "true" : "false")
                    << ",\"counts\":";
                counts(out, shard.descriptor.counts);
                out << '}';
            }
            out << "],\"sections\":[";
            for (std::uint64_t i = 0; i < index.section_count(); ++i)
            {
                const auto &section = index.section(i).descriptor;
                if (i)
                    out << ',';
                out << "{\"ordinal\":" << i << ",\"type\":";
                std::string_view type(section.type.data(), section.type.size());
                while (!type.empty() && type.back() == '\0')
                    type.remove_suffix(1);
                quoted(out, type);
                out << ",\"offset\":" << section.offset << ",\"bytes\":" << section.size;
                section_contract(out, type);
                out << '}';
            }
            out << "],\"names\":";
            if (!b.names)
                out << "null";
            else
                out << "{\"count\":" << b.names->count()
                    << ",\"source_version\":" << b.names->source_version()
                    << ",\"raw_ordinals_preserved\":true}";
            out << ",\"haplotypes\":";
            if (!b.haplotypes)
                out << "null";
            else
            {
                const auto &c = b.haplotypes->counts();
                const auto &h = b.haplotypes->header();
                out << "{\"counts_source\":\"stored_happosts_header\",\"graph_nodes\":"
                    << c.graph_nodes << ",\"physical_records\":" << c.physical_records
                    << ",\"source_steps\":" << c.source_steps
                    << ",\"logical_groups\":" << c.logical_groups
                    << ",\"eligible_groups\":" << c.eligible_groups
                    << ",\"excluded_groups\":" << c.excluded_groups
                    << ",\"profile_count\":" << c.profile_count
                    << ",\"words_per_profile\":" << c.words_per_profile
                    << ",\"canonical_names\":" << c.canonical_names
                    << ",\"aliased_ordinals\":" << c.aliased_ordinals
                    << ",\"grouping_policy\":" << h.grouping_policy
                    << ",\"eligibility_policy\":" << h.eligibility_policy
                    << ",\"name_policy\":" << h.name_policy
                    << ",\"globhaps_version\":" << h.globhaps_version
                    << ",\"stored_flags\":" << h.flags << '}';
            }
            out << ",\"storage_contract\":{\"schema\":\"partitioned-section-description/1\","
                   "\"source\":\"native section headers and structural reader bindings\","
                   "\"outer_directory\":\"type[8], offset[u64], size[u64]\","
                   "\"outer_compression_allowed\":false,\"outer_chunking_supported\":false,"
                   "\"internal_encoding\":\"section-version specific; write buffer chunks are not storage chunks\","
                   "\"mapping_is_not_loading\":true,\"physical_page_reads_measured\":false,"
                   "\"dependency_meaning\":\"semantic binding; does not imply reading every payload\","
                   "\"inventory_views_bound\":[\"outer directory and shard envelopes\"";
            if (b.names)
                out << ",\"GLOBNAME\"";
            if (b.haplotypes)
                out << ",\"HAPPOSTS\"";
            out << "]},\"analysis_section_contracts\":{"
                   "\"scope\":\"current default raw outer-v4 query routes; excludes legacy/environment overrides and alternate algorithms\","
                   "\"basis\":\"native reader bindings, not page-fault measurements\","
                   "\"all\":{\"required\":[\"GLOBNAME\",\"HAPPOSTS\",\"SPQRVIEW\",\"TOPOLOGY\"],\"optional\":[\"NAMESIDX\",\"GRAPHVIE\"]},"
                   "\"isobubbles\":{\"same_as\":\"all\"},\"allobubbles\":{\"same_as\":\"all\"},"
                   "\"snarls\":{\"required\":[\"GLOBNAME\",\"SPQRVIEW\",\"TOPOLOGY\"]},"
                   "\"ultrabubbles_spqr\":{\"required\":[\"GLOBNAME\",\"SPQRVIEW\",\"TOPOLOGY\"]},"
                   "\"superbubbles\":{\"required\":[\"GLOBNAME\",\"DIRSPQR\",\"TOPOLOGY\"],"
                   "\"optional_ranked_output_pair\":[\"NAMESIDX\",\"HAPPOSTS\"]},"
                   "\"not_consumed_by_these_queries\":[\"TOPVIEW\",\"GLOBHAPS\",\"HAPGBWT\",\"CARRMETA\"],"
                   "\"outer_directory_and_shard_envelopes\":\"read for every route\","
                   "\"mapped_file_is_not_fully_loaded\":true}}\n";
        }

        // Optional export of one whole block. Queries never use it
        void structure_records(std::ostream &out, const Options &o)
        {
            namespace sv = spi::spqr_view;
            spi::MappedPartitionViews mapped(o.input);
            std::uint64_t shard_id = o.shard, block_id = o.block;
            if (o.example)
            {
                std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
                for (std::uint64_t s = 0; s < mapped.shard_count(); ++s)
                {
                    const auto views = mapped.bind_shard(s);
                    for (std::uint64_t b = 0; b < views.topology.blocks().size; ++b)
                    {
                        const auto rec = views.topology.blocks().at(b);
                        const auto tree = views.spqr.find_block(rec.block);
                        const auto edges = rec.input_edge_end - rec.input_edge_begin;
                        // pick a small example block
                        if (!tree.empty() && tree.tree_node_count() > 1 && edges >= 3 &&
                            edges < best)
                        {
                            best = edges;
                            shard_id = s;
                            block_id = b;
                        }
                    }
                }
                if (best == std::numeric_limits<std::uint64_t>::max())
                {
                    out << "{\"schema\":\"bubblefinder.stats.structure/v1\",\"record_type\":\"metadata\","
                           "\"status\":\"NOT_AVAILABLE\",\"reason\":\"no directly indexed multi-node SPQR block; legacy snapshot blocks require explicit selection\"}\n";
                    return;
                }
            }
            const auto views = mapped.bind_shard(shard_id);
            const auto &topology = views.topology;
            const auto rec = topology.blocks().at(block_id);
            const auto block = views.spqr.find_block(rec.block);
            const auto nodes = rec.node_end - rec.node_begin;
            const auto edges = rec.input_edge_end - rec.input_edge_begin;
            if (nodes >= sv::invalid_id || edges >= sv::invalid_id)
                throw std::runtime_error("structure export block exceeds local u32 domain");
            const auto *ns = mapped.index().find_unique_section(names_type);
            if (!ns)
                throw std::runtime_error("structure export requires GLOBNAME");
            spi::MappedGlobalNodeNamesView names(mapped.index().section_payload(*ns));
            auto global = [&](std::uint32_t local)
            {
                if (local >= nodes)
                    throw std::runtime_error("structure block node out of bounds");
                return topology.global_node(topology.block_nodes().at(rec.node_begin + local));
            };
            auto input = [&](std::uint32_t edge)
            {
                if (edge >= edges)
                    throw std::runtime_error("structure input edge out of bounds");
                return topology.block_input_endpoints().at(rec.input_edge_begin + edge);
            };
            out << "{\"schema\":\"bubblefinder.stats.structure/v1\",\"record_type\":\"metadata\",\"status\":\"PASS\",\"input\":";
            quoted(out, o.input);
            out << ",\"shard_id\":" << shard_id << ",\"block_ordinal\":" << block_id
                << ",\"block_id\":" << rec.block << ",\"component_id\":" << rec.component
                << ",\"tree_id\":\"raw/" << shard_id << '/' << rec.block
                << "\",\"input_nodes\":" << nodes << ",\"input_edges\":" << edges
                << ",\"bubble_membership_verified\":false,"
                   "\"source_edge_id_scope\":\"owning shard source edge\","
                   "\"selection\":";
            quoted(out, o.example
                            ? "smallest directly indexed multi-node SPQR block; illustrative only"
                            : "explicit shard and block");
            out << ",\"reduction_snapshot_available\":"
                << (block.has_sp_reduction_snapshot() ? "true" : "false");
            out << "}\n";
            for (std::uint32_t n = 0; n < nodes; ++n)
            {
                const auto raw = global(n);
                auto name = names.name(raw);
                out << "{\"record_type\":\"node\",\"local\":" << n << ",\"global_raw\":" << raw
                    << ",\"name\":";
                if (name.is_numeric())
                    quoted(out, std::to_string(name.numeric_value()));
                else
                    quoted(out, name.string_view_value());
                out << "}\n";
            }
            std::vector<std::uint32_t> endpoints;
            const bool snapshot_catalog = block.has_sp_reduction_snapshot();
            if (snapshot_catalog)
                endpoints.reserve(std::uint64_t(edges) * 2);
            for (std::uint32_t e = 0; e < edges; ++e)
            {
                auto p = input(e);
                global(p.source);
                global(p.target);
                if (snapshot_catalog)
                {
                    endpoints.push_back(p.source);
                    endpoints.push_back(p.target);
                }
                out << "{\"record_type\":\"input_edge\",\"id\":" << e << ",\"source\":" << p.source
                    << ",\"target\":" << p.target << ",\"source_edge_id\":"
                    << topology.block_input_edge_ids().at(rec.input_edge_begin + e)
                    << ",\"orientation_code\":"
                    << unsigned(topology.block_input_orientations().at(rec.input_edge_begin + e))
                    << "}\n";
            }
            sv::SpReductionInputCatalogView catalog;
            catalog.endpoints = endpoints.data();
            catalog.endpoints_len = endpoints.size();
            catalog.edge_ids =
                edges ? topology.block_input_edge_ids().data + rec.input_edge_begin : nullptr;
            catalog.edge_ids_len = edges;
            sv::CompactSpqrTree compact;
            sv::BorrowedSpqrTree tree;
            if (!block.empty())
            {
                if (block.node_types().empty() && block.has_sp_reduction_snapshot())
                {
                    compact = sv::CompactSpqrTree::bind_mapped(block, catalog);
                    tree = sv::BorrowedSpqrTree::bind_compact(compact);
                }
                else
                    tree = sv::BorrowedSpqrTree::bind(block);
            }
            std::vector<std::uint8_t> owners(edges, 0);
            std::uint64_t virtual_count = 0;
            struct TwinCheck
            {
                std::uint64_t key, back;
                std::uint32_t first, second;
            };
            std::vector<TwinCheck> twins;
            const bool borrowed_scratch = block.node_types().empty() && snapshot_catalog;
            for (std::uint32_t n = 0; n < tree.tree_node_count(); ++n)
            {
                out << "{\"record_type\":\"tree_node\",\"id\":" << n
                    << ",\"type_code\":" << unsigned(tree.node_type(n))
                    << ",\"parent\":" << tree.raw_parent(n) << ",\"children\":[";
                bool first = true;
                for (auto c : tree.children(n))
                {
                    if (!first)
                        out << ',';
                    first = false;
                    out << c;
                }
                out << "]}\n";
                // Get each skeleton once. Twin edge checks use this copy, so big skeletons are not rebuilt
                const auto sk = tree.skeleton(n);
                const auto count = sk.edge_count();
                for (std::uint32_t i = 0; i < count; ++i)
                {
                    const auto e = sk.edge(i);
                    const auto u = sk.original(e.source), v = sk.original(e.target);
                    global(u);
                    global(v);
                    out << "{\"record_type\":\"skeleton_edge\",\"tree_node\":" << n
                        << ",\"edge\":" << i << ",\"source_local\":" << e.source
                        << ",\"target_local\":" << e.target << ",\"source_block\":" << u
                        << ",\"target_block\":" << v;
                    if (e.real_edge != sv::invalid_id)
                    {
                        const auto p = input(e.real_edge);
                        if (!((p.source == u && p.target == v) ||
                              (p.source == v && p.target == u)) ||
                            owners[e.real_edge]++)
                            throw std::runtime_error(
                                "structure real edge endpoints/ownership mismatch");
                        out << ",\"real_edge\":" << e.real_edge;
                    }
                    else
                    {
                        ++virtual_count;
                        if (borrowed_scratch)
                        {
                            twins.push_back(
                                {(std::uint64_t(n) << 32) | i,
                                 (std::uint64_t(e.twin_tree_node) << 32) | e.twin_edge_index,
                                 std::min(u, v), std::max(u, v)});
                        }
                        else
                        {
                            // Each skeleton has its own storage, so jumping to the twin edge keeps sk valid
                            if (e.twin_tree_node >= tree.tree_node_count() ||
                                (e.twin_tree_node == n && e.twin_edge_index == i))
                                throw std::runtime_error(
                                    "structure reciprocal virtual twin mismatch");
                            const auto other = tree.skeleton(e.twin_tree_node);
                            if (e.twin_edge_index >= other.edge_count())
                                throw std::runtime_error(
                                    "structure reciprocal virtual twin mismatch");
                            const auto back = other.edge(e.twin_edge_index);
                            const auto a = other.original(back.source),
                                       b = other.original(back.target);
                            if (back.real_edge != sv::invalid_id || back.twin_tree_node != n ||
                                back.twin_edge_index != i || std::min(a, b) != std::min(u, v) ||
                                std::max(a, b) != std::max(u, v))
                                throw std::runtime_error(
                                    "structure reciprocal virtual twin mismatch");
                        }
                        out << ",\"virtual_id\":" << e.virtual_id
                            << ",\"twin_tree_node\":" << e.twin_tree_node
                            << ",\"twin_edge\":" << e.twin_edge_index;
                    }
                    out << "}\n";
                }
            }
            // records are sorted by (node, edge), so binary search works. No match is an error
            for (const auto &current : twins)
            {
                const auto it = std::lower_bound(twins.begin(), twins.end(), current.back,
                                                 [](const TwinCheck &t, std::uint64_t key)
                                                 { return t.key < key; });
                if (it == twins.end() || it->key != current.back || it->back != current.key ||
                    it->first != current.first || it->second != current.second ||
                    it->key == current.key)
                    throw std::runtime_error("structure reciprocal virtual twin mismatch");
            }
            if (tree.valid() && (std::find(owners.begin(), owners.end(), 0) != owners.end() ||
                                 virtual_count != 2ull * (tree.tree_node_count() - 1)))
                throw std::runtime_error("structure incomplete tree coverage");
            if (block.has_sp_reduction_snapshot())
            {
                sv::MappedSpReductionSnapshot snapshot;
                std::string error;
                if (!sv::bind_mapped_sp_reduction_snapshot(block, catalog, snapshot, &error))
                    throw std::runtime_error("structure snapshot: " + error);
                const auto &t = snapshot.tree;
                for (std::uint64_t n = 0; n < t.core_nodes_len; ++n)
                    out << "{\"record_type\":\"core_node\",\"id\":" << n
                        << ",\"block_node\":" << t.core_nodes_ptr[n] << "}\n";
                auto ref = [&](SpCompressChildRef value)
                {
                    out << "{\"kind\":\"" << (SP_COMPRESS_CHILD_IS_MACRO(value) ? "macro" : "edge")
                        << "\",\"id\":" << (value & SP_COMPRESS_PAYLOAD_MASK) << '}';
                };
                for (std::uint64_t m = 0; m < t.macros_len; ++m)
                {
                    const auto &macro = t.macros_ptr[m];
                    out << "{\"record_type\":\"macro\",\"id\":" << m
                        << ",\"kind\":" << unsigned(macro.kind) << ",\"left\":" << macro.left
                        << ",\"right\":" << macro.right << ",\"children\":[";
                    for (std::uint64_t i = 0; i < macro.children_count; ++i)
                    {
                        if (i)
                            out << ',';
                        ref(t.children_ptr[macro.children_offset + i]);
                    }
                    out << "]}\n";
                }
                for (std::uint64_t e = 0; e < t.core_edges_len; ++e)
                {
                    const auto &core = t.core_edges_ptr[e];
                    out << "{\"record_type\":\"core_edge\",\"id\":" << e << ",\"source\":" << core.u
                        << ",\"target\":" << core.v << ",\"expansion\":";
                    ref(core.child);
                    out << "}\n";
                }
            }
            out << "{\"record_type\":\"complete\",\"tree_nodes\":" << tree.tree_node_count()
                << ",\"virtual_incidences\":" << virtual_count << ",\"real_edges\":" << edges
                << "}\n";
        }

        void records(std::ostream &out, const Options &o, const spi::MappedOuterV4Index &index,
                     const Bindings &b)
        {
            out << "{\"schema\":\"bubblefinder.stats.export/v1\",\"record_type\":\"metadata\",\"records\":";
            quoted(out, o.records);
            out << ",\"input\":";
            quoted(out, o.input);
            out << ",\"node_id_space\":\"raw_global_ordinal_u64\","
                   "\"haplotype_id_space\":\"happosts_eligible_group_ordinal\","
                   "\"biological_names_exported\":false,\"haplotype_profiles_available\":"
                << (b.haplotypes ? "true" : "false") << ",\"validation\":";
            validation(out, b);
            if (b.haplotypes)
            {
                out << ",\"profile_count\":" << b.haplotypes->counts().profile_count
                    << ",\"eligible_haplotype_count\":" << b.haplotypes->counts().eligible_groups
                    << ",\"grouping_policy\":" << b.haplotypes->header().grouping_policy;
            }
            out << ",\"record_access_validation\":";
            quoted(out, o.records == "nodes" ? "name_access_and_profile_id_bounds"
                                             : "profile_cardinality_and_bitmap_high_bits");
            out << "}\n";
            if (o.records == "nodes")
            {
                for (std::uint64_t node = 0; node < index.global_counts().nodes; ++node)
                {
                    const auto name = b.names->name(node);
                    out << "{\"record_type\":\"node\",\"ordinal\":" << node << ",\"name\":";
                    if (name.is_numeric())
                        quoted(out, std::to_string(name.numeric_value()));
                    else
                        quoted(out, name.string_view_value());
                    out << ",\"profile_id\":";
                    if (b.haplotypes)
                        out << b.haplotypes->profile_id(node);
                    else
                        out << "null";
                    out << "}\n";
                }
            }
            else
            {
                const auto &view = *b.haplotypes;
                for (std::uint64_t id = 0; id < view.counts().profile_count; ++id)
                {
                    if (id > std::numeric_limits<std::uint32_t>::max())
                        throw std::runtime_error(
                            "stats export profiles: profile ID exceeds the haplotype postings API width");
                    const auto presence =
                        view.profile_presence(static_cast<std::uint32_t>(id)).present_paths;
                    out << "{\"record_type\":\"profile\",\"profile_id\":" << id
                        << ",\"cardinality\":" << presence.size << ",\"haplotype_ids\":[";
                    bool first = true;
                    // walk each bitmap once, because at() would restart from word 0 each time
                    for (std::uint64_t word_index = 0; word_index < presence.word_count;
                         ++word_index)
                    {
                        auto word = presence.word_at(word_index);
                        while (word)
                        {
                            const auto bit = static_cast<unsigned>(__builtin_ctzll(word));
                            const auto ordinal = word_index * 64U + bit;
                            if (ordinal >= presence.path_count)
                                throw std::runtime_error(
                                    "stats export profiles: invalid eligible haplotype ordinal");
                            if (!first)
                                out << ',';
                            out << ordinal;
                            first = false;
                            word &= word - 1;
                        }
                    }
                    out << "]}\n";
                }
            }
        }
    }

    int maybe_run_index_cli(int argc, char **argv)
    {
        if (argc < 3 || !argv || !argv[1] || !argv[2] || std::string_view(argv[1]) != "stats" ||
            (std::string_view(argv[2]) != "index" && std::string_view(argv[2]) != "export"))
            return -1;
        if (argc == 4 && argv[3] &&
            (std::string_view(argv[3]) == "--help" || std::string_view(argv[3]) == "-h"))
        {
            help(argv[2]);
            return 0;
        }
        const auto options = parse(argc, argv);
        Output output(options);
        if (options.records == "structure")
        {
            output.publish([&](std::ostream &out) { structure_records(out, options); });
            return 0;
        }
        const auto t0 = Clock::now();
        spi::MappedOuterV4Index index(options.input);
        const auto t1 = Clock::now();
        const auto bindings = bind(index, options);
        const auto t2 = Clock::now();
        output.publish(
            [&](std::ostream &out)
            {
                if (options.command == "index")
                    report(out, options, index, bindings,
                           std::chrono::duration<double>(t1 - t0).count(),
                           std::chrono::duration<double>(t2 - t1).count());
                else
                    records(out, options, index, bindings);
            });
        return 0;
    }

    // Command line part that runs a list of analyses from one saved index and writes the results to a folder.
    namespace
    {
        namespace fs = std::filesystem;
        std::string quote(const std::string &s)
        {
            std::ostringstream out;
            out << '"';
            constexpr char hex[] = "0123456789abcdef";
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

        using RssSampler = CurrentRssMonitor;

        struct Bundle
        {
            fs::path target, staging;
            explicit Bundle(const std::string &path)
            {
                if (path.empty() || path == "-")
                    throw std::runtime_error("stats session: output directory is required");
                target = fs::weakly_canonical(fs::absolute(path));
                if (fs::symlink_status(fs::absolute(path)).type() != fs::file_type::not_found)
                    throw std::runtime_error("stats session: output directory must not exist");
                if (!fs::is_directory(target.parent_path()))
                    throw std::runtime_error("stats session: output parent must exist");
                std::string pattern = target.string() + ".stage-XXXXXX";
                std::vector<char> bytes(pattern.begin(), pattern.end());
                bytes.push_back(0);
                if (!::mkdtemp(bytes.data()))
                    throw std::runtime_error(
                        "stats session: cannot create private output staging directory");
                staging = bytes.data();
            }
            ~Bundle()
            {
                if (!staging.empty())
                {
                    std::error_code ec;
                    fs::remove_all(staging, ec);
                }
            }
            void publish()
            {
#ifdef SYS_renameat2
                constexpr unsigned no_replace = 1u;
                if (::syscall(SYS_renameat2, AT_FDCWD, staging.c_str(), AT_FDCWD, target.c_str(),
                              no_replace) != 0)
                    throw std::runtime_error(
                        "stats session: atomic no-replace publication failed: " +
                        std::string(std::strerror(errno)));
                staging.clear();
#else
                throw std::runtime_error(
                    "stats session: atomic directory publication is unavailable on this platform");
#endif
            }
        };

        struct FileIdentity
        {
            struct stat value
            {
            };
            explicit FileIdentity(const std::string &path)
            {
                if (::stat(path.c_str(), &value) != 0 || !S_ISREG(value.st_mode))
                    throw std::runtime_error("stats session: input is not a readable regular file");
            }
            bool matches(const FileIdentity &other) const
            {
                const auto &b = other.value;
                return value.st_dev == b.st_dev && value.st_ino == b.st_ino &&
                       value.st_size == b.st_size && value.st_mtim.tv_sec == b.st_mtim.tv_sec &&
                       value.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
                       value.st_ctim.tv_sec == b.st_ctim.tv_sec &&
                       value.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
            }
        };

        template <class StructuralOwner>
        std::uint64_t analyze(const StructuralOwner &owner, const std::string &name,
                              const std::string &output, bool trivial, std::uint32_t threads)
        {
            if (name == "all")
            {
                const auto selection = name == "all"          ? haplobubble::CompactSelection::All
                                       : name == "isobubbles" ? haplobubble::CompactSelection::Iso
                                                              : haplobubble::CompactSelection::Allo;
                const auto result = haplobubble::compute_partition_spqr_to_tsv(
                    owner, output, selection, trivial, threads);
                return result.merge.final_rows;
            }
            if (name == "ultrabubbles")
                return haplobubble::reload_spqr_ultrabubbles_to_tsv(owner, output, trivial,
                                                                    threads);
            const auto result =
                name == "snarls"
                    ? haplobubble::try_reload_spqr_snarls(owner, output, trivial, threads)
                    : haplobubble::try_reload_spqr_superbubbles(owner, output, threads, trivial);
            if (!result)
                throw std::runtime_error(
                    "stats session: retained structural capabilities unavailable for " + name);
            return *result;
        }
    }

    int maybe_run_retained_cli(int argc, char **argv)
    {
        // Requests on a partitioned index are handled first, on their own, never through `stats session`
        if (const int status = maybe_run_partitioned_native_cli(argc, argv); status >= 0)
            return status;
        if (argc < 3 || std::string(argv[1]) != "stats" || std::string(argv[2]) != "session")
            return -1;
        bool retained = false;
        for (int i = 3; i < argc; ++i)
        {
            const std::string key(argv[i]);
            retained = retained || key == "--analyses" || key == "-g" || key == "--input" ||
                       key == "--output-dir";
        }
        if (!retained)
            return -1;
        std::string input, output, list;
        std::uint32_t workers = 1;
        bool trivial = false;
        std::set<std::string> seen;
        for (int i = 3; i < argc; ++i)
        {
            std::string key(argv[i]);
            if (key == "--input")
                key = "-g";
            if (key == "--threads")
                key = "-j";
            if (key == "--include-trivial")
                key = "-T";
            if (!seen.insert(key).second)
                throw std::runtime_error("stats session: repeated option " + key);
            if (key == "-T")
            {
                trivial = true;
                continue;
            }
            if (key != "-g" && key != "--output-dir" && key != "--analyses" && key != "-j")
                throw std::runtime_error("stats session: unknown retained-session option " + key);
            if (++i == argc || !argv[i][0])
                throw std::runtime_error("stats session: missing option value");
            const std::string val(argv[i]);
            if (key == "-g")
                input = val;
            else if (key == "--output-dir")
                output = val;
            else if (key == "--analyses")
                list = val;
            else
            {
                const auto parsed = std::from_chars(val.data(), val.data() + val.size(), workers);
                if (parsed.ec != std::errc{} || parsed.ptr != val.data() + val.size() ||
                    workers == 0 || workers > 2147483647u)
                    throw std::runtime_error("stats session: invalid thread count");
            }
        }
        const std::set<std::string> allowed{"all",    "isobubbles",   "allobubbles",
                                            "snarls", "superbubbles", "ultrabubbles"};
        std::vector<std::string> analyses;
        std::size_t begin = 0;
        for (;;)
        {
            const auto end = list.find(',', begin);
            const auto name = list.substr(begin, end == std::string::npos ? end : end - begin);
            if (!allowed.count(name))
                throw std::runtime_error(
                    "stats session: --analyses requires an explicit ordered list of supported analyses");
            analyses.push_back(name);
            if (end == std::string::npos)
                break;
            begin = end + 1;
        }
        if (trivial && std::find(analyses.begin(), analyses.end(), "snarls") != analyses.end())
            throw std::runtime_error(
                "stats session: snarls -T retained execution is not qualified; use the ordinary source command");
        input = fs::canonical(input).string();
        const FileIdentity identity(input);
        Bundle bundle(output);
        spqr_set_thread_count(workers);
        const auto session_begin = Clock::now();
        const auto open_begin = Clock::now();
        RssSampler open_sampler;
        std::uint64_t owner_opens = 0;
        const bool native_input = fs::path(input).extension() != ".spqri";
        std::unique_ptr<spqr_partition_index::MappedPartitionViews> mapped;
        std::unique_ptr<spqr_index::NativeStructuralReady> native;
        if (native_input)
        {
            const bool profiles = std::any_of(analyses.begin(), analyses.end(),
                                              [](const std::string &a) { return a == "all"; });
            const bool directed =
                std::find(analyses.begin(), analyses.end(), "superbubbles") != analyses.end();
            native = std::make_unique<spqr_index::NativeStructuralReady>(
                spqr_index::build_native_gfa_structural_ready(
                    {input, (bundle.staging / "session.json").string(), workers, profiles,
                     directed}));
        }
        else
        {
            mapped = std::make_unique<spqr_partition_index::MappedPartitionViews>(input);
        }
        ++owner_opens;
        const auto open_peak = open_sampler.finish();
        const auto open_s = std::chrono::duration<double>(Clock::now() - open_begin).count();
        std::ostringstream report;
        report
            << std::setprecision(17)
            << "{\"schema\":\"bubblefinder-stats-retained-session/1\",\"completed\":true,\"input\":"
            << quote(input) << ",\"threads\":" << workers
            << ",\"include_trivial\":" << (trivial ? "true" : "false")
            << ",\"structural_owner_opens\":" << owner_opens << ",\"preparation\":{\"contract\":"
            << quote(native_input
                         ? "read_gfa_build_raw_optional_directed_profiles_release_source_transients"
                         : "partitioned_mmap_owner_and_directory_only")
            << ",\"native_source\":" << (native_input ? "true" : "false")
            << ",\"seconds\":" << open_s << ",\"sampled_peak_current_rss_bytes\":" << open_peak
            << "},\"contract\":{"
            << "\"query_binding_and_tsv_included\":true,\"atomic_bundle_publication_in_query_timer\":false,"
               "\"bubble_answers_retained_between_queries\":false,\"persistent_bubbles_required\":false,"
               "\"ultrabubbles_algorithm\":\"spqr\",\"superbubbles_semantics\":\"ordinary_bidirected\","
               "\"rss_peak_method\":\"sampled_current_rss_1ms_lower_bound\",\"monitor_threads\":1},\"analyses\":[";
        for (std::size_t i = 0; i < analyses.size(); ++i)
        {
            if (!identity.matches(FileIdentity(input)))
                throw std::runtime_error("stats session: input changed during session");
            const std::string filename = std::to_string(i + 1) + "-" + analyses[i] + ".tsv";
            const auto query_begin = Clock::now();
            const auto rss_before = memtime::currentRSSBytes();
            RssSampler query_sampler;
            const auto count =
                native ? analyze(*native, analyses[i], (bundle.staging / filename).string(),
                                 trivial, workers)
                       : analyze(*mapped, analyses[i], (bundle.staging / filename).string(),
                                 trivial, workers);
            const auto peak = query_sampler.finish();
            const auto elapsed = std::chrono::duration<double>(Clock::now() - query_begin).count();
            if (i)
                report << ',';
            report << "{\"ordinal\":" << i << ",\"analysis\":" << quote(analyses[i])
                   << ",\"output\":" << quote(filename) << ",\"seconds\":" << elapsed
                   << ",\"current_rss_before_bytes\":" << rss_before
                   << ",\"sampled_peak_current_rss_bytes\":" << peak
                   << ",\"current_rss_after_bytes\":" << memtime::currentRSSBytes()
                   << ",\"process_lifetime_peak_rss_bytes\":" << memtime::peakRSSBytes()
                   << ",\"output_bytes\":" << fs::file_size(bundle.staging / filename)
                   << ",\"emitted_rows\":" << count << '}';
        }
        if (!identity.matches(FileIdentity(input)))
            throw std::runtime_error("stats session: input changed during session");
        native.reset();
        mapped.reset();
        report << "],\"total_before_publication_seconds\":"
               << std::chrono::duration<double>(Clock::now() - session_begin).count() << "}\n";
        std::ofstream json(bundle.staging / "session.json", std::ios::binary);
        json << report.str();
        json.close();
        if (!json)
            throw std::runtime_error("stats session: cannot finish report");
        bundle.publish();
        return 0;
    }
}

// Gets the SPQR backend ready for a run and writes a small JSON report about it.
extern char **environ;

namespace bubblefinder::stats
{
    namespace
    {
        std::uint64_t elapsed_ns(Clock::time_point begin, Clock::time_point end)
        {
            const auto value =
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
            if (value < 0)
                throw std::runtime_error("backend preparation clock moved backwards");
            return static_cast<std::uint64_t>(value);
        }

        void validate_result(const BackendPreparationResult &result)
        {
            const bool rust = result.backend == "rust";
            if ((!rust && result.backend != "ogdf" && result.backend != "sagemath") ||
                !result.completed || result.prepared_blocks > result.input_blocks ||
                result.skipped_blocks != result.input_blocks - result.prepared_blocks ||
                (rust &&
                 (result.native_u32_blocks > result.prepared_blocks ||
                  result.wide_u64_blocks != result.prepared_blocks - result.native_u32_blocks)) ||
                (!rust && (result.native_u32_blocks || result.wide_u64_blocks)) ||
                (!result.prepared_blocks && result.backend_conversion_ns))
                throw std::runtime_error(
                    "cannot publish incomplete/inconsistent backend preparation");
        }

        std::string helper_runner(const BackendPreparationRequest &request)
        {
            const char *configured =
                std::getenv(request.backend == "ogdf" ? "BUBBLEFINDER_SPQR_OGDF_RUNNER"
                                                      : "BUBBLEFINDER_SPQR_SAGE_RUNNER");
            if (configured && *configured)
            {
                if (::access(configured, X_OK) != 0)
                    throw std::runtime_error(
                        "backend preparation configured helper is not executable");
                return configured;
            }
            namespace fs = std::filesystem;
            const fs::path executable = request.program_path.empty()
                                            ? fs::canonical("/proc/self/exe")
                                            : fs::canonical(request.program_path);
            const auto sibling =
                executable.parent_path() /
                (request.backend == "ogdf" ? "BubbleFinder-spqr-ogdf" : "BubbleFinder-spqr-sage");
            if (::access(sibling.c_str(), X_OK) != 0)
                throw std::runtime_error("backend preparation helper is unavailable: " +
                                         sibling.string());
            return sibling.string();
        }

        BackendPreparationResult
        prepare_external(const BackendPreparationRequest &request,
                         const std::function<void(const BackendPreparationResult &)> &progress)
        {
            const auto runner = helper_runner(request);
            BlockReader input(request.blocks_path);
            BackendPreparationResult result;
            result.backend = request.backend;
            result.input_blocks = input.header();
            if (progress)
                progress(result);
            auto pattern =
                (std::filesystem::temp_directory_path() / "bubblefinder-prepare-XXXXXX").string();
            std::vector<char> bytes(pattern.begin(), pattern.end());
            bytes.push_back(0);
            const int fd = ::mkstemp(bytes.data());
            if (fd < 0)
                throw std::runtime_error("cannot reserve backend preparation receipt");
            const std::string path(bytes.data());
            if (::close(fd) != 0)
            {
                ::unlink(path.c_str());
                throw std::runtime_error("cannot close backend preparation receipt");
            }
            try
            {
                std::vector<std::string> arguments{runner, "--prepare-only", request.blocks_path,
                                                   path};
                std::vector<char *> raw;
                for (auto &arg : arguments)
                    raw.push_back(arg.data());
                raw.push_back(nullptr);
                pid_t child = -1;
                const int error =
                    ::posix_spawn(&child, runner.c_str(), nullptr, nullptr, raw.data(), environ);
                if (error)
                    throw std::runtime_error("cannot spawn backend preparation helper: " +
                                             std::string(std::strerror(error)));
                int status = 0;
                while (::waitpid(child, &status, 0) < 0)
                {
                    if (errno != EINTR)
                        throw std::runtime_error("cannot wait for backend preparation helper");
                }
                if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
                    throw std::runtime_error("backend preparation helper failed (wait status " +
                                             std::to_string(status) + ")");
                if (std::filesystem::file_size(path) > 1024)
                    throw std::runtime_error("oversized backend preparation receipt");
                std::ifstream receipt(path);
                std::string magic, version, backend;
                if (!(receipt >> magic >> version >> backend) || magic != "BFSPQRP" ||
                    version != "1" || backend != request.backend)
                    throw std::runtime_error(
                        "unsupported backend preparation receipt (expected BFSPQRP v1)");
                auto number = [&]()
                {
                    std::string token;
                    std::uint64_t value = 0;
                    if (!(receipt >> token))
                        throw std::runtime_error("truncated backend preparation receipt");
                    const auto parsed =
                        std::from_chars(token.data(), token.data() + token.size(), value);
                    if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size())
                        throw std::runtime_error("invalid backend preparation counter");
                    return value;
                };
                if (number() != result.input_blocks)
                    throw std::runtime_error("backend preparation input block count mismatch");
                result.prepared_blocks = number();
                result.skipped_blocks = number();
                result.native_u32_blocks = number();
                result.wide_u64_blocks = number();
                result.backend_conversion_ns = number();
                if (number() != 0)
                    throw std::runtime_error("backend preparation helper invoked a solver");
                std::string trailing;
                if (receipt >> trailing)
                    throw std::runtime_error("trailing backend preparation receipt data");
                if (receipt.bad())
                    throw std::runtime_error("cannot read backend preparation receipt");
                result.completed = true;
                validate_result(result);
                result.completed = false;
                if (progress)
                    progress(result);
                result.completed = true;
                ::unlink(path.c_str());
                return result;
            }
            catch (...)
            {
                ::unlink(path.c_str());
                throw;
            }
        }
    }

    BackendPreparationResult
    prepare_backend(const BackendPreparationRequest &request,
                    const std::function<void(const BackendPreparationResult &)> &progress)
    {
        if (request.backend != "rust" && request.backend != "ogdf" && request.backend != "sagemath")
            throw std::runtime_error("stats spqr prepare-only: unsupported backend '" +
                                     request.backend + "'");
        if (request.threads != 1)
            throw std::runtime_error("stats spqr prepare-only currently requires -j 1");
        if (request.blocks_path.empty())
            throw std::runtime_error("stats spqr prepare-only requires a BFSPQRB input path");
        if (request.backend != "rust")
            return prepare_external(request, progress);
        // The Rust thread pool size can be set only once and can't be read back.
        // If it was set elsewhere, fail because the count can't be checked
        static const bool owns_thread_binding = spqr_set_thread_count(1);
        if (!owns_thread_binding)
            throw std::runtime_error("cannot bind Rust backend preparation to one thread");

        BlockReader input(request.blocks_path);
        BackendPreparationResult result;
        result.input_blocks = input.header();
        if (progress)
            progress(result);
        for (std::uint64_t block = 0; block < result.input_blocks; ++block)
        {
            const auto [node_count, edge_count] = input.block_header();
            if (!spqr_stats_io::eligible(node_count, edge_count))
            {
                input.validate_edges(node_count, edge_count);
                ++result.skipped_blocks;
                if (progress)
                    progress(result);
                continue;
            }
            std::vector<std::uint64_t> sources, targets;
            input.arrays(node_count, edge_count, sources, targets);
            // Same size limits as a normal query run, including the limits on internal ids
            const bool native = !gfa_wide::needs_wide_ids(node_count, edge_count);
            if (native)
            {
                using Owner = std::unique_ptr<SpqrGraphFFI, decltype(&spqr_graph_free)>;
                const auto begin = Clock::now();
                // The u64->u32 copy is counted in the timer on purpose
                std::vector<std::uint32_t> sources32(sources.begin(), sources.end());
                std::vector<std::uint32_t> targets32(targets.begin(), targets.end());
                Owner graph(spqr_graph_from_arrays(static_cast<std::uint32_t>(node_count),
                                                   sources32.data(), targets32.data(),
                                                   static_cast<std::uint32_t>(edge_count)),
                            spqr_graph_free);
                const auto end = Clock::now();
                if (!graph)
                    throw std::runtime_error("Rust prepare-only graph factory failed");
                if (spqr_graph_num_nodes(graph.get()) != node_count ||
                    spqr_graph_num_edges(graph.get()) != edge_count)
                    throw std::runtime_error(
                        "Rust prepare-only graph counts differ from validated input");
                spqr_stats_io::add(result.backend_conversion_ns, elapsed_ns(begin, end),
                                   "backend preparation nanoseconds");
                ++result.native_u32_blocks;
            }
            else
            {
                using Owner = std::unique_ptr<SpqrGraphFFI64, decltype(&spqr_graph_free_u64)>;
                const auto begin = Clock::now();
                Owner graph(spqr_graph_from_arrays_u64(node_count, sources.data(), targets.data(),
                                                       edge_count),
                            spqr_graph_free_u64);
                const auto end = Clock::now();
                if (!graph)
                    throw std::runtime_error("Rust prepare-only wide graph factory failed");
                if (spqr_graph_num_nodes_u64(graph.get()) != node_count ||
                    spqr_graph_num_edges_u64(graph.get()) != edge_count)
                    throw std::runtime_error(
                        "Rust prepare-only wide graph counts differ from validated input");
                spqr_stats_io::add(result.backend_conversion_ns, elapsed_ns(begin, end),
                                   "backend preparation nanoseconds");
                ++result.wide_u64_blocks;
            }
            ++result.prepared_blocks;
            if (progress)
                progress(result);
        }
        input.finish();
        result.completed = true;
        return result;
    }

    void write_backend_preparation_json(std::ostream &output,
                                        const BackendPreparationResult &result)
    {
        validate_result(result);
        output << "{\"schema\":\"bubblefinder-stats-backend-preparation/1\","
               << "\"status\":\"PASS\",\"backend\":\"" << result.backend << "\",\"threads\":1,"
               << "\"measurement_scope\":\"backend_preparation_only\",\"solve_calls\":0,"
               << "\"backend_conversion_ns\":" << result.backend_conversion_ns
               << ",\"backend_conversion_time_s\":" << std::setprecision(17)
               << static_cast<double>(result.backend_conversion_ns) / 1e9
               << ",\"input_blocks\":" << result.input_blocks
               << ",\"prepared_blocks\":" << result.prepared_blocks
               << ",\"skipped_blocks\":" << result.skipped_blocks
               << ",\"native_u32_blocks\":" << result.native_u32_blocks
               << ",\"wide_u64_blocks\":" << result.wide_u64_blocks
               << ",\"backend_graph_blocks\":" << result.prepared_blocks
               << ",\"canonical_certificate\":null,"
               << "\"conversion_timer_contract\":\"eligible_block_u64_columns_to_" << result.backend
               << "_graph_v1\","
               << "\"u32_narrowing_included\":" << (result.backend == "rust" ? "true" : "false")
               << ",\"block_input_io_included\":false,"
               << "\"graph_destruction_included\":false,\"postcondition_checks_included\":false,"
               << "\"publication_included\":false,\"solved_result_format_modified\":false}\n";
        if (!output)
            throw std::runtime_error("cannot write backend preparation JSON");
    }
}
