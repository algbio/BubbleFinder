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
#include <set>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/syscall.h>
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
                       "--records nodes|profiles\n"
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
                    !(key == "--records" && o.command == "export"))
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
                else
                    o.records = argv[i];
            }
            if (o.input.empty() || o.output.empty())
                throw std::runtime_error("stats: -g INPUT and -o OUTPUT are required");
            if (o.command == "index" && o.profile != "topology" && o.profile != "haplotypes")
                throw std::runtime_error("stats index: --profile must be topology or haplotypes");
            if (o.command == "export" && o.records != "nodes" && o.records != "profiles")
                throw std::runtime_error("stats export: --records nodes or profiles is required");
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
                out << ",\"offset\":" << section.offset << ",\"bytes\":" << section.size << '}';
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
            out << "}\n";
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
