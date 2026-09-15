// Provenance of bubbles, which haplotype paths go through each bubble, from reading the paths to the exported
// JSONL records.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <system_error>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "stats/provenance/provenance.hpp"
#include "util/safe_files.hpp"
#include "io/gfa_parser.hpp"

// Gives each bubble pair a stable id and checks the pair is well formed.
namespace bubblefinder::stats::provenance
{
    using bfcore::Sha256;
    using bfcore::sha256_hex;
    namespace
    {

        void validate_utf8(std::string_view value, std::string_view label)
        {
            const auto *bytes = reinterpret_cast<const unsigned char *>(value.data());
            std::size_t index = 0;
            while (index < value.size())
            {
                const unsigned char first = bytes[index];
                std::size_t width = 0;
                std::uint32_t codepoint = 0;
                if (first <= 0x7fU)
                {
                    width = 1;
                    codepoint = first;
                }
                else if (first >= 0xc2U && first <= 0xdfU)
                {
                    width = 2;
                    codepoint = first & 0x1fU;
                }
                else if (first >= 0xe0U && first <= 0xefU)
                {
                    width = 3;
                    codepoint = first & 0x0fU;
                }
                else if (first >= 0xf0U && first <= 0xf4U)
                {
                    width = 4;
                    codepoint = first & 0x07U;
                }
                else
                {
                    throw std::invalid_argument(std::string(label) + " is not valid UTF-8");
                }
                if (width > value.size() - index)
                {
                    throw std::invalid_argument(std::string(label) + " is truncated UTF-8");
                }
                for (std::size_t offset = 1; offset < width; ++offset)
                {
                    const unsigned char next = bytes[index + offset];
                    if ((next & 0xc0U) != 0x80U)
                    {
                        throw std::invalid_argument(std::string(label) + " is not valid UTF-8");
                    }
                    codepoint = (codepoint << 6U) | (next & 0x3fU);
                }
                const std::uint32_t minimum = width == 1   ? 0U
                                              : width == 2 ? 0x80U
                                              : width == 3 ? 0x800U
                                                           : 0x10000U;
                if (codepoint < minimum || codepoint > 0x10ffffU ||
                    (codepoint >= 0xd800U && codepoint <= 0xdfffU))
                {
                    throw std::invalid_argument(std::string(label) + " is not canonical UTF-8");
                }
                index += width;
            }
        }

        void validate_endpoint(const Endpoint &endpoint, std::string_view label)
        {
            if (endpoint.node.empty())
            {
                throw std::invalid_argument(std::string(label) + ".node must not be empty");
            }
            if (endpoint.node.find_first_of("\t\r\n") != std::string::npos)
            {
                throw std::invalid_argument(std::string(label) + ".node must be single-line");
            }
            validate_utf8(endpoint.node, std::string(label) + ".node");
        }

    }

    bool operator==(const Endpoint &left, const Endpoint &right) noexcept
    {
        return left.node == right.node && left.reverse == right.reverse;
    }

    bool operator<(const Endpoint &left, const Endpoint &right) noexcept
    {
        return std::tie(left.node, left.reverse) < std::tie(right.node, right.reverse);
    }

    bool operator==(const Pair &left, const Pair &right) noexcept
    {
        return left.first == right.first && left.second == right.second;
    }

    bool operator<(const Pair &left, const Pair &right) noexcept
    {
        return std::tie(left.first.node, left.first.reverse, left.second.node,
                        left.second.reverse) < std::tie(right.first.node, right.first.reverse,
                                                        right.second.node, right.second.reverse);
    }

    Pair canonical_pair(Endpoint first, Endpoint second)
    {
        validate_endpoint(first, "boundary_1");
        validate_endpoint(second, "boundary_2");
        if (first == second)
        {
            throw std::invalid_argument("export boundaries must be distinct oriented endpoints");
        }
        if (second < first)
        {
            std::swap(first, second);
        }
        return {std::move(first), std::move(second)};
    }

    void validate_canonical_pair(const Pair &pair)
    {
        validate_endpoint(pair.first, "boundary_1");
        validate_endpoint(pair.second, "boundary_2");
        if (!(pair.first < pair.second))
        {
            throw std::invalid_argument("export pair is not in strict canonical endpoint order");
        }
    }

    std::string json_string(std::string_view value)
    {
        validate_utf8(value, "JSON string");
        std::string output;
        output.reserve(value.size() + 2);
        output.push_back('"');
        constexpr char hex[] = "0123456789abcdef";
        for (const unsigned char byte : value)
        {
            switch (byte)
            {
            case '"':
                output += "\\\"";
                break;
            case '\\':
                output += "\\\\";
                break;
            case '\b':
                output += "\\b";
                break;
            case '\f':
                output += "\\f";
                break;
            case '\n':
                output += "\\n";
                break;
            case '\r':
                output += "\\r";
                break;
            case '\t':
                output += "\\t";
                break;
            default:
                if (byte < 0x20U)
                {
                    output += "\\u00";
                    output.push_back(hex[byte >> 4U]);
                    output.push_back(hex[byte & 0x0fU]);
                }
                else
                {
                    output.push_back(static_cast<char>(byte));
                }
            }
        }
        output.push_back('"');
        return output;
    }

    std::string pair_payload_json(const Pair &pair)
    {
        validate_canonical_pair(pair);
        return "[{\"node\":" + json_string(pair.first.node) +
               ",\"reverse\":" + (pair.first.reverse ? "true" : "false") +
               "},{\"node\":" + json_string(pair.second.node) +
               ",\"reverse\":" + (pair.second.reverse ? "true" : "false") + "}]";
    }

    std::string pair_id(const Pair &pair)
    {
        return "bfpair:" + sha256_hex(pair_payload_json(pair));
    }

    std::string pair_universe_sha256(std::vector<Pair> pairs)
    {
        for (const auto &pair : pairs)
        {
            validate_canonical_pair(pair);
        }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        Sha256 digest;
        for (const auto &pair : pairs)
        {
            digest.update(pair_payload_json(pair));
            digest.update("\n");
        }
        return digest.finish_hex();
    }

    // Tells if a pair inside a clique counts as nontrivial.
    bool
    clique_pair_nontrivial(std::size_t endpoint_count, bool default_nontrivial,
                           const std::vector<std::pair<std::size_t, std::size_t>> &trivial_pairs,
                           std::size_t first, std::size_t second)
    {
        if (first >= endpoint_count || second >= endpoint_count || first == second)
        {
            throw std::invalid_argument("invalid clique pair position");
        }
        if (first > second)
            std::swap(first, second);
        if (!default_nontrivial)
            return false;
        for (const auto &exception : trivial_pairs)
        {
            if (exception.first >= endpoint_count || exception.second >= endpoint_count ||
                exception.first == exception.second)
            {
                throw std::invalid_argument("invalid trivial-pair exception");
            }
            const auto low = std::min(exception.first, exception.second);
            const auto high = std::max(exception.first, exception.second);
            if (low == first && high == second)
                return false;
        }
        return true;
    }

    bool explicit_pair_nontrivial(const Pair &boundaries, FactorKind kind,
                                  std::uint8_t topology_mask, std::uint8_t nontrivial_topology_mask)
    {
        validate_canonical_pair(boundaries);
        if (boundaries.first.node == boundaries.second.node)
        {
            throw std::invalid_argument("explicit pair has identical bare endpoints");
        }
        if (kind == FactorKind::RawSeparatorCandidate)
        {
            if (topology_mask != 0U || nontrivial_topology_mask != 0U)
            {
                throw std::logic_error("raw separator factor contract changed");
            }
            return true;
        }
        if (kind != FactorKind::NativeSnarl && kind != FactorKind::LegacyTopology)
        {
            throw std::invalid_argument("unknown factor kind");
        }
        if ((nontrivial_topology_mask & ~topology_mask) != 0U)
        {
            throw std::logic_error("nontrivial mask is outside topology mask");
        }
        return nontrivial_topology_mask != 0U;
    }

    // Checks the settings that say how haplotypes are matched.
    namespace
    {
        void require_identifier(std::string_view value, std::string_view label)
        {
            if (value.empty() || value.find_first_of("\t\r\n;") != std::string_view::npos)
            {
                throw std::invalid_argument(std::string(label) +
                                            " must be a nonempty single-line identifier");
            }
            (void)json_string(value);
        }
    }

    std::vector<std::string>
    canonical_required_haplotype_slots(const std::vector<std::string> &slots)
    {
        if (slots.empty())
        {
            throw std::invalid_argument("required_haplotype_slots must be explicitly nonempty");
        }
        auto result = slots;
        for (const auto &slot : result)
            require_identifier(slot, "haplotype slot");
        std::sort(result.begin(), result.end());
        if (std::adjacent_find(result.begin(), result.end()) != result.end())
        {
            throw std::invalid_argument("duplicate required haplotype slot");
        }
        return result;
    }

    void validate_mapping_policy(const MappingPolicy &policy)
    {
        require_identifier(policy.biological_release, "biological_release");
        require_identifier(policy.cohort_id, "cohort_id");
        (void)canonical_required_haplotype_slots(policy.required_haplotype_slots);
    }

    // Reads the table that links individuals to haplotypes, and checks that it is valid.
    namespace
    {

        constexpr std::string_view kHeader =
            "biological_release\tcohort_id\trecord_type\tpath_name\t"
            "individual_id\thaplotype_slot\tpath_role\texclusion_reason";

        std::vector<std::string> split_tsv(const std::string &line)
        {
            std::vector<std::string> fields;
            std::size_t begin = 0;
            while (true)
            {
                const std::size_t end = line.find('\t', begin);
                fields.push_back(
                    line.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
                if (end == std::string::npos)
                    break;
                begin = end + 1U;
            }
            return fields;
        }

        void require_scalar(std::string_view value, std::string_view label,
                            bool allow_empty = false)
        {
            if ((!allow_empty && value.empty()) ||
                value.find_first_of("\t\r\n") != std::string_view::npos)
            {
                throw std::invalid_argument(std::string(label) + " is invalid");
            }
        }

        MappingPathRole parse_role(const std::string &value, std::size_t line)
        {
            if (value == "cohort_haplotype")
            {
                return MappingPathRole::CohortHaplotype;
            }
            if (value == "fixed_reference")
            {
                return MappingPathRole::FixedReference;
            }
            if (value == "excluded_nonbiological")
            {
                return MappingPathRole::ExcludedNonbiological;
            }
            throw std::invalid_argument("mapping line " + std::to_string(line) +
                                        " has an invalid path_role");
        }

    }

    IndividualHaplotypeMapping
    IndividualHaplotypeMapping::read_tsv(const std::filesystem::path &path,
                                         const MappingPolicy &policy)
    {
        validate_mapping_policy(policy);
        const auto required_slots =
            canonical_required_haplotype_slots(policy.required_haplotype_slots);
        std::ifstream input(path, std::ios::binary);
        if (!input)
        {
            throw std::runtime_error("cannot open individual-haplotype mapping: " + path.string());
        }

        std::string line;
        if (!std::getline(input, line) || line != kHeader)
        {
            throw std::invalid_argument("individual-haplotype mapping header is not the exact "
                                        "8-column contract");
        }

        IndividualHaplotypeMapping result;
        result.policy_ = policy;
        result.policy_.required_haplotype_slots = required_slots;
        std::map<std::string, std::set<std::string>> cohort_slots;
        std::size_t line_number = 1;
        while (std::getline(input, line))
        {
            ++line_number;
            if (line.empty() || line.back() == '\r')
            {
                throw std::invalid_argument("mapping line " + std::to_string(line_number) +
                                            " is empty or uses CRLF");
            }
            const auto fields = split_tsv(line);
            if (fields.size() != 8U)
            {
                throw std::invalid_argument("mapping line " + std::to_string(line_number) +
                                            " does not contain exactly 8 columns");
            }
            for (std::size_t index = 0; index < fields.size(); ++index)
            {
                require_scalar(fields[index], "mapping field",
                               index == 4U || index == 5U || index == 7U);
            }
            if (fields[0] != policy.biological_release || fields[1] != policy.cohort_id)
            {
                throw std::invalid_argument("mapping release/cohort differs from explicit policy");
            }
            if (result.biological_release_.empty())
            {
                result.biological_release_ = fields[0];
                result.cohort_id_ = fields[1];
            }
            else if (result.biological_release_ != fields[0] || result.cohort_id_ != fields[1])
            {
                throw std::invalid_argument("mapping release/cohort is not uniform");
            }
            if (fields[2] != "P" && fields[2] != "W")
            {
                throw std::invalid_argument("mapping record_type must be P or W");
            }

            IndividualPathMappingRecord record;
            record.record_type = fields[2];
            record.path_name = fields[3];
            record.individual_id = fields[4];
            record.haplotype_slot = fields[5];
            record.path_role = parse_role(fields[6], line_number);
            record.exclusion_reason = fields[7];

            if (record.path_role == MappingPathRole::CohortHaplotype)
            {
                if (record.individual_id.empty() ||
                    !std::binary_search(required_slots.begin(), required_slots.end(),
                                        record.haplotype_slot) ||
                    !record.exclusion_reason.empty())
                {
                    throw std::invalid_argument("cohort_haplotype mapping row has invalid "
                                                "individual/slot/exclusion");
                }
                cohort_slots[record.individual_id].insert(record.haplotype_slot);
            }
            else
            {
                if (!record.individual_id.empty() || !record.haplotype_slot.empty())
                {
                    throw std::invalid_argument("noncohort mapping row must have empty "
                                                "individual_id and haplotype_slot");
                }
                if (record.path_role == MappingPathRole::FixedReference &&
                    !record.exclusion_reason.empty())
                {
                    throw std::invalid_argument("fixed_reference mapping row has an "
                                                "exclusion_reason");
                }
                if (record.path_role == MappingPathRole::ExcludedNonbiological &&
                    record.exclusion_reason.empty())
                {
                    throw std::invalid_argument("excluded_nonbiological mapping row lacks an "
                                                "exclusion_reason");
                }
            }

            if (!result.records_.emplace(record.path_name, std::move(record)).second)
            {
                throw std::invalid_argument("duplicate mapping path_name: " + fields[3]);
            }
        }
        if (!input.eof())
        {
            throw std::runtime_error("error while reading individual-haplotype mapping");
        }
        if (result.records_.empty())
        {
            throw std::invalid_argument("individual-haplotype mapping contains no rows");
        }
        for (const auto &individual : cohort_slots)
        {
            if (individual.second.size() != required_slots.size())
            {
                throw std::invalid_argument(
                    "cohort individual does not cover all explicitly required slots: " +
                    individual.first);
            }
        }
        return result;
    }

    CarrierProjection
    project_source_carriers(const IndividualHaplotypeMapping &mapping,
                            const std::vector<SourceCarrierKey> &source_carriers,
                            const std::vector<SourcePathCarrierBinding> &physical_paths)
    {
        std::map<SourceCarrierKey, std::size_t> carrier_ids;
        for (std::size_t index = 0; index < source_carriers.size(); ++index)
        {
            require_scalar(source_carriers[index].sample, "source carrier sample");
            require_scalar(source_carriers[index].haplotype, "source carrier haplotype");
            if (!carrier_ids.emplace(source_carriers[index], index).second)
            {
                throw std::invalid_argument("duplicate source carrier");
            }
        }

        struct State
        {
            std::optional<CohortCarrierKey> cohort;
            bool eligible_noncohort = false;
            bool has_physical_path = false;
        };
        std::vector<State> states(source_carriers.size());
        std::set<std::string> seen_paths;
        std::set<std::uint64_t> seen_ordinals;

        for (const auto &path : physical_paths)
        {
            require_scalar(path.path_name, "physical path_name");
            if ((path.record_type != "P" && path.record_type != "W") ||
                path.source_record_ordinal == 0 ||
                !seen_ordinals.insert(path.source_record_ordinal).second)
            {
                throw std::invalid_argument("invalid or duplicate physical P/W record identity");
            }
            if (!seen_paths.insert(path.path_name).second)
            {
                throw std::invalid_argument("duplicate physical path_name: " + path.path_name);
            }
            const auto authority = mapping.records().find(path.path_name);
            if (authority == mapping.records().end())
            {
                throw std::invalid_argument("physical path is not covered by mapping: " +
                                            path.path_name);
            }
            if (authority->second.record_type != path.record_type)
            {
                throw std::invalid_argument("mapping/physical record_type mismatch: " +
                                            path.path_name);
            }
            const auto carrier = carrier_ids.find(path.source_carrier);
            if (carrier == carrier_ids.end())
            {
                throw std::invalid_argument("physical path references an unknown source carrier: " +
                                            path.path_name);
            }
            State &state = states[carrier->second];
            state.has_physical_path = true;
            if (!path.eligible)
                continue;

            if (authority->second.path_role == MappingPathRole::CohortHaplotype)
            {
                CohortCarrierKey target{authority->second.individual_id,
                                        authority->second.haplotype_slot};
                if (state.eligible_noncohort ||
                    (state.cohort.has_value() && !(*state.cohort == target)))
                {
                    throw std::invalid_argument("eligible fragments of one source carrier have "
                                                "ambiguous cohort mappings");
                }
                state.cohort = std::move(target);
            }
            else
            {
                if (state.cohort.has_value())
                {
                    throw std::invalid_argument("one source carrier mixes eligible cohort and "
                                                "noncohort paths");
                }
                state.eligible_noncohort = true;
            }
        }

        if (seen_paths.size() != mapping.records().size())
        {
            for (const auto &authority : mapping.records())
            {
                if (seen_paths.count(authority.first) == 0U)
                {
                    throw std::invalid_argument("mapping path is absent from physical inventory: " +
                                                authority.first);
                }
            }
        }
        CarrierProjection result;
        result.source_carrier_to_cohort.resize(source_carriers.size());
        for (std::size_t index = 0; index < states.size(); ++index)
        {
            if (!states[index].has_physical_path)
            {
                throw std::invalid_argument("source carrier has no physical path fragments");
            }
            result.source_carrier_to_cohort[index] = std::move(states[index].cohort);
        }
        return result;
    }

    // Translates the haplotypes seen at each bubble end into haplotype groups, then compares
    // the two ends to tell isobubble, allobubble or unknown.
    CarrierSupportProjector::CarrierSupportProjector(
        const std::vector<SourceCarrierKey> &source_carriers, const CarrierProjection &projection)
    {
        if (source_carriers.size() != projection.source_carrier_to_cohort.size())
        {
            throw std::invalid_argument("source-carrier projection cardinality mismatch");
        }
        for (std::size_t index = 0; index < source_carriers.size(); ++index)
        {
            if (!source_to_cohort_
                     .emplace(source_carriers[index], projection.source_carrier_to_cohort[index])
                     .second)
            {
                throw std::invalid_argument("duplicate source carrier");
            }
        }
    }

    std::vector<CohortCarrierKey> CarrierSupportProjector::project(
        const std::vector<SourceCarrierKey> &endpoint_source_carriers) const
    {
        std::vector<CohortCarrierKey> result;
        for (const auto &carrier : endpoint_source_carriers)
        {
            const auto found = source_to_cohort_.find(carrier);
            if (found == source_to_cohort_.end())
            {
                throw std::invalid_argument(
                    "endpoint support references an unknown source carrier");
            }
            if (found->second)
                result.push_back(*found->second);
        }
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

    std::vector<CohortCarrierKey>
    project_endpoint_carriers(const std::vector<SourceCarrierKey> &endpoint_source_carriers,
                              const std::vector<SourceCarrierKey> &source_carriers,
                              const CarrierProjection &projection)
    {
        return CarrierSupportProjector(source_carriers, projection)
            .project(endpoint_source_carriers);
    }

    std::string classify_boundary_support(const std::vector<CohortCarrierKey> &first,
                                          const std::vector<CohortCarrierKey> &second)
    {
        for (const auto *values : {&first, &second})
        {
            if (!std::is_sorted(values->begin(), values->end()) ||
                std::adjacent_find(values->begin(), values->end()) != values->end())
            {
                throw std::invalid_argument("boundary carrier support is not a sorted unique set");
            }
        }
        if (first.empty() || second.empty())
            return "unknown";
        return first == second ? "isobubble" : "allobubble";
    }

    // Finds sequences in a GFA file by name using a mapped index, and gives reverse complements.
    namespace
    {

        using Stamp = GfaSequenceIndex::SourceStamp;

        Stamp stamp_from_stat(const struct stat &status)
        {
            if (status.st_size < 0)
            {
                throw std::runtime_error("GFA source has a negative size");
            }
            Stamp stamp;
            stamp.device = static_cast<std::uint64_t>(status.st_dev);
            stamp.inode = static_cast<std::uint64_t>(status.st_ino);
            stamp.size = static_cast<std::uint64_t>(status.st_size);
            stamp.mtime_seconds = static_cast<std::int64_t>(status.st_mtim.tv_sec);
            stamp.mtime_nanoseconds = static_cast<std::int64_t>(status.st_mtim.tv_nsec);
            stamp.ctime_seconds = static_cast<std::int64_t>(status.st_ctim.tv_sec);
            stamp.ctime_nanoseconds = static_cast<std::int64_t>(status.st_ctim.tv_nsec);
            return stamp;
        }

        bool same_stamp(const Stamp &left, const Stamp &right) noexcept
        {
            return left.device == right.device && left.inode == right.inode &&
                   left.size == right.size && left.mtime_seconds == right.mtime_seconds &&
                   left.mtime_nanoseconds == right.mtime_nanoseconds &&
                   left.ctime_seconds == right.ctime_seconds &&
                   left.ctime_nanoseconds == right.ctime_nanoseconds;
        }

        Stamp descriptor_stamp(int descriptor, std::string_view action)
        {
            struct stat status
            {
            };
            if (::fstat(descriptor, &status) != 0)
            {
                throw std::system_error(errno, std::generic_category(), std::string(action));
            }
            if (!S_ISREG(status.st_mode))
            {
                throw std::runtime_error("GFA source must be a regular file");
            }
            return stamp_from_stat(status);
        }

        void validate_required_name(std::string_view name)
        {
            if (name.empty() || name.find_first_of("\t\r\n") != std::string_view::npos)
            {
                throw std::invalid_argument(
                    "required GFA node names must be non-empty and single-line");
            }
        }

        const char *find_tab(const char *begin, const char *end) noexcept
        {
            return static_cast<const char *>(
                std::memchr(begin, '\t', static_cast<std::size_t>(end - begin)));
        }

        char upper_ascii(char value) noexcept
        {
            return value >= 'a' && value <= 'z' ? static_cast<char>(value - ('a' - 'A')) : value;
        }

        char complement_upper(char value) noexcept
        {
            switch (value)
            {
            case 'A':
                return 'T';
            case 'C':
                return 'G';
            case 'G':
                return 'C';
            case 'T':
                return 'A';
            default:
                return value;
            }
        }

    }

    GfaSequenceIndex::GfaSequenceIndex(int descriptor, std::filesystem::path path,
                                       SourceStamp stamp,
                                       std::unordered_map<std::string, GfaSequenceSlice> slices)
        : descriptor_(descriptor), path_(std::move(path)), stamp_(stamp), source_bytes_(stamp.size),
          slices_(std::move(slices))
    {
    }

    GfaSequenceIndex::~GfaSequenceIndex()
    {
        if (descriptor_ >= 0)
        {
            ::close(descriptor_);
        }
    }

    GfaSequenceIndex::GfaSequenceIndex(GfaSequenceIndex &&other) noexcept
        : descriptor_(std::exchange(other.descriptor_, -1)), path_(std::move(other.path_)),
          stamp_(other.stamp_), source_bytes_(other.source_bytes_),
          slices_(std::move(other.slices_))
    {
    }

    GfaSequenceIndex &GfaSequenceIndex::operator=(GfaSequenceIndex &&other) noexcept
    {
        if (this != &other)
        {
            if (descriptor_ >= 0)
            {
                ::close(descriptor_);
            }
            descriptor_ = std::exchange(other.descriptor_, -1);
            path_ = std::move(other.path_);
            stamp_ = other.stamp_;
            source_bytes_ = other.source_bytes_;
            slices_ = std::move(other.slices_);
        }
        return *this;
    }

    GfaSequenceIndex
    GfaSequenceIndex::build_required(const std::filesystem::path &gfa_path,
                                     const std::vector<std::string> &required_nodes)
    {
        if (required_nodes.empty())
        {
            throw std::invalid_argument("GFA sequence indexing requires at least one node");
        }
        std::unordered_set<std::string> required;
        required.reserve(required_nodes.size() * 2U);
        for (const auto &node : required_nodes)
        {
            validate_required_name(node);
            if (!required.insert(node).second)
            {
                throw std::invalid_argument("duplicate required GFA node: " + node);
            }
        }

        const int descriptor = ::open(gfa_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor < 0)
        {
            throw std::system_error(errno, std::generic_category(),
                                    "cannot open GFA source " + gfa_path.string());
        }

        try
        {
            const SourceStamp before = descriptor_stamp(descriptor, "cannot stat GFA source");
            if (before.size == 0)
            {
                throw std::runtime_error("GFA source is empty");
            }
            if (before.size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                throw std::runtime_error("GFA source cannot be mapped in this address space");
            }

            void *mapped = ::mmap(nullptr, static_cast<std::size_t>(before.size), PROT_READ,
                                  MAP_PRIVATE, descriptor, 0);
            if (mapped == MAP_FAILED)
            {
                throw std::system_error(errno, std::generic_category(), "cannot mmap GFA source");
            }

            std::unordered_map<std::string, GfaSequenceSlice> slices;
            slices.reserve(required.size() * 2U);
            try
            {
#ifdef MADV_SEQUENTIAL
                (void)::madvise(mapped, static_cast<std::size_t>(before.size), MADV_SEQUENTIAL);
#endif
                const char *base = static_cast<const char *>(mapped);
                const char *cursor = base;
                const char *end = base + before.size;
                while (cursor < end)
                {
                    const char *newline = static_cast<const char *>(
                        std::memchr(cursor, '\n', static_cast<std::size_t>(end - cursor)));
                    const char *line_end = newline == nullptr ? end : newline;
                    if (line_end > cursor && line_end[-1] == '\r')
                    {
                        --line_end;
                    }
                    if (line_end - cursor >= 2 && cursor[0] == 'S' && cursor[1] == '\t')
                    {
                        const char *name_begin = cursor + 2;
                        const char *name_end = find_tab(name_begin, line_end);
                        if (name_end == nullptr || name_end == name_begin)
                        {
                            throw std::runtime_error("malformed GFA S record: missing segment name "
                                                     "or sequence field");
                        }
                        const std::string name(name_begin, name_end);
                        if (required.count(name) != 0)
                        {
                            const char *sequence_begin = name_end + 1;
                            const char *sequence_end = find_tab(sequence_begin, line_end);
                            if (sequence_end == nullptr)
                            {
                                sequence_end = line_end;
                            }
                            if (sequence_begin == sequence_end)
                            {
                                throw std::runtime_error(
                                    "required GFA segment has an empty sequence "
                                    "field: " +
                                    name);
                            }
                            GfaSequenceSlice entry;
                            entry.byte_offset = static_cast<std::uint64_t>(sequence_begin - base);
                            entry.byte_length =
                                static_cast<std::uint64_t>(sequence_end - sequence_begin);
                            entry.sequence_present =
                                !(entry.byte_length == 1 && sequence_begin[0] == '*');
                            if (!slices.emplace(name, entry).second)
                            {
                                throw std::runtime_error("duplicate required GFA segment: " + name);
                            }
                        }
                    }
                    cursor = newline == nullptr ? end : newline + 1;
                }
            }
            catch (...)
            {
                ::munmap(mapped, static_cast<std::size_t>(before.size));
                throw;
            }
            if (::munmap(mapped, static_cast<std::size_t>(before.size)) != 0)
            {
                throw std::system_error(errno, std::generic_category(), "cannot unmap GFA source");
            }

            const SourceStamp after = descriptor_stamp(descriptor, "cannot restat GFA source");
            if (!same_stamp(before, after))
            {
                throw std::runtime_error("GFA source changed while indexing segment sequences");
            }
            for (const auto &node : required)
            {
                if (slices.count(node) == 0)
                {
                    throw std::runtime_error("required GFA segment is missing: " + node);
                }
            }
            return GfaSequenceIndex(descriptor, gfa_path, before, std::move(slices));
        }
        catch (...)
        {
            ::close(descriptor);
            throw;
        }
    }

    void GfaSequenceIndex::require_stable_source() const
    {
        if (descriptor_ < 0)
        {
            throw std::logic_error("GFA sequence index is moved-from");
        }
        const SourceStamp observed =
            descriptor_stamp(descriptor_, "cannot restat indexed GFA source");
        if (!same_stamp(stamp_, observed))
        {
            throw std::runtime_error("indexed GFA source changed after offset indexing");
        }
    }

    bool GfaSequenceIndex::contains(std::string_view node) const
    {
        return slices_.find(std::string(node)) != slices_.end();
    }

    const GfaSequenceSlice &GfaSequenceIndex::slice(std::string_view node) const
    {
        const auto found = slices_.find(std::string(node));
        if (found == slices_.end())
        {
            throw std::out_of_range("GFA sequence was not indexed for node: " + std::string(node));
        }
        return found->second;
    }

    bool GfaSequenceIndex::sequence_present(std::string_view node) const
    {
        return slice(node).sequence_present;
    }

    std::string GfaSequenceIndex::read_sequence(std::string_view node) const
    {
        const auto &entry = slice(node);
        if (!entry.sequence_present)
        {
            throw std::runtime_error("required GFA segment has no sequence: " + std::string(node));
        }
        if (entry.byte_length > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            throw std::runtime_error("GFA segment sequence is too large");
        }

        require_stable_source();
        std::string sequence(static_cast<std::size_t>(entry.byte_length), '\0');
        std::size_t consumed = 0;
        while (consumed < sequence.size())
        {
            const auto offset = entry.byte_offset + consumed;
            if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
            {
                throw std::runtime_error("GFA sequence offset is out of range");
            }
            const ssize_t count = ::pread(descriptor_, sequence.data() + consumed,
                                          sequence.size() - consumed, static_cast<off_t>(offset));
            if (count < 0)
            {
                if (errno == EINTR)
                {
                    continue;
                }
                throw std::system_error(errno, std::generic_category(),
                                        "cannot pread GFA segment sequence");
            }
            if (count == 0)
            {
                throw std::runtime_error("unexpected EOF while reading GFA segment sequence");
            }
            consumed += static_cast<std::size_t>(count);
        }
        require_stable_source();
        std::transform(sequence.begin(), sequence.end(), sequence.begin(), upper_ascii);
        return sequence;
    }

    std::string reverse_complement_upper(std::string_view sequence)
    {
        std::string output;
        output.reserve(sequence.size());
        for (auto iterator = sequence.rbegin(); iterator != sequence.rend(); ++iterator)
        {
            output.push_back(complement_upper(upper_ascii(*iterator)));
        }
        return output;
    }

    // Finds the haplotype walks that go through a pair of nodes and gives each walk an id.
    namespace
    {

        void validate_identifier(const std::string &value, const char *label)
        {
            if (value.empty() || value.find_first_of("\t\r\n;") != std::string::npos)
            {
                throw std::invalid_argument(
                    std::string(label) +
                    " must be non-empty and contain no tab, newline, or semicolon");
            }
        }

        std::string traversal_id(std::string_view canonical_pair_id, std::string_view haplotype_id,
                                 std::uint64_t path_index)
        {
            bfcore::Sha256 digest;
            // Fixed prefix for the hash. Changing it changes every traversal id
            digest.update("BF_HAPLOTYPE_TRAVERSAL_V1\0");
            digest.update(canonical_pair_id);
            digest.update("\0");
            digest.update(haplotype_id);
            digest.update("\0");
            digest.update(std::to_string(path_index));
            return "bftrav:" + digest.finish_hex();
        }

        Endpoint flip(Endpoint endpoint)
        {
            endpoint.reverse = !endpoint.reverse;
            return endpoint;
        }

        struct Hit
        {
            std::uint64_t step = 0;
            Endpoint endpoint;
        };

        bool valid_canonical(const Pair &pair, const Hit &first, const Hit &second)
        {
            return first.endpoint == pair.first && second.endpoint == flip(pair.second);
        }

        bool valid_reverse(const Pair &pair, const Hit &first, const Hit &second)
        {
            return first.endpoint == pair.second && second.endpoint == flip(pair.first);
        }

        std::string oriented_step_sequence(const GfaSequenceIndex &sequences,
                                           const std::string &node, bool reverse)
        {
            std::string value = sequences.read_sequence(node);
            if (reverse)
                return reverse_complement_upper(value);
            return value;
        }

        // LRU cache of oriented sequences for one enumeration, capped by bytes and entries
        // Segments that are too big are never cached
        class OrientedSequenceCache
        {
          public:
            explicit OrientedSequenceCache(std::size_t byte_limit = 16U * 1024U * 1024U,
                                           std::size_t entry_limit = 8192U,
                                           std::size_t segment_limit = 1024U * 1024U)
                : byte_limit_(byte_limit), entry_limit_(entry_limit), segment_limit_(segment_limit)
            {
            }

            void append(const GfaSequenceIndex &sequences, std::uint64_t node_id,
                        const std::string &node, bool reverse, std::string &allele)
            {
                const Key key{node_id, reverse};
                const auto found = entries_.find(key);
                if (found != entries_.end())
                {
                    // No check per cache hit. The whole bubble pair is checked against the source file
                    // before the visitor sees it
                    allele.append(found->second.sequence);
                    recency_.splice(recency_.end(), recency_, found->second.recency);
                    return;
                }
                std::string value = oriented_step_sequence(sequences, node, reverse);
                const std::size_t charge = value.capacity();
                if (entry_limit_ == 0 || charge >= byte_limit_ || value.size() > segment_limit_)
                {
                    allele.append(value);
                    return;
                }
                // count the trailing NUL too, so short strings are overcounted rather than undercounted
                const std::size_t bytes = charge + 1U;
                while (!entries_.empty() &&
                       (entries_.size() >= entry_limit_ || cached_bytes_ > byte_limit_ - bytes))
                {
                    const auto oldest = entries_.find(recency_.front());
                    cached_bytes_ -= oldest->second.sequence.capacity() + 1U;
                    entries_.erase(oldest);
                    recency_.pop_front();
                }
                recency_.push_back(key);
                auto inserted =
                    entries_.emplace(key, Entry{std::move(value), std::prev(recency_.end())});
                cached_bytes_ += inserted.first->second.sequence.capacity() + 1U;
                allele.append(inserted.first->second.sequence);
            }

            std::size_t cached_bytes() const noexcept { return cached_bytes_; }
            std::size_t size() const noexcept { return entries_.size(); }

          private:
            struct Key
            {
                std::uint64_t node;
                bool reverse;
                bool operator==(const Key &other) const noexcept
                {
                    return node == other.node && reverse == other.reverse;
                }
            };
            struct KeyHash
            {
                std::size_t operator()(const Key &key) const noexcept
                {
                    return std::hash<std::uint64_t>{}(key.node) ^
                           (key.reverse ? std::size_t{0x9e3779b9U} : 0U);
                }
            };
            struct Entry
            {
                std::string sequence;
                std::list<Key>::iterator recency;
            };
            std::size_t byte_limit_;
            std::size_t entry_limit_;
            std::size_t segment_limit_;
            std::size_t cached_bytes_ = 0;
            std::list<Key> recency_;
            std::unordered_map<Key, Entry, KeyHash> entries_;
        };

    }

    const char *traversal_status_name(TraversalStatus status) noexcept
    {
        switch (status)
        {
        case TraversalStatus::Complete:
            return "complete";
        case TraversalStatus::Incomplete:
            return "incomplete";
        case TraversalStatus::AmbiguousBoundaries:
            return "ambiguous_boundaries";
        case TraversalStatus::MissingSequence:
            return "missing_sequence";
        }
        return "incomplete";
    }

    void visit_pair_traversals(const std::vector<Pair> &pairs, const HaplotypeCorpusView &corpus,
                               const GfaSequenceIndex &sequences,
                               const PairTraversalVisitor &visitor,
                               const std::vector<TraversalBoundaryContext> &boundary_contexts)
    {
        if (!visitor || !corpus.step_at)
            throw std::invalid_argument("traversal visitor and step accessor are required");
        if (!boundary_contexts.empty() && boundary_contexts.size() != pairs.size())
            throw std::invalid_argument("traversal boundary context cardinality mismatch");
        if (corpus.paths.empty())
        {
            throw std::invalid_argument("haplotype traversal corpus contains no paths");
        }
        for (const auto &pair : pairs)
        {
            validate_canonical_pair(pair);
        }

        std::unordered_set<std::string> path_ids;
        path_ids.reserve(corpus.paths.size() * 2U);
        for (const auto &path : corpus.paths)
        {
            validate_identifier(path.haplotype_id, "haplotype_id");
            if (!path_ids.insert(path.haplotype_id).second)
            {
                throw std::invalid_argument("duplicate haplotype_id: " + path.haplotype_id);
            }
            if (path.step_begin > path.step_end || path.step_end > corpus.step_count)
            {
                throw std::invalid_argument("haplotype path has an invalid step range");
            }
        }
        for (std::uint64_t position = 0; position < corpus.step_count; ++position)
        {
            const auto step = corpus.step_at(position);
            if (step.node >= corpus.node_names.size())
            {
                throw std::invalid_argument("haplotype step references an unknown node");
            }
        }

        std::unordered_map<std::string, std::uint64_t> boundary_ids;
        for (const auto &pair : pairs)
        {
            boundary_ids.emplace(pair.first.node, std::numeric_limits<std::uint64_t>::max());
            boundary_ids.emplace(pair.second.node, std::numeric_limits<std::uint64_t>::max());
        }
        for (std::uint64_t node = 0; node < corpus.node_names.size(); ++node)
        {
            const auto found = boundary_ids.find(corpus.node_names[node]);
            if (found == boundary_ids.end())
            {
                continue;
            }
            if (found->second != std::numeric_limits<std::uint64_t>::max())
            {
                throw std::invalid_argument("haplotype corpus has duplicate boundary node name: " +
                                            found->first);
            }
            found->second = node;
        }
        for (const auto &item : boundary_ids)
        {
            if (item.second == std::numeric_limits<std::uint64_t>::max())
            {
                throw std::invalid_argument("haplotype corpus is missing boundary node: " +
                                            item.first);
            }
        }

        // For each path, how often it touches a bubble end, and its first two positions there.
        // Three or more hits is ambiguous
        struct BoundaryPath
        {
            std::size_t path;
            std::uint64_t first;
            std::uint64_t second;
            std::uint64_t count;
        };
        std::unordered_map<std::uint64_t, std::vector<BoundaryPath>> paths_by_boundary;
        paths_by_boundary.reserve(boundary_ids.size());
        for (const auto &item : boundary_ids)
            paths_by_boundary.emplace(item.second, std::vector<BoundaryPath>{});
        for (std::size_t path_index = 0; path_index < corpus.paths.size(); ++path_index)
        {
            const auto &path = corpus.paths[path_index];
            for (std::uint64_t position = path.step_begin; position < path.step_end; ++position)
            {
                const auto found = paths_by_boundary.find(corpus.step_at(position).node);
                if (found == paths_by_boundary.end())
                    continue;
                auto &entries = found->second;
                if (entries.empty() || entries.back().path != path_index)
                    entries.push_back({path_index, position, position, 1});
                else
                {
                    auto &entry = entries.back();
                    if (entry.count == 1)
                        entry.second = position;
                    ++entry.count;
                }
            }
        }

        OrientedSequenceCache sequence_cache;
        sequences.validate_source();
        for (std::size_t pair_index = 0; pair_index < pairs.size(); ++pair_index)
        {
            const auto &pair = pairs[pair_index];
            const auto boundary_context = boundary_contexts.empty() ? TraversalBoundaryContext{}
                                                                    : boundary_contexts[pair_index];
            PairTraversals result;
            result.boundaries = pair;
            const auto canonical_pair_id = pair_id(pair);

            const std::uint64_t first_node = boundary_ids.at(pair.first.node);
            const std::uint64_t second_node = boundary_ids.at(pair.second.node);
            const auto &first_paths = paths_by_boundary.at(first_node);
            const auto &second_paths = paths_by_boundary.at(second_node);
            std::size_t left = 0, right = 0;
            // lists are in path order, so merge without sorting. If s == t, count its steps once
            const bool same_node = first_node == second_node;
            while (left < first_paths.size() || (!same_node && right < second_paths.size()))
            {
                const auto missing = std::numeric_limits<std::size_t>::max();
                const auto lp = left < first_paths.size() ? first_paths[left].path : missing;
                const auto rp =
                    !same_node && right < second_paths.size() ? second_paths[right].path : missing;
                const auto path_index = std::min(lp, rp);
                const BoundaryPath *a = lp == path_index ? &first_paths[left++] : nullptr;
                const BoundaryPath *b = rp == path_index ? &second_paths[right++] : nullptr;
                ++result.haplotype_path_count;
                const auto &path = corpus.paths[path_index];
                TraversalRecord record;
                record.traversal_id =
                    traversal_id(canonical_pair_id, path.haplotype_id, path_index);
                record.haplotype_id = path.haplotype_id;
                const auto hit_count = (a ? a->count : 0) + (b ? b->count : 0);
                if (hit_count != 2)
                {
                    record.status = hit_count < 2 ? TraversalStatus::Incomplete
                                                  : TraversalStatus::AmbiguousBoundaries;
                    record.reason = hit_count < 2 ? "only_one_boundary_present"
                                                  : "boundary_occurrence_count_not_two";
                    result.traversals.push_back(std::move(record));
                    continue;
                }
                std::uint64_t positions[2];
                if (a && b)
                {
                    positions[0] = a->first;
                    positions[1] = b->first;
                }
                else
                {
                    const auto *entry = a ? a : b;
                    positions[0] = entry->first;
                    positions[1] = entry->second;
                }
                if (positions[1] < positions[0])
                    std::swap(positions[0], positions[1]);
                const auto hit_at = [&](std::uint64_t position)
                {
                    const auto step = corpus.step_at(position);
                    return Hit{position, {corpus.node_names[step.node], step.reverse}};
                };
                const Hit hits[] = {hit_at(positions[0]), hit_at(positions[1])};

                bool canonical = valid_canonical(pair, hits[0], hits[1]);
                bool reverse = valid_reverse(pair, hits[0], hits[1]);
                using Kind = TraversalBoundaryContext::Kind;
                if (boundary_context.kind == Kind::UnorientedNodes)
                {
                    canonical = hits[0].endpoint.node == pair.first.node &&
                                hits[1].endpoint.node == pair.second.node;
                    reverse = hits[0].endpoint.node == pair.second.node &&
                              hits[1].endpoint.node == pair.first.node;
                }
                else if (boundary_context.kind == Kind::DirectedWalkStates)
                {
                    const auto &source =
                        boundary_context.walk_source_is_first ? pair.first : pair.second;
                    const auto &sink =
                        boundary_context.walk_source_is_first ? pair.second : pair.first;
                    const bool allowed =
                        (hits[0].endpoint == source && hits[1].endpoint == sink) ||
                        (hits[0].endpoint == flip(sink) && hits[1].endpoint == flip(source));
                    canonical = allowed && hits[0].endpoint.node == pair.first.node;
                    reverse = allowed && hits[0].endpoint.node == pair.second.node;
                }
                if (!canonical && !reverse)
                {
                    record.status = TraversalStatus::AmbiguousBoundaries;
                    record.reason = "oriented_boundary_order_mismatch";
                    result.traversals.push_back(std::move(record));
                    continue;
                }

                bool missing_sequence = false;
                std::string allele;
                for (std::uint64_t position = hits[0].step + 1U; position < hits[1].step;
                     ++position)
                {
                    const auto step = corpus.step_at(position);
                    const std::string &node = corpus.node_names[step.node];
                    if (!sequences.contains(node) || !sequences.sequence_present(node))
                    {
                        missing_sequence = true;
                        break;
                    }
                    sequence_cache.append(sequences, step.node, node, step.reverse, allele);
                }
                if (missing_sequence)
                {
                    record.status = TraversalStatus::MissingSequence;
                    record.reason = "gfa_segment_sequence_missing";
                    result.traversals.push_back(std::move(record));
                    continue;
                }

                record.status = TraversalStatus::Complete;
                record.sequence = std::move(allele);
                record.orientation = canonical ? "canonical" : "reverse_complement";
                result.traversals.push_back(std::move(record));
            }
            // check the whole result, cache hits too, before handing it out
            sequences.validate_source();
            visitor(std::move(result));
            // check again that the visitor did not change the source
            sequences.validate_source();
        }
    }

    std::vector<PairTraversals>
    enumerate_pair_traversals(const std::vector<Pair> &pairs, const HaplotypeCorpus &corpus,
                              const GfaSequenceIndex &sequences,
                              const std::vector<TraversalBoundaryContext> &boundary_contexts)
    {
        const HaplotypeCorpusView view{corpus.node_names, corpus.paths, corpus.steps.size(),
                                       [&](std::uint64_t position)
                                       { return corpus.steps.at(position); }};
        std::vector<PairTraversals> output;
        output.reserve(pairs.size());
        visit_pair_traversals(
            pairs, view, sequences,
            [&](PairTraversals &&pair) { output.push_back(std::move(pair)); }, boundary_contexts);
        return output;
    }

    // Collects the graph parts that make up a region, and puts regions in a tree by containment.
    namespace
    {

        std::atomic<NativeRegionObserver> observer_{nullptr};

        void sort_unique(std::vector<std::string> &values)
        {
            values.erase(std::remove(values.begin(), values.end(), std::string{}), values.end());
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()), values.end());
        }

        std::vector<std::string> sorted_unique_copy(const std::vector<std::string> &values)
        {
            auto result = values;
            sort_unique(result);
            return result;
        }

        bool supported_branch(std::string_view branch)
        {
            return branch == "CUT" || branch == "S" || branch == "P" || branch == "RR" ||
                   branch == "E" || branch == "BOUNDARY";
        }

        bool proper_subset(const std::vector<std::string> &smaller,
                           const std::vector<std::string> &larger)
        {
            return smaller.size() < larger.size() &&
                   std::includes(larger.begin(), larger.end(), smaller.begin(), smaller.end());
        }

        void add_code(RegionProvenanceRecord &record, std::string code)
        {
            record.technical_exclusion_codes.push_back(std::move(code));
            sort_unique(record.technical_exclusion_codes);
        }

    }

    void set_native_region_observer(NativeRegionObserver observer) noexcept
    {
        observer_.store(observer, std::memory_order_release);
    }

    bool native_region_observer_enabled() noexcept
    {
        return observer_.load(std::memory_order_acquire) != nullptr;
    }

    RegionAtomEvidence normalize_region_evidence(RegionAtomEvidence evidence)
    {
        const bool had_empty =
            std::find(evidence.stable_atom_ids.begin(), evidence.stable_atom_ids.end(),
                      std::string{}) != evidence.stable_atom_ids.end();
        sort_unique(evidence.stable_atom_ids);
        sort_unique(evidence.technical_exclusion_codes);

        if (!supported_branch(evidence.branch))
        {
            evidence.complete_region_atoms = false;
            evidence.technical_exclusion_codes.push_back("unsupported_region_provenance_branch");
        }
        if (had_empty)
        {
            evidence.complete_region_atoms = false;
            evidence.technical_exclusion_codes.push_back("empty_region_atom_id");
        }
        if (evidence.complete_region_atoms && evidence.stable_atom_ids.empty())
        {
            evidence.complete_region_atoms = false;
            evidence.technical_exclusion_codes.push_back("empty_complete_region_atom_set");
        }
        if (!evidence.complete_region_atoms && evidence.technical_exclusion_codes.empty())
        {
            evidence.technical_exclusion_codes.push_back("unproven_complete_region_atoms");
        }
        sort_unique(evidence.technical_exclusion_codes);
        return evidence;
    }

    void notify_native_region(std::string_view tag, std::string_view first_node, bool first_reverse,
                              std::string_view second_node, bool second_reverse,
                              const RegionAtomEvidence &evidence)
    {
        const NativeRegionObserver observer = observer_.load(std::memory_order_acquire);
        if (!observer)
            return;
        const RegionAtomEvidence normalized = normalize_region_evidence(evidence);
        observer(tag, first_node, first_reverse, second_node, second_reverse, normalized);
    }

    std::string stable_graph_edge_atom(std::uint64_t edge_id)
    {
        return "graph-edge:" + std::to_string(edge_id);
    }

    RegionAtomEvidence complete_region_evidence(std::string branch,
                                                std::vector<std::string> stable_atom_ids)
    {
        return normalize_region_evidence({std::move(branch), std::move(stable_atom_ids), {}, true});
    }

    RegionAtomEvidence incomplete_region_evidence(std::string branch,
                                                  std::vector<std::string> partial_atom_ids,
                                                  std::string technical_exclusion_code)
    {
        std::vector<std::string> codes;
        if (!technical_exclusion_code.empty())
            codes.push_back(std::move(technical_exclusion_code));
        return normalize_region_evidence(
            {std::move(branch), std::move(partial_atom_ids), std::move(codes), false});
    }

    std::vector<std::string> atom_union(const std::vector<std::string> &first,
                                        const std::vector<std::string> &second)
    {
        const auto a = sorted_unique_copy(first);
        const auto b = sorted_unique_copy(second);
        std::vector<std::string> output;
        output.reserve(a.size() + b.size());
        std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(output));
        return output;
    }

    std::vector<std::string> atom_difference(const std::vector<std::string> &universe,
                                             const std::vector<std::string> &removed)
    {
        const auto a = sorted_unique_copy(universe);
        const auto b = sorted_unique_copy(removed);
        std::vector<std::string> output;
        output.reserve(a.size());
        std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(output));
        return output;
    }

    // Finds the region between two boundary nodes.
    // It uses the sides that face inward, not the walk direction
    ClosedRegionIndex::ClosedRegionIndex(std::uint32_t nodes, std::vector<RegionSourceEdge> edges)
        : edges_(std::move(edges)), offsets_(std::size_t(nodes) + 1u, 0), seen_(nodes, 0)
    {
        std::vector<std::uint64_t> identities;
        identities.reserve(edges_.size());
        for (const auto &e : edges_)
        {
            if (e.source >= nodes || e.target >= nodes)
                throw std::invalid_argument("invalid source region graph");
            identities.push_back(e.id);
            ++offsets_[e.source + 1u];
            ++offsets_[e.target + 1u];
        }
        std::sort(identities.begin(), identities.end());
        if (std::adjacent_find(identities.begin(), identities.end()) != identities.end())
            throw std::invalid_argument("duplicate source region edge identity");
        for (std::size_t n = 1; n < offsets_.size(); ++n)
            offsets_[n] += offsets_[n - 1];
        incidences_.resize(offsets_.back());
        auto cursor = offsets_;
        for (std::size_t i = 0; i < edges_.size(); ++i)
        {
            incidences_[cursor[edges_[i].source]++] = i;
            incidences_[cursor[edges_[i].target]++] = i;
        }
    }

    RegionAtomEvidence ClosedRegionIndex::resolve(std::uint32_t a, bool ar, std::uint32_t b,
                                                  bool br)
    {
        const auto absent = [](const char *why)
        { return incomplete_region_evidence("BOUNDARY", {}, why); };
        if (a >= seen_.size() || b >= seen_.size() || a == b)
            return absent("invalid_or_collapsed_region_boundaries");
        generation_ += 16u;
        if (generation_ == 0)
        {
            std::fill(seen_.begin(), seen_.end(), 0);
            generation_ = 16u;
        }
        std::vector<std::uint32_t> work;
        std::vector<std::uint64_t> edge_ids;
        bool reached_b = false, leak = false;
        const auto visit_edge = [&](std::size_t i)
        {
            const auto &e = edges_[i];
            // Check both ends, boundary self loops too
            for (auto endpoint :
                 {std::pair{e.source, e.source_reverse}, std::pair{e.target, e.target_reverse}})
            {
                if (endpoint.first == a && endpoint.second != ar)
                    leak = true;
                if (endpoint.first == b && endpoint.second != br)
                    leak = true;
            }
            if (leak)
                return;
            edge_ids.push_back(e.id);
            for (auto node : {e.source, e.target})
            {
                if (node == b)
                    reached_b = true;
                if (node != a && node != b && seen_[node] != generation_)
                {
                    seen_[node] = generation_;
                    work.push_back(node);
                }
            }
        };
        const auto seed = [&](std::uint32_t node, bool side)
        {
            for (std::size_t j = offsets_[node]; j < offsets_[node + 1u] && !leak; ++j)
            {
                const auto &e = edges_[incidences_[j]];
                if ((e.source == node && e.source_reverse == side) ||
                    (e.target == node && e.target_reverse == side))
                    visit_edge(incidences_[j]);
            }
        };
        const auto drain = [&]
        {
            while (!work.empty() && !leak)
            {
                const auto node = work.back();
                work.pop_back();
                for (std::size_t j = offsets_[node]; j < offsets_[node + 1u] && !leak; ++j)
                    visit_edge(incidences_[j]);
            }
        };
        seed(a, ar);
        drain();
        if (leak)
            return absent("region_reaches_opposite_boundary_side");
        if (!reached_b)
            return absent("region_boundaries_disconnected");
        // Also keep branches hanging only on the second boundary, because they are part of the region
        seed(b, br);
        drain();
        if (leak)
            return absent("region_reaches_opposite_boundary_side");
        std::sort(edge_ids.begin(), edge_ids.end());
        edge_ids.erase(std::unique(edge_ids.begin(), edge_ids.end()), edge_ids.end());
        std::vector<std::string> atoms;
        atoms.reserve(edge_ids.size());
        for (const auto id : edge_ids)
            atoms.push_back(stable_graph_edge_atom(id));
        return complete_region_evidence("BOUNDARY", std::move(atoms));
    }

    RegionAtomEvidence ClosedRegionIndex::resolve_unoriented(std::uint32_t a, std::uint32_t b)
    {
        const auto absent = [] {
            return incomplete_region_evidence("BOUNDARY", {},
                                              "unoriented_region_has_no_closed_expansion");
        };
        if (a >= seen_.size() || b >= seen_.size() || a == b)
            return absent();
        // Run the four side choices at once. Bit q is resolve(a, q/2, b, q%2)
        // The low four bits of each seen_ entry say which queries already reached that node
        generation_ += 16u;
        if (generation_ == 0)
        {
            std::fill(seen_.begin(), seen_.end(), 0);
            generation_ = 16u;
        }
        std::uint8_t active = 15u, reached_b = 0u;
        std::array<std::vector<std::uint64_t>, 4> edge_ids;
        struct Pending
        {
            std::uint32_t node;
            std::uint8_t queries;
        };
        std::vector<Pending> work;
        const auto visit = [&](std::size_t index, std::uint8_t queries)
        {
            queries &= active;
            if (!queries)
                return;
            const auto &e = edges_[index];
            std::uint8_t compatible = 15u;
            for (auto endpoint :
                 {std::pair{e.source, e.source_reverse}, std::pair{e.target, e.target_reverse}})
            {
                if (endpoint.first == a)
                    compatible &= endpoint.second ? 12u : 3u;
                if (endpoint.first == b)
                    compatible &= endpoint.second ? 10u : 5u;
            }
            // A wrong side boundary only stops the queries that reached this edge
            active &= static_cast<std::uint8_t>(~(queries & ~compatible));
            queries &= active;
            if (!queries)
                return;
            for (unsigned q = 0; q != 4; ++q)
                if (queries & (1u << q))
                    edge_ids[q].push_back(e.id);
            for (auto node : {e.source, e.target})
            {
                if (node == b)
                    reached_b |= queries;
                if (node == a || node == b)
                    continue;
                if ((seen_[node] & ~std::uint64_t{15}) != generation_)
                    seen_[node] = generation_;
                const auto fresh = static_cast<std::uint8_t>(queries & ~seen_[node]);
                if (fresh)
                {
                    seen_[node] |= fresh;
                    work.push_back({node, fresh});
                }
            }
        };
        const auto seed = [&](std::uint32_t node)
        {
            for (std::size_t j = offsets_[node]; j < offsets_[node + 1u] && active; ++j)
            {
                const auto index = incidences_[j];
                const auto &e = edges_[index];
                std::uint8_t queries = 0u;
                for (auto endpoint :
                     {std::pair{e.source, e.source_reverse}, std::pair{e.target, e.target_reverse}})
                    if (endpoint.first == node)
                        queries |=
                            node == a ? (endpoint.second ? 12u : 3u) : (endpoint.second ? 10u : 5u);
                visit(index, queries);
            }
        };
        const auto drain = [&]
        {
            while (!work.empty() && active)
            {
                const auto pending = work.back();
                work.pop_back();
                if (!(pending.queries & active))
                    continue;
                for (std::size_t j = offsets_[pending.node]; j < offsets_[pending.node + 1u]; ++j)
                    visit(incidences_[j], pending.queries);
            }
        };
        seed(a);
        drain();
        active &= reached_b;
        if (!active)
            return absent();
        seed(b);
        drain(); // also keep branches hanging only on b
        const std::vector<std::uint64_t> *unique = nullptr;
        for (unsigned q = 0; q != 4; ++q)
            if (active & (1u << q))
            {
                auto &ids = edge_ids[q];
                std::sort(ids.begin(), ids.end());
                ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                if (ids.empty())
                    continue;
                if (unique && *unique != ids)
                    return incomplete_region_evidence(
                        "BOUNDARY", {}, "unoriented_region_has_multiple_closed_expansions");
                unique = &ids;
            }
        if (!unique)
            return absent();
        std::vector<std::string> atoms;
        atoms.reserve(unique->size());
        for (const auto id : *unique)
            atoms.push_back(stable_graph_edge_atom(id));
        return complete_region_evidence("BOUNDARY", std::move(atoms));
    }

    void assign_minimal_containment_hierarchy(std::vector<RegionProvenanceRecord> &records)
    {
        // Record ids do not change here, so the map can use string_view
        std::unordered_map<std::string_view, std::size_t> by_id;
        by_id.reserve(records.size());
        for (std::size_t i = 0; i < records.size(); ++i)
        {
            auto &record = records[i];
            if (record.source_region_id.empty())
                throw std::invalid_argument("empty source_region_id");
            if (!by_id.emplace(record.source_region_id, i).second)
                throw std::invalid_argument("duplicate source_region_id");
            const bool had_empty =
                std::find(record.stable_atom_ids.begin(), record.stable_atom_ids.end(),
                          std::string{}) != record.stable_atom_ids.end();
            sort_unique(record.stable_atom_ids);
            sort_unique(record.technical_exclusion_codes);
            record.parent_region_ids.clear();
            record.depth.reset();
            record.complete_hierarchy = false;
            if (had_empty)
            {
                record.complete_region_atoms = false;
                add_code(record, "empty_region_atom_id");
            }
            if (record.complete_region_atoms && record.stable_atom_ids.empty())
            {
                record.complete_region_atoms = false;
                add_code(record, "empty_complete_region_atom_set");
            }
            if (!record.complete_region_atoms)
                add_code(record, "incomplete_region_atoms");
        }

        std::vector<std::size_t> eligible;
        for (std::size_t i = 0; i < records.size(); ++i)
            if (records[i].complete_region_atoms)
                eligible.push_back(i);

        // A region is a set of atoms. Sort by size, then search only regions that hold the child's rarest atom
        std::sort(eligible.begin(), eligible.end(),
                  [&](std::size_t a, std::size_t b) {
                      return records[a].stable_atom_ids.size() < records[b].stable_atom_ids.size();
                  });
        // Store all lists in one flat array with offsets, not one vector per atom
        {
            std::unordered_map<std::string_view, std::size_t> atom_slots;
            std::vector<std::size_t> offsets{0};
            for (const auto index : eligible)
                for (const auto &atom : records[index].stable_atom_ids)
                {
                    const auto slot = atom_slots.emplace(atom, atom_slots.size());
                    if (slot.second)
                        offsets.push_back(0);
                    ++offsets[slot.first->second + 1u];
                }
            for (std::size_t slot = 1; slot < offsets.size(); ++slot)
                offsets[slot] += offsets[slot - 1u];
            std::vector<std::size_t> postings(offsets.back());
            // Use bitsets for subset checks if small (<= 2 bytes per entry), else compare strings
            const std::size_t words_per_record =
                atom_slots.size() / 64u + (atom_slots.size() % 64u != 0u);
            std::vector<std::uint64_t> atom_bits;
            const bool use_atom_bits =
                words_per_record != 0u &&
                records.size() <= (postings.size() / 4u) / words_per_record &&
                records.size() <= atom_bits.max_size() / words_per_record;
            if (use_atom_bits)
                atom_bits.resize(records.size() * words_per_record, 0u);
            {
                auto cursor = offsets;
                for (const auto index : eligible)
                    for (const auto &atom : records[index].stable_atom_ids)
                    {
                        const auto slot = atom_slots.at(atom);
                        postings[cursor[slot]++] = index;
                        if (use_atom_bits)
                            atom_bits[index * words_per_record + slot / 64u] |= std::uint64_t{1}
                                                                                << (slot % 64u);
                    }
            }
            const auto is_proper_subset = [&](std::size_t smaller, std::size_t larger)
            {
                const auto &a = records[smaller].stable_atom_ids;
                const auto &b = records[larger].stable_atom_ids;
                if (!use_atom_bits)
                    return proper_subset(a, b);
                // Same size can't be a proper subset, but the bits alone would allow it
                if (a.size() >= b.size())
                    return false;
                const auto *a_bits = atom_bits.data() + smaller * words_per_record;
                const auto *b_bits = atom_bits.data() + larger * words_per_record;
                for (std::size_t word = 0; word < words_per_record; ++word)
                    if ((a_bits[word] & ~b_bits[word]) != 0u)
                        return false;
                return true;
            };

            std::vector<std::size_t> minimal_parents;
            for (const auto child : eligible)
            {
                const auto &atoms = records[child].stable_atom_ids;
                std::size_t selected_slot = 0, candidate_count = postings.size() + 1u;
                for (const auto &atom : atoms)
                {
                    const auto slot = atom_slots.at(atom);
                    const auto count = offsets[slot + 1u] - offsets[slot];
                    if (count < candidate_count)
                    {
                        selected_slot = slot;
                        candidate_count = count;
                    }
                }
                minimal_parents.clear();
                // Candidates come by size, so a non minimal one contains a parent already found
                for (auto position = offsets[selected_slot]; position < offsets[selected_slot + 1u];
                     ++position)
                {
                    const auto candidate = postings[position];
                    if (!is_proper_subset(child, candidate))
                        continue;
                    const bool nonminimal = std::any_of(
                        minimal_parents.begin(), minimal_parents.end(),
                        [&](std::size_t parent) { return is_proper_subset(parent, candidate); });
                    if (!nonminimal)
                    {
                        minimal_parents.push_back(candidate);
                        records[child].parent_region_ids.push_back(
                            records[candidate].source_region_id);
                    }
                }
                sort_unique(records[child].parent_region_ids);
            }
        } // free the atom lists and bits before depths

        std::sort(eligible.begin(), eligible.end(),
                  [&](std::size_t first, std::size_t second)
                  {
                      const auto first_size = records[first].stable_atom_ids.size();
                      const auto second_size = records[second].stable_atom_ids.size();
                      if (first_size != second_size)
                          return first_size > second_size;
                      return records[first].source_region_id < records[second].source_region_id;
                  });

        for (const std::size_t index : eligible)
        {
            auto &record = records[index];
            std::uint64_t depth = 0;
            for (const auto &parent_id : record.parent_region_ids)
            {
                const auto found = by_id.find(parent_id);
                if (found == by_id.end() || !records[found->second].depth.has_value())
                    throw std::logic_error("containment parent depth was not assigned");
                depth = std::max(depth, *records[found->second].depth + 1u);
            }
            record.depth = depth;
            record.complete_hierarchy = true;
        }
    }

}

// Reads P and W paths from a GFA file and checks that they follow the S/L graph
namespace bubblefinder::stats::provenance::source
{
    using NameId = std::uint32_t;
    namespace
    {

        namespace radix_detail
        {
            template <unsigned Passes, class Value, class ByteOf>
            void stable_lsd_radix_sort(std::vector<Value> &values, const ByteOf &byte_of)
            {
                if (values.size() < 2u)
                    return;
                std::vector<Value> scratch(values.size());
                std::array<std::size_t, 256u> counts{}, offsets{};
                for (unsigned pass = 0u; pass < Passes; ++pass)
                {
                    counts.fill(0u);
                    for (const Value &value : values)
                        ++counts[byte_of(value, pass)];
                    std::size_t next = 0u;
                    for (std::size_t byte = 0u; byte < 256u; ++byte)
                    {
                        offsets[byte] = next;
                        next += counts[byte];
                    }
                    for (const Value &value : values)
                        scratch[offsets[byte_of(value, pass)]++] = value;
                    values.swap(scratch);
                }
            }
        }

        using Fields = std::vector<std::string_view>;

        struct SegmentRecord
        {
            NameId name_id = 0;
            std::size_t line = 0;
        };

        struct LinkRecord
        {
            NameId from_id = 0;
            NameId to_id = 0;
            bool from_reverse = false;
            bool to_reverse = false;
            bool zero_overlap = false;
        };

        struct GfaTopology
        {
            std::vector<SegmentRecord> segments;
            std::vector<LinkRecord> links;
        };

        struct IdEndpoint
        {
            NameId name_id = 0;
            bool reverse = false;
        };

        struct ParsedSteps
        {
            std::vector<IdEndpoint> endpoints;
            // P steps have separators and W steps have none
            std::vector<char> separators;
        };

        struct ParsedPathRecord
        {
            Path path;
            ParsedSteps p_steps;
            std::size_t transition_begin = 0;
            bool is_w = false;
            std::size_t line = 0;
        };

        struct ParsedGfaInput
        {
            std::vector<ParsedPathRecord> records;
            GfaTopology topology;
            gfa_detail::NameMap names;
            std::uint64_t next_name = 0;

            ParsedGfaInput() { names.init(1u << 14u); }

            NameId intern(std::string_view name)
            {
                if (name.size() > std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::length_error("GFA segment name exceeds uint32 length");
                }
                const gfa_detail::StringView view{name.data(),
                                                  static_cast<std::uint32_t>(name.size())};
                if (next_name > std::numeric_limits<NameId>::max())
                {
                    const std::uint32_t existing = names.find(view);
                    if (existing != std::numeric_limits<std::uint32_t>::max())
                    {
                        return static_cast<NameId>(existing);
                    }
                    throw std::length_error("too many distinct GFA segment names");
                }
                const auto entry = names.get_or_insert(view, static_cast<NameId>(next_name));
                if (entry.inserted)
                    ++next_name;
                return entry.id;
            }
        };

        using TransitionCode = std::uint64_t;

        struct IndexedTransition
        {
            TransitionCode code = 0;
            std::size_t original_index = 0;
        };
        static_assert(sizeof(IndexedTransition) == 16u,
                      "compact transition request must remain 16 bytes");
        using TransitionBuckets = std::array<std::vector<TransitionCode>, 8u>;
        using RequestBuckets = std::array<std::vector<IndexedTransition>, 8u>;

        [[noreturn]] void fail(const std::string &source, std::size_t line,
                               const std::string &message)
        {
            std::ostringstream out;
            out << source << ':' << line << ": " << message;
            throw GfaPathParseError(out.str());
        }

        std::uint8_t transition_bucket(bool from_reverse, bool to_reverse, bool zero_only) noexcept
        {
            return static_cast<std::uint8_t>(zero_only ? 4u : 0u) |
                   static_cast<std::uint8_t>(from_reverse ? 1u : 0u) |
                   static_cast<std::uint8_t>(to_reverse ? 2u : 0u);
        }

        TransitionCode transition_code(NameId from, NameId to) noexcept
        {
            return (static_cast<std::uint64_t>(from) << 32u) | static_cast<std::uint64_t>(to);
        }

        template <class Value, class KeyOf>
        void radix_sort_transitions(std::vector<Value> &values, const KeyOf &key_of)
        {
            radix_detail::stable_lsd_radix_sort<8u>(
                values, [&key_of](const Value &value, unsigned pass)
                { return static_cast<std::uint8_t>(key_of(value) >> (pass * 8u)); });
        }

        template <char Delimiter> Fields split_fields(std::string_view line)
        {
            Fields result;
            std::size_t begin = 0;
            while (true)
            {
                const std::size_t end = line.find(Delimiter, begin);
                result.push_back(line.substr(
                    begin, end == std::string_view::npos ? std::string_view::npos : end - begin));
                if (end == std::string_view::npos)
                    break;
                begin = end + 1;
            }
            return result;
        }

        bool is_ascii_horizontal_space(char value) noexcept
        {
            return value == ' ' || value == '\t';
        }

        bool is_ascii_control(char value) noexcept
        {
            const unsigned char byte = static_cast<unsigned char>(value);
            return byte < 0x20u || byte == 0x7fu;
        }

        bool valid_segment_name(std::string_view value) noexcept
        {
            if (value.empty())
                return false;
            for (const char character : value)
            {
                if (is_ascii_horizontal_space(character) || is_ascii_control(character))
                {
                    return false;
                }
            }
            return true;
        }

        bool looks_like_relaxed_endpoint_field(std::string_view value) noexcept
        {
            if (value.size() < 3 || (value.back() != '+' && value.back() != '-'))
                return false;
            std::size_t name_length = value.size() - 1;
            while (name_length != 0 && is_ascii_horizontal_space(value[name_length - 1]))
            {
                --name_length;
            }
            if (name_length == value.size() - 1 || name_length == 0)
                return false;
            for (std::size_t i = 0; i < name_length; ++i)
            {
                if (is_ascii_horizontal_space(value[i]) || is_ascii_control(value[i]))
                    return false;
            }
            return true;
        }

        Fields split_link_fields(std::string_view line, const std::string &source,
                                 std::size_t line_number)
        {
            // Fast path for the usual tab separated line
            Fields tab_fields = split_fields<'\t'>(line);
            const auto invalid_orientation = [](std::string_view value)
            { return value.size() != 1 || (value[0] != '+' && value[0] != '-'); };
            const bool needs_relaxed_split =
                tab_fields.size() >= 5 &&
                (invalid_orientation(tab_fields[2]) || invalid_orientation(tab_fields[4])) &&
                (looks_like_relaxed_endpoint_field(tab_fields[1]) ||
                 looks_like_relaxed_endpoint_field(tab_fields[3]));
            if (!needs_relaxed_split)
                return tab_fields;
            if (line.size() < 2 || line[0] != 'L' || line[1] != '\t')
                fail(source, line_number, "malformed L record");

            Fields fields;
            fields.reserve(6);
            std::size_t current = 2;
            std::size_t tab_count = 1;
            while (fields.size() < 5)
            {
                std::size_t separators = 0;
                while (current < line.size() && is_ascii_horizontal_space(line[current]))
                {
                    separators += line[current] == '\t';
                    ++current;
                }
                if ((fields.empty() && separators != 0) || separators > 1)
                    fail(source, line_number, "invalid L record");
                tab_count += separators;
                const std::size_t begin = current;
                while (current < line.size() && !is_ascii_horizontal_space(line[current]))
                {
                    if (is_ascii_control(line[current]))
                        fail(source, line_number, "invalid L field");
                    ++current;
                }
                if (begin == current)
                    fail(source, line_number, "malformed L record");
                fields.push_back(line.substr(begin, current - begin));
            }
            if (tab_count < 4 || (current < line.size() && line[current] != '\t'))
            {
                fail(source, line_number, "invalid L record");
            }
            fields.insert(fields.begin(), std::string_view("L"));
            return fields;
        }

        enum TagValueIndex : std::size_t
        {
            TagSample = 0u,
            TagHaplotype = 1u,
            TagContig = 2u,
            TagCompleteness = 3u,
            TagQuality = 4u,
            TagValueCount = 5u
        };

        struct Tags
        {
            std::array<std::string, TagValueCount> values;
        };

        class TagTable
        {
          public:
            TagTable() : generations_(tag_slot_count, 0u) { touched_.reserve(tag_slot_count); }

            void begin_record()
            {
                if (generation_ == std::numeric_limits<std::uint32_t>::max())
                {
                    for (const std::uint32_t slot : touched_)
                        generations_[slot] = 0u;
                    touched_.clear();
                    generation_ = 1u;
                }
                else
                {
                    ++generation_;
                }
            }

            bool mark(std::uint32_t slot)
            {
                std::uint32_t &seen = generations_[slot];
                if (seen == generation_)
                    return false;
                if (seen == 0u)
                    touched_.push_back(slot);
                seen = generation_;
                return true;
            }

          private:
            static constexpr std::size_t tag_slot_count = 65537u;
            std::vector<std::uint32_t> generations_;
            std::vector<std::uint32_t> touched_;
            std::uint32_t generation_ = 0u;
        };

        std::optional<std::size_t> relevant_tag(std::string_view field, std::size_t separator)
        {
            if (separator == 3u)
                return TagContig;
            if (field[0] != 'H')
                return std::nullopt;
            if (field[1] == 'S')
                return TagSample;
            if (field[1] == 'I')
                return TagHaplotype;
            if (field[1] == 'C')
                return TagCompleteness;
            if (field[1] == 'Q')
                return TagQuality;
            return std::nullopt;
        }

        Tags parse_tags(const Fields &fields, std::size_t first, const std::string &source,
                        std::size_t line, TagTable &tag_table)
        {
            Tags tags;
            tag_table.begin_record();
            for (std::size_t i = first; i < fields.size(); ++i)
            {
                const std::string_view field = fields[i];
                const std::size_t tag_separator = field.find(':');
                const bool is_hcn = field.compare(0, 4, "HCN:") == 0;
                const bool valid_tag_name =
                    (tag_separator == 2 || is_hcn) && tag_separator > 0 &&
                    std::isalpha(static_cast<unsigned char>(field[0])) != 0 &&
                    (tag_separator == 2 ? std::isalnum(static_cast<unsigned char>(field[1])) != 0
                                        : true);
                if (!valid_tag_name || tag_separator + 2 >= field.size() ||
                    field[tag_separator + 2] != ':')
                {
                    fail(source, line, "malformed optional tag");
                }
                const std::size_t value_begin = tag_separator + 3;
                if (value_begin == field.size())
                    fail(source, line, "empty optional tag value");

                const std::uint32_t slot =
                    tag_separator == 3u
                        ? 65536u
                        : (static_cast<std::uint32_t>(static_cast<unsigned char>(field[0])) << 8u) |
                              static_cast<std::uint32_t>(static_cast<unsigned char>(field[1]));
                if (!tag_table.mark(slot))
                {
                    fail(source, line,
                         "duplicate optional tag " + std::string(field.substr(0, tag_separator)));
                }
                const auto value = relevant_tag(field, tag_separator);
                if (value)
                {
                    tags.values[*value].assign(field.data() + value_begin,
                                               field.size() - value_begin);
                }
            }
            return tags;
        }

        IdEndpoint parse_p_endpoint(std::string_view token, const std::string &source,
                                    std::size_t line, ParsedGfaInput &parsed)
        {
            if (token.size() < 2 || (token.back() != '+' && token.back() != '-'))
                fail(source, line, "malformed P path step");
            const std::string_view name = token.substr(0u, token.size() - 1u);
            if (name.empty() || name == "*")
                fail(source, line, "empty P path step");
            IdEndpoint endpoint;
            endpoint.name_id = parsed.intern(name);
            endpoint.reverse = token.back() == '-';
            return endpoint;
        }

        ParsedSteps parse_p_steps(std::string_view encoded, const std::string &source,
                                  std::size_t line, ParsedGfaInput &parsed)
        {
            if (encoded.empty() || encoded == "*")
                fail(source, line, "empty P path");

            ParsedSteps result;
            std::size_t begin = 0;
            while (true)
            {
                const std::size_t end = encoded.find_first_of(",;", begin);
                const std::size_t token_size =
                    end == std::string_view::npos ? encoded.size() - begin : end - begin;
                const std::string_view token(encoded.data() + begin, token_size);
                result.endpoints.push_back(parse_p_endpoint(token, source, line, parsed));
                if (end == std::string_view::npos)
                    break;
                result.separators.push_back(encoded[end]);
                begin = end + 1;
            }
            return result;
        }

        bool valid_jump_distance(std::string_view value)
        {
            if (value.size() < 2 || value.back() != 'J')
                return false;
            std::size_t position = 0;
            if (value[position] == '+' || value[position] == '-')
                ++position;
            const std::size_t digits_begin = position;
            while (position + 1 < value.size() && value[position] >= '0' && value[position] <= '9')
            {
                ++position;
            }
            return position != digits_begin && position + 1 == value.size();
        }

        bool valid_cigar(std::string_view value)
        {
            if (value.empty())
                return false;
            std::size_t position = 0;
            while (position < value.size())
            {
                const std::size_t digits_begin = position;
                while (position < value.size() && value[position] >= '0' && value[position] <= '9')
                {
                    ++position;
                }
                if (digits_begin == position || position == value.size())
                    return false;
                const char operation = value[position++];
                if (operation != 'M' && operation != 'I' && operation != 'D' && operation != 'N' &&
                    operation != 'S' && operation != 'H' && operation != 'P' && operation != '=' &&
                    operation != 'X')
                {
                    return false;
                }
            }
            return true;
        }

        bool valid_p_overlap(std::string_view value)
        {
            // GFA 1.2 also allows jump distances and `.` here
            return valid_cigar(value) || value == "." || valid_jump_distance(value);
        }

        std::vector<IdEndpoint> parse_w_steps(std::string_view encoded, const std::string &source,
                                              std::size_t line, ParsedGfaInput &parsed)
        {
            if (encoded.empty() || encoded == "*")
                fail(source, line, "empty W path");
            std::vector<IdEndpoint> result;
            std::size_t position = 0;
            while (position < encoded.size())
            {
                const char direction = encoded[position];
                if (direction != '>' && direction != '<')
                    fail(source, line, "malformed W path step");
                const std::size_t next = encoded.find_first_of("<>", position + 1);
                const std::size_t name_begin = position + 1;
                const std::size_t name_size = next == std::string_view::npos
                                                  ? encoded.size() - name_begin
                                                  : next - name_begin;
                if (name_size == 0)
                    fail(source, line, "empty W path step");
                const std::string_view name = encoded.substr(name_begin, name_size);
                if (name == "*")
                    fail(source, line, "invalid W path step");
                IdEndpoint endpoint;
                endpoint.name_id = parsed.intern(name);
                endpoint.reverse = direction == '<';
                result.push_back(std::move(endpoint));
                if (next == std::string_view::npos)
                    break;
                position = next;
            }
            if (result.empty())
                fail(source, line, "empty W path");
            return result;
        }

        std::uint64_t parse_u64(std::string_view value, const std::string &source, std::size_t line,
                                const char *field)
        {
            if (value.empty())
                fail(source, line, std::string("empty W ") + field);
            std::uint64_t result = 0;
            for (char character : value)
            {
                if (character < '0' || character > '9')
                    fail(source, line, std::string("invalid W ") + field);
                const std::uint64_t digit = static_cast<std::uint64_t>(character - '0');
                if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                {
                    fail(source, line, std::string("W ") + field + " overflows uint64");
                }
                result = result * 10 + digit;
            }
            return result;
        }

        std::optional<std::uint64_t> parse_optional_u64(std::string_view value,
                                                        const std::string &source, std::size_t line,
                                                        const char *field)
        {
            if (value == "*")
                return std::nullopt;
            return parse_u64(value, source, line, field);
        }

        struct PanSnCarrier
        {
            std::string sample;
            std::string haplotype;
            std::string contig;
        };

        // Same as gbwtgraph's PanSN pattern `(.*)#([0-9]+)#(.*)`
        // Search from the right so sample and contig names may contain `#`
        std::optional<PanSnCarrier> parse_exact_pansn(std::string_view name)
        {
            std::size_t right = name.rfind('#');
            while (right != std::string_view::npos)
            {
                if (right != 0u && right + 1u < name.size())
                {
                    const std::size_t left = name.rfind('#', right - 1u);
                    if (left != std::string_view::npos && left != 0u && left + 1u < right)
                    {
                        const std::string_view haplotype =
                            name.substr(left + 1u, right - left - 1u);
                        bool numeric = true;
                        for (const char character : haplotype)
                        {
                            numeric = numeric && character >= '0' && character <= '9';
                        }
                        if (numeric)
                        {
                            PanSnCarrier result;
                            result.sample.assign(name.data(), left);
                            result.haplotype.assign(haplotype.data(), haplotype.size());
                            result.contig.assign(name.data() + right + 1u,
                                                 name.size() - right - 1u);
                            return result;
                        }
                    }
                }
                if (right == 0u)
                    break;
                right = name.rfind('#', right - 1u);
            }
            return std::nullopt;
        }

        ParsedPathRecord parse_path_record(const Fields &fields, const std::string &source,
                                           std::size_t line, std::uint64_t ordinal,
                                           TagTable &tag_table, ParsedGfaInput &parsed)
        {
            ParsedPathRecord record;
            record.line = line;
            record.path.source_record_ordinal = ordinal;
            record.path.source_thread_id = std::to_string(ordinal);

            if (fields[0] == "P")
            {
                if (fields.size() < 4)
                    fail(source, line, "malformed P record");
                if (fields[1].empty() || fields[1] == "*")
                    fail(source, line, "invalid P path name");
                record.path.name.assign(fields[1].data(), fields[1].size());
                record.p_steps = parse_p_steps(fields[2], source, line, parsed);

                if (fields[3] != "*")
                {
                    const Fields overlaps = split_fields<','>(fields[3]);
                    if (overlaps.size() != record.p_steps.endpoints.size() - 1)
                    {
                        fail(source, line, "P overlap count does not match path steps");
                    }
                    for (const std::string_view overlap : overlaps)
                    {
                        if (!valid_p_overlap(overlap))
                            fail(source, line, "malformed P overlap");
                    }
                }

                Tags tags = parse_tags(fields, 4, source, line, tag_table);
                record.path.sample = std::move(tags.values[TagSample]);
                record.path.haplotype = std::move(tags.values[TagHaplotype]);
                record.path.contig = std::move(tags.values[TagContig]);
                record.path.completeness = std::move(tags.values[TagCompleteness]);
                record.path.quality = std::move(tags.values[TagQuality]);
                const bool has_sample_tag = !record.path.sample.empty();
                const bool has_haplotype_tag = !record.path.haplotype.empty();
                if (has_sample_tag != has_haplotype_tag)
                {
                    fail(source, line, "P record must provide both HS and HI carrier tags");
                }
                const std::optional<PanSnCarrier> pansn = parse_exact_pansn(record.path.name);
                std::string pansn_haplotype;
                if (pansn)
                {
                    if (pansn->sample == "." || pansn->sample == "*")
                    {
                        fail(source, line, "P PanSN name has an invalid sample");
                    }
                    pansn_haplotype = std::to_string(
                        parse_u64(pansn->haplotype, source, line, "PanSN haplotype"));
                }
                if (!has_sample_tag)
                {
                    if (!pansn)
                    {
                        fail(source, line,
                             "P record has neither complete HS/HI tags nor an exact PanSN name");
                    }
                    record.path.sample = pansn->sample;
                    record.path.haplotype = pansn_haplotype;
                    if (record.path.contig.empty())
                        record.path.contig = pansn->contig;
                }
                else
                {
                    if (record.path.sample == "." || record.path.sample == "*")
                    {
                        fail(source, line, "P record has an invalid HS sample tag");
                    }
                    record.path.haplotype = std::to_string(
                        parse_u64(record.path.haplotype, source, line, "P HI haplotype"));
                    if (pansn && (pansn->sample != record.path.sample ||
                                  pansn_haplotype != record.path.haplotype))
                    {
                        fail(source, line, "P record HS/HI tags disagree with its PanSN name");
                    }
                }
                return record;
            }

            record.is_w = true;
            if (fields.size() < 7)
                fail(source, line, "malformed W record");
            if (fields[1].empty() || fields[1] == "*" || fields[1] == "." || fields[3].empty() ||
                fields[3] == "*")
            {
                fail(source, line, "invalid W metadata field");
            }
            const std::uint64_t haplotype = parse_u64(fields[2], source, line, "haplotype");
            const auto start = parse_optional_u64(fields[4], source, line, "start");
            const auto end = parse_optional_u64(fields[5], source, line, "end");
            if (start && end && *end < *start)
                fail(source, line, "W end precedes start");

            record.path.sample.assign(fields[1].data(), fields[1].size());
            record.path.haplotype = std::to_string(haplotype);
            record.path.contig.assign(fields[3].data(), fields[3].size());
            record.path.name =
                record.path.sample + '#' + record.path.haplotype + '#' + record.path.contig;
            record.p_steps.endpoints = parse_w_steps(fields[6], source, line, parsed);

            Tags tags = parse_tags(fields, 7, source, line, tag_table);
            const bool has_sample_tag = !tags.values[TagSample].empty();
            const bool has_haplotype_tag = !tags.values[TagHaplotype].empty();
            if (has_sample_tag != has_haplotype_tag)
            {
                fail(source, line,
                     "W record must provide both HS and HI tags when either is present");
            }
            if (has_sample_tag)
            {
                if (tags.values[TagSample] == "." || tags.values[TagSample] == "*")
                {
                    fail(source, line, "W record has an invalid HS sample tag");
                }
                const std::string tagged_haplotype = std::to_string(
                    parse_u64(tags.values[TagHaplotype], source, line, "W HI haplotype"));
                if (tags.values[TagSample] != record.path.sample ||
                    tagged_haplotype != record.path.haplotype)
                {
                    fail(source, line,
                         "W record HS/HI tags disagree with its structured carrier fields");
                }
            }
            record.path.completeness = std::move(tags.values[TagCompleteness]);
            record.path.quality = std::move(tags.values[TagQuality]);
            return record;
        }

        void collect_topology_record(const Fields &fields, const std::string &source,
                                     std::size_t line, ParsedGfaInput &parsed)
        {
            if (fields[0] == "S")
            {
                if (fields.size() < 2 || fields[1].empty() || fields[1] == "*")
                    fail(source, line, "malformed S record");
                if (!valid_segment_name(fields[1]))
                    fail(source, line, "invalid S segment name");
                parsed.topology.segments.push_back({parsed.intern(fields[1]), line});
                return;
            }

            if (fields[0] != "L")
                return;
            if (fields.size() < 6)
                fail(source, line, "malformed L record");
            if (fields[1].empty() || fields[1] == "*" || fields[3].empty() || fields[3] == "*")
            {
                fail(source, line, "invalid L segment name");
            }
            if (!valid_segment_name(fields[1]) || !valid_segment_name(fields[3]))
                fail(source, line, "invalid L segment name");
            if (fields[2].size() != 1 || (fields[2][0] != '+' && fields[2][0] != '-'))
            {
                fail(source, line, "invalid L source orientation");
            }
            if (fields[4].size() != 1 || (fields[4][0] != '+' && fields[4][0] != '-'))
            {
                fail(source, line, "invalid L target orientation");
            }
            if (fields[5].empty())
                fail(source, line, "empty L overlap");

            parsed.topology.links.push_back({parsed.intern(fields[1]), parsed.intern(fields[3]),
                                             fields[2][0] == '-', fields[4][0] == '-',
                                             fields[5] == "0M"});
        }

        void add_checked(std::size_t &total, std::size_t amount, const char *description)
        {
            if (total > std::numeric_limits<std::size_t>::max() - amount)
                throw std::length_error(description);
            total += amount;
        }

        std::vector<std::uint8_t> declared_segments(const GfaTopology &topology,
                                                    std::size_t name_count,
                                                    const std::string &source)
        {
            std::vector<std::uint8_t> declared(name_count, 0u);
            for (const SegmentRecord &segment : topology.segments)
            {
                const std::size_t id = static_cast<std::size_t>(segment.name_id);
                if (declared[id] != 0u)
                    fail(source, segment.line, "duplicate GFA segment name");
                declared[id] = 1u;
            }
            return declared;
        }

        void append_link_transitions(TransitionBuckets &transitions, const LinkRecord &link,
                                     bool zero_only)
        {
            transitions[transition_bucket(link.from_reverse, link.to_reverse, zero_only)].push_back(
                transition_code(link.from_id, link.to_id));
            transitions[transition_bucket(!link.to_reverse, !link.from_reverse, zero_only)]
                .push_back(transition_code(link.to_id, link.from_id));
        }

        std::vector<std::uint8_t> match_path_transitions(std::vector<ParsedPathRecord> &records,
                                                         const GfaTopology &topology)
        {
            TransitionBuckets available;
            for (const LinkRecord &link : topology.links)
            {
                append_link_transitions(available, link, false);
                if (link.zero_overlap)
                    append_link_transitions(available, link, true);
            }

            std::size_t request_count = 0u;
            for (const ParsedPathRecord &record : records)
            {
                if (!record.p_steps.endpoints.empty())
                {
                    add_checked(request_count, record.p_steps.endpoints.size() - 1u,
                                "too many GFA path transitions");
                }
            }
            RequestBuckets requests;
            std::size_t original_index = 0u;
            for (ParsedPathRecord &record : records)
            {
                record.transition_begin = original_index;
                for (std::size_t i = 0u; i + 1u < record.p_steps.endpoints.size(); ++i)
                {
                    const IdEndpoint &from = record.p_steps.endpoints[i];
                    const IdEndpoint &to = record.p_steps.endpoints[i + 1u];
                    requests[transition_bucket(from.reverse, to.reverse, record.is_w)].push_back(
                        {transition_code(from.name_id, to.name_id), original_index++});
                }
            }

            std::vector<std::uint8_t> matched(request_count, 0u);
            for (std::size_t bucket = 0u; bucket < available.size(); ++bucket)
            {
                radix_sort_transitions(available[bucket], [](TransitionCode code) { return code; });
                radix_sort_transitions(requests[bucket], [](const IndexedTransition &request)
                                       { return request.code; });
                std::size_t available_position = 0u;
                for (const IndexedTransition &request : requests[bucket])
                {
                    while (available_position < available[bucket].size() &&
                           available[bucket][available_position] < request.code)
                    {
                        ++available_position;
                    }
                    if (available_position < available[bucket].size() &&
                        available[bucket][available_position] == request.code)
                    {
                        matched[request.original_index] = 1u;
                    }
                }
            }
            return matched;
        }

        void validate_topology(std::vector<ParsedPathRecord> &records, GfaTopology &topology,
                               const std::string &source, const std::vector<std::string> &names)
        {
            const std::vector<std::uint8_t> declared =
                declared_segments(topology, names.size(), source);
            const std::vector<std::uint8_t> matched = match_path_transitions(records, topology);

            for (const ParsedPathRecord &record : records)
            {
                const auto &endpoints = record.p_steps.endpoints;
                for (std::size_t i = 0u; i < endpoints.size(); ++i)
                {
                    const std::size_t id = static_cast<std::size_t>(endpoints[i].name_id);
                    if (declared[id] == 0u)
                    {
                        fail(source, record.line,
                             "P/W path step names no declared S segment: " + names[id]);
                    }
                }

                for (std::size_t i = 0u; i + 1u < endpoints.size(); ++i)
                {
                    if (!record.is_w && record.p_steps.separators[i] == ';')
                    {
                        fail(source, record.line,
                             "P jump transitions (';') are unsupported because GFA J "
                             "records are not loaded by the graph topology builder");
                    }
                    if (matched[record.transition_begin + i] == 0u)
                    {
                        fail(source, record.line,
                             record.is_w ? "W transition has no matching 0M L record"
                                         : "P transition has no matching L record");
                    }
                }
            }
        }

        // Parse S/L/P/W once. Check the graph in a second pass so errors keep their order
        ParsedGfaInput parse_gfa_input(std::istream &input, const std::string &source_name)
        {
            ParsedGfaInput result;
            std::string line;
            std::size_t line_number = 0;
            std::uint64_t path_ordinal = 0;
            TagTable tag_table;
            while (std::getline(input, line))
            {
                ++line_number;
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.empty())
                    continue;

                const Fields fields = (!line.empty() && line[0] == 'L')
                                          ? split_link_fields(line, source_name, line_number)
                                          : split_fields<'\t'>(line);
                if (fields.empty())
                    continue;
                if (fields[0] == "S" || fields[0] == "L")
                {
                    collect_topology_record(fields, source_name, line_number, result);
                    continue;
                }
                if (fields[0] != "P" && fields[0] != "W")
                    continue;
                if (path_ordinal == std::numeric_limits<std::uint64_t>::max())
                {
                    fail(source_name, line_number, "too many P/W records");
                }
                ++path_ordinal;
                result.records.push_back(parse_path_record(fields, source_name, line_number,
                                                           path_ordinal, tag_table, result));
            }
            if (input.bad())
            {
                fail(source_name, line_number, "I/O error while reading GFA");
            }
            return result;
        }

        std::string ascii_lowercase(std::string value)
        {
            for (char &character : value)
            {
                if (character >= 'A' && character <= 'Z')
                    character = static_cast<char>(character - 'A' + 'a');
            }
            return value;
        }

        bool eligible_for_direct_support(const ParsedPathRecord &record)
        {
            if (record.p_steps.endpoints.empty())
                return false;
            const std::string quality = ascii_lowercase(record.path.quality);
            if (!quality.empty() && quality != "pass")
                return false;
            const std::string completeness = ascii_lowercase(record.path.completeness);
            return completeness != "incomplete" && completeness != "partial" &&
                   completeness != "failed" && completeness != "fail";
        }

    }

    std::vector<Path> parse_gfa_paths(std::istream &input, const std::string &source_name)
    {
        ParsedGfaInput parsed = parse_gfa_input(input, source_name);
        const std::vector<std::string> names = parsed.names.to_names();
        validate_topology(parsed.records, parsed.topology, source_name, names);

        std::vector<Path> result;
        result.reserve(parsed.records.size());
        for (ParsedPathRecord &record : parsed.records)
        {
            record.path.record_type = record.is_w ? 'W' : 'P';
            record.path.eligible = eligible_for_direct_support(record);
            record.path.endpoints.reserve(record.p_steps.endpoints.size());
            for (const IdEndpoint &endpoint : record.p_steps.endpoints)
            {
                record.path.endpoints.push_back({names[endpoint.name_id], endpoint.reverse});
            }
            result.push_back(std::move(record.path));
        }
        return result;
    }

    std::vector<Path> read_gfa_paths(const std::filesystem::path &path)
    {
        std::ifstream input(path);
        if (!input)
            throw GfaPathParseError("cannot open source GFA: " + path.string());
        return parse_gfa_paths(input, path.string());
    }
}

// Connects the SPQR pair results to the haplotype data, and hashes the set of graph pieces
// that make up the regions.
namespace bubblefinder::stats::provenance
{
    namespace
    {

        void provenance_sort_unique(std::vector<std::string> &values)
        {
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()), values.end());
        }

        bool same_evidence(const RegionAtomEvidence &left, const RegionAtomEvidence &right)
        {
            return left.complete_region_atoms == right.complete_region_atoms &&
                   left.stable_atom_ids == right.stable_atom_ids &&
                   left.technical_exclusion_codes == right.technical_exclusion_codes;
        }

    }

    void NativePairFactors::visit(const NativePairVisitor &consume) const
    {
        if (!consume)
            throw std::invalid_argument("native pair consumer is empty");
        auto ordered = cliques;
        for (auto &endpoints : ordered)
        {
            std::sort(endpoints.begin(), endpoints.end());
            if (std::adjacent_find(endpoints.begin(), endpoints.end()) != endpoints.end())
                throw std::invalid_argument("native clique contains duplicate endpoints");
        }
        auto explicit_ordered = explicit_pairs;
        for (const auto &pair : explicit_ordered)
            validate_canonical_pair(pair);
        std::sort(explicit_ordered.begin(), explicit_ordered.end());
        explicit_ordered.erase(std::unique(explicit_ordered.begin(), explicit_ordered.end()),
                               explicit_ordered.end());
        struct Cursor
        {
            Pair pair;
            std::size_t clique, first, second;
        };
        const auto after = [](const Cursor &a, const Cursor &b) { return b.pair < a.pair; };
        std::priority_queue<Cursor, std::vector<Cursor>, decltype(after)> heap(after);
        for (std::size_t i = 0; i < ordered.size(); ++i)
            if (ordered[i].size() > 1u)
                heap.push({canonical_pair(ordered[i][0], ordered[i][1]), i, 0u, 1u});
        // Walk the sorted list of given pairs with one cursor, without a map or set
        if (!explicit_ordered.empty())
            heap.push({explicit_ordered.front(), ordered.size(), 0u, 0u});
        std::optional<Pair> previous;
        while (!heap.empty())
        {
            auto cursor = heap.top();
            heap.pop();
            if (!previous || !(*previous == cursor.pair))
            {
                validate_canonical_pair(cursor.pair);
                consume(cursor.pair);
                previous = cursor.pair;
            }
            if (cursor.clique == ordered.size())
            {
                if (++cursor.first == explicit_ordered.size())
                    continue;
                cursor.pair = explicit_ordered[cursor.first];
            }
            else
            {
                const auto &endpoints = ordered[cursor.clique];
                if (++cursor.second == endpoints.size())
                {
                    ++cursor.first;
                    cursor.second = cursor.first + 1u;
                }
                if (cursor.second == endpoints.size())
                    continue;
                cursor.pair = canonical_pair(endpoints[cursor.first], endpoints[cursor.second]);
            }
            heap.push(std::move(cursor));
        }
    }

    std::mutex NativeProvenanceCollector::registry_mutex_;
    NativeProvenanceCollector *NativeProvenanceCollector::active_ = nullptr;

    std::string region_atom_universe_sha256(std::vector<std::string> atoms)
    {
        std::vector<std::string_view> views;
        views.reserve(atoms.size());
        for (const auto &atom : atoms)
            views.emplace_back(atom);
        return region_atom_universe_sha256_views(std::move(views));
    }

    std::string region_atom_universe_sha256_views(std::vector<std::string_view> atoms)
    {
        for (const auto &atom : atoms)
        {
            if (atom.empty())
            {
                throw std::invalid_argument("region atom universe contains an empty ID");
            }
            (void)json_string(atom);
        }
        std::sort(atoms.begin(), atoms.end());
        atoms.erase(std::unique(atoms.begin(), atoms.end()), atoms.end());
        bfcore::Sha256 digest;
        for (const auto &atom : atoms)
        {
            digest.update(json_string(atom));
            digest.update("\n");
        }
        return digest.finish_hex();
    }

    NativeProvenanceCollector::NativeProvenanceCollector()
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        if (active_ != nullptr || native_region_observer_enabled())
        {
            throw std::logic_error("a native-region provenance observer is already active");
        }
        active_ = this;
        set_native_region_observer(&NativeProvenanceCollector::callback);
        attached_ = true;
    }

    NativeProvenanceCollector::~NativeProvenanceCollector()
    {
        detach();
    }

    void NativeProvenanceCollector::detach() noexcept
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        if (attached_ && active_ == this)
        {
            set_native_region_observer(nullptr);
            active_ = nullptr;
            attached_ = false;
        }
    }

    void NativeProvenanceCollector::callback(std::string_view tag, std::string_view first_node,
                                             bool first_reverse, std::string_view second_node,
                                             bool second_reverse,
                                             const RegionAtomEvidence &evidence)
    {
        std::lock_guard<std::mutex> lock(registry_mutex_);
        if (active_ != nullptr)
        {
            active_->observe(tag, first_node, first_reverse, second_node, second_reverse, evidence);
        }
    }

    void NativeProvenanceCollector::observe(std::string_view tag, std::string_view first_node,
                                            bool first_reverse, std::string_view second_node,
                                            bool second_reverse, const RegionAtomEvidence &evidence)
    {
        Pair pair = canonical_pair({std::string(first_node), first_reverse},
                                   {std::string(second_node), second_reverse});
        Observation observation{std::string(tag), normalize_region_evidence(evidence)};
        std::lock_guard<std::mutex> lock(observations_mutex_);
        observations_[std::move(pair)].push_back(std::move(observation));
    }

    NativeProvenanceExport NativeProvenanceCollector::finish(
        const std::vector<Pair> &expected_native_pairs,
        const std::function<RegionAtomEvidence(const Pair &)> &resolve)
    {
        return finish_stream(
            [&](const NativePairVisitor &consume)
            {
                std::set<Pair> expected;
                for (const auto &pair : expected_native_pairs)
                {
                    validate_canonical_pair(pair);
                    if (!expected.insert(pair).second)
                        throw std::invalid_argument("duplicate expected native BFPAIR");
                }
                for (const auto &pair : expected)
                    consume(pair);
            },
            resolve);
    }

    NativeProvenanceExport NativeProvenanceCollector::finish_stream(
        const NativePairStream &expected_native_pairs,
        const std::function<RegionAtomEvidence(const Pair &)> &resolve)
    {
        detach();
        if (finished_)
        {
            throw std::logic_error("native provenance collector was finished twice");
        }
        finished_ = true;

        if (!expected_native_pairs)
            throw std::invalid_argument("expected native pair stream is empty");

        std::map<Pair, std::vector<Observation>> observations;
        {
            std::lock_guard<std::mutex> lock(observations_mutex_);
            observations = std::move(observations_);
        }
        std::vector<RegionProvenanceRecord> hierarchy;
        // The hierarchy keeps record order, so boundaries[i] stays lined up with record i
        std::vector<Pair> boundaries;
        std::optional<Pair> previous;
        expected_native_pairs(
            [&](const Pair &pair)
            {
                validate_canonical_pair(pair);
                if (previous && !(*previous < pair))
                    throw std::invalid_argument(
                        "expected native stream is not strictly increasing");
                previous = pair;
                RegionProvenanceRecord record;
                record.source_region_id = pair_id(pair);
                boundaries.push_back(pair);

                const auto found = observations.find(pair);
                if (found == observations.end() || found->second.empty())
                {
                    record.complete_region_atoms = false;
                    record.technical_exclusion_codes = {"native_candidate_provenance_missing"};
                }
                else
                {
                    // finish() keeps the evidence, so compare in place and move only the chosen one
                    auto &selected = found->second.front().evidence;
                    bool ambiguous = false;
                    for (std::size_t index = 1; index < found->second.size(); ++index)
                    {
                        const auto &candidate = found->second[index].evidence;
                        if (!same_evidence(selected, candidate))
                        {
                            ambiguous = true;
                            break;
                        }
                    }
                    if (ambiguous)
                    {
                        record.complete_region_atoms = false;
                        record.technical_exclusion_codes = {
                            "native_candidate_provenance_ambiguous"};
                    }
                    else if (selected.complete_region_atoms)
                    {
                        record.complete_region_atoms = true;
                        record.stable_atom_ids = std::move(selected.stable_atom_ids);
                    }
                    else
                    {
                        record.complete_region_atoms = false;
                        record.technical_exclusion_codes =
                            std::move(selected.technical_exclusion_codes);
                        record.technical_exclusion_codes.push_back(
                            "native_candidate_region_atoms_incomplete");
                        provenance_sort_unique(record.technical_exclusion_codes);
                    }
                }
                if (!record.complete_region_atoms && resolve)
                {
                    auto verified = normalize_region_evidence(resolve(pair));
                    bool compatible = true;
                    if (found != observations.end())
                        for (const auto &observation : found->second)
                        {
                            const auto &previous = observation.evidence;
                            if (previous.complete_region_atoms &&
                                previous.stable_atom_ids != verified.stable_atom_ids)
                                compatible = false;
                        }
                    if (verified.complete_region_atoms && compatible)
                    {
                        record.stable_atom_ids = std::move(verified.stable_atom_ids);
                        record.technical_exclusion_codes.clear();
                        record.complete_region_atoms = true;
                    }
                }
                if (found != observations.end())
                    observations.erase(found);
                hierarchy.push_back(std::move(record));
            });
        if (!observations.empty())
            throw std::invalid_argument("observed provenance for a non-native BFPAIR: " +
                                        pair_id(observations.begin()->first));

        assign_minimal_containment_hierarchy(hierarchy);

        NativeProvenanceExport result;
        result.native_regions.reserve(hierarchy.size());
        if (hierarchy.size() != boundaries.size())
            throw std::logic_error("native provenance lost its authoritative BFPAIR");
        for (std::size_t index = 0; index < hierarchy.size(); ++index)
        {
            auto &record = hierarchy[index];
            // Columns share one order, so there is no need to hash each pair again to find its boundaries

            NativeRegionExportRecord output;
            output.snarl_id = std::move(record.source_region_id);
            output.boundaries = std::move(boundaries[index]);
            if (record.complete_region_atoms && record.complete_hierarchy &&
                record.depth.has_value())
            {
                output.region_atoms = std::move(record.stable_atom_ids);
                output.parent_ids = std::move(record.parent_region_ids);
                output.depth = *record.depth;
                output.complete_region_atoms = true;
                output.complete_hierarchy = true;
            }
            else
            {
                output.depth = 0;
                output.technical_exclusions = std::move(record.technical_exclusion_codes);
                if (output.technical_exclusions.empty())
                {
                    output.technical_exclusions.push_back("native_candidate_hierarchy_incomplete");
                }
                provenance_sort_unique(output.technical_exclusions);
                output.complete_region_atoms = false;
                output.complete_hierarchy = false;
            }
            result.native_regions.push_back(std::move(output));
        }
        std::sort(result.native_regions.begin(), result.native_regions.end(),
                  [](const NativeRegionExportRecord &left, const NativeRegionExportRecord &right)
                  { return left.snarl_id < right.snarl_id; });
        std::vector<std::string_view> atom_universe;
        for (const auto &region : result.native_regions)
            for (const auto &atom : region.region_atoms)
                atom_universe.emplace_back(atom);
        result.region_atom_universe_sha256 =
            region_atom_universe_sha256_views(std::move(atom_universe));
        return result;
    }

}

// Writes the bubble pair results as JSON lines, and publishes the output folder only when it is complete.
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1U << 0U)
#endif

namespace bubblefinder::stats::provenance
{
    namespace
    {

        std::runtime_error io_error(std::string_view action, const std::filesystem::path &path,
                                    int error)
        {
            return std::runtime_error(std::string(action) + " '" + path.string() +
                                      "': " + std::strerror(error));
        }

        void export_validate_identifier(std::string_view value, std::string_view label)
        {
            if (value.empty() || value.find_first_of("\t\r\n;") != std::string_view::npos)
            {
                throw std::invalid_argument(
                    std::string(label) +
                    " must be non-empty and contain no tab, newline, or semicolon");
            }
            (void)json_string(value);
        }

        void validate_sha256(std::string_view value, std::string_view label)
        {
            if (value.size() != 64U || !std::all_of(value.begin(), value.end(),
                                                    [](unsigned char value) {
                                                        return (value >= '0' && value <= '9') ||
                                                               (value >= 'a' && value <= 'f');
                                                    }))
            {
                throw std::invalid_argument(std::string(label) + " must be a lowercase SHA-256");
            }
        }

        void validate_binding(const ExportBinding &binding, bool require_region_universe)
        {
            export_validate_identifier(binding.dataset_id, "dataset_id");
            export_validate_identifier(binding.physical_input_id, "physical_input_id");
            export_validate_identifier(binding.candidate_universe, "candidate_universe");
            validate_sha256(binding.source_sha256, "source_sha256");
            validate_mapping_policy(
                {binding.biological_release, binding.cohort_id, binding.required_haplotype_slots});
            validate_sha256(binding.mapping_sha256, "mapping_sha256");
            if (require_region_universe)
            {
                validate_sha256(binding.region_atom_universe_sha256, "region_atom_universe_sha256");
            }
        }

        std::vector<std::string> canonical_strings(const std::vector<std::string> &input,
                                                   std::string_view label, bool require_nonempty)
        {
            std::vector<std::string> result = input;
            for (const auto &value : result)
            {
                export_validate_identifier(value, label);
            }
            std::sort(result.begin(), result.end());
            const auto duplicate = std::adjacent_find(result.begin(), result.end());
            if (duplicate != result.end())
            {
                throw std::invalid_argument(std::string(label) +
                                            " contains duplicate value: " + *duplicate);
            }
            if (require_nonempty && result.empty())
            {
                throw std::invalid_argument(std::string(label) + " must not be empty");
            }
            return result;
        }

        std::vector<CohortCarrierKey>
        canonical_carriers(const std::vector<CohortCarrierKey> &input, std::string_view label,
                           const std::vector<std::string> &required_slots)
        {
            std::vector<CohortCarrierKey> result = input;
            for (const auto &value : result)
            {
                export_validate_identifier(value.individual_id,
                                           std::string(label) + " individual_id");
                if (std::find(required_slots.begin(), required_slots.end(), value.haplotype_slot) ==
                    required_slots.end())
                {
                    throw std::invalid_argument(
                        std::string(label) +
                        " haplotype_slot is outside the explicit mapping policy");
                }
            }
            std::sort(result.begin(), result.end());
            const auto duplicate = std::adjacent_find(result.begin(), result.end());
            if (duplicate != result.end())
            {
                throw std::invalid_argument(std::string(label) + " contains duplicate carrier " +
                                            duplicate->individual_id + "#" +
                                            duplicate->haplotype_slot);
            }
            return result;
        }

        void preflight_absent(const std::filesystem::path &path)
        {
            if (path.empty() || path.filename().empty())
            {
                throw std::invalid_argument("stats export JSONL target path is empty");
            }
            struct stat status
            {
            };
            if (::lstat(path.c_str(), &status) == 0)
            {
                throw std::runtime_error("stats export JSONL target already exists: " +
                                         path.string());
            }
            if (errno != ENOENT)
            {
                throw io_error("cannot inspect stats export JSONL target", path, errno);
            }
        }

        class NoClobberFile
        {
          public:
            explicit NoClobberFile(std::filesystem::path target) : target_(std::move(target))
            {
                preflight_absent(target_);
                const auto parent = target_.parent_path().empty() ? std::filesystem::path(".")
                                                                  : target_.parent_path();
                target_name_ = target_.filename().string();
                int directory_flags = O_RDONLY | O_DIRECTORY;
#ifdef O_CLOEXEC
                directory_flags |= O_CLOEXEC;
#endif
                directory_fd_ = ::open(parent.c_str(), directory_flags);
                if (directory_fd_ < 0)
                {
                    throw io_error("cannot open stats export JSONL parent", parent, errno);
                }

                static std::atomic<std::uint64_t> sequence{0};
                for (std::uint64_t attempt = 0; attempt < 128U; ++attempt)
                {
                    partial_name_ = ".bf-stats-jsonl-partial." +
                                    std::to_string(static_cast<unsigned long long>(::getpid())) +
                                    "." + std::to_string(sequence.fetch_add(1));
                    int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
                    flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
                    flags |= O_NOFOLLOW;
#endif
                    file_fd_ = ::openat(directory_fd_, partial_name_.c_str(), flags, 0644);
                    if (file_fd_ >= 0)
                    {
                        return;
                    }
                    if (errno != EEXIST)
                    {
                        const int error = errno;
                        cleanup();
                        throw io_error("cannot create stats export JSONL temporary", target_,
                                       error);
                    }
                }
                cleanup();
                throw std::runtime_error(
                    "cannot allocate a unique stats export JSONL temporary name");
            }

            ~NoClobberFile() { cleanup(); }
            NoClobberFile(const NoClobberFile &) = delete;
            NoClobberFile &operator=(const NoClobberFile &) = delete;

            void append(std::string_view bytes)
            {
                if (bytes.size() > buffer_.size() - buffered_)
                    flush();
                if (bytes.size() >= buffer_.size())
                {
                    write_all(bytes);
                }
                else if (!bytes.empty())
                {
                    // append_quoted passes temporary strings, so copy the bytes into the buffer
                    std::memcpy(buffer_.data() + buffered_, bytes.data(), bytes.size());
                    buffered_ += bytes.size();
                }
            }

          private:
            void write_all(std::string_view bytes)
            {
                std::size_t offset = 0;
                while (offset < bytes.size())
                {
                    const ssize_t written =
                        ::write(file_fd_, bytes.data() + offset, bytes.size() - offset);
                    if (written > 0)
                    {
                        offset += static_cast<std::size_t>(written);
                        continue;
                    }
                    if (written < 0 && errno == EINTR)
                    {
                        continue;
                    }
                    throw io_error("cannot write stats export JSONL temporary", target_,
                                   written == 0 ? EIO : errno);
                }
                digest_.update(bytes);
                bytes_ += static_cast<std::uint64_t>(bytes.size());
            }

            void flush()
            {
                if (buffered_)
                {
                    write_all(std::string_view(buffer_.data(), buffered_));
                    buffered_ = 0;
                }
            }

          public:
            JsonlPublication publish(std::uint64_t record_count, std::uint64_t canonical_pair_count)
            {
                flush();
                if (::fsync(file_fd_) != 0)
                {
                    throw io_error("cannot fsync stats export JSONL temporary", target_, errno);
                }
                if (::close(std::exchange(file_fd_, -1)) != 0)
                {
                    throw io_error("cannot close stats export JSONL temporary", target_, errno);
                }

                struct stat status
                {
                };
                if (::fstatat(directory_fd_, target_name_.c_str(), &status, AT_SYMLINK_NOFOLLOW) ==
                    0)
                {
                    throw std::runtime_error(
                        "stats export JSONL target appeared before publication: " +
                        target_.string());
                }
                if (errno != ENOENT)
                {
                    throw io_error("cannot recheck stats export JSONL target", target_, errno);
                }
                if (::linkat(directory_fd_, partial_name_.c_str(), directory_fd_,
                             target_name_.c_str(), 0) != 0)
                {
                    throw io_error("cannot publish stats export JSONL without clobbering", target_,
                                   errno);
                }
                if (::fsync(directory_fd_) != 0)
                {
                    throw io_error("cannot fsync published stats export JSONL directory", target_,
                                   errno);
                }
                if (::unlinkat(directory_fd_, partial_name_.c_str(), 0) != 0)
                {
                    throw io_error("cannot unlink stats export JSONL temporary", target_, errno);
                }
                partial_name_.clear();
                if (::fsync(directory_fd_) != 0)
                {
                    throw io_error("cannot fsync cleaned stats export JSONL directory", target_,
                                   errno);
                }

                JsonlPublication result;
                result.path = target_;
                result.sha256 = digest_.finish_hex();
                result.bytes = bytes_;
                result.record_count = record_count;
                result.canonical_pair_count = canonical_pair_count;
                return result;
            }

          private:
            void cleanup() noexcept
            {
                if (file_fd_ >= 0)
                {
                    ::close(file_fd_);
                    file_fd_ = -1;
                }
                if (directory_fd_ >= 0 && !partial_name_.empty())
                {
                    ::unlinkat(directory_fd_, partial_name_.c_str(), 0);
                    partial_name_.clear();
                }
                if (directory_fd_ >= 0)
                {
                    ::close(directory_fd_);
                    directory_fd_ = -1;
                }
            }

            std::filesystem::path target_;
            std::string target_name_;
            std::string partial_name_;
            int directory_fd_ = -1;
            int file_fd_ = -1;
            bfcore::Sha256 digest_;
            std::uint64_t bytes_ = 0;
            std::array<char, 65536> buffer_;
            std::size_t buffered_ = 0;
        };

        class AtomicBundleDirectory
        {
          public:
            AtomicBundleDirectory(std::filesystem::path target,
                                  std::filesystem::path staging_parent)
                : target_(std::move(target)), staging_parent_path_(std::move(staging_parent))
            {
                preflight_absent(target_);
                target_parent_path_ = target_.parent_path().empty() ? std::filesystem::path(".")
                                                                    : target_.parent_path();
                target_name_ = target_.filename().string();
                if (staging_parent_path_.empty())
                {
                    throw std::invalid_argument("stats export bundle staging_parent is empty");
                }

                int flags = O_RDONLY | O_DIRECTORY;
#ifdef O_CLOEXEC
                flags |= O_CLOEXEC;
#endif
                target_parent_fd_ = ::open(target_parent_path_.c_str(), flags);
                if (target_parent_fd_ < 0)
                {
                    throw io_error("cannot open stats export bundle target parent",
                                   target_parent_path_, errno);
                }
                staging_parent_fd_ = ::open(staging_parent_path_.c_str(), flags);
                if (staging_parent_fd_ < 0)
                {
                    const int error = errno;
                    cleanup();
                    throw io_error("cannot open stats export bundle staging parent",
                                   staging_parent_path_, error);
                }
                struct stat target_parent_status
                {
                };
                struct stat staging_parent_status
                {
                };
                if (::fstat(target_parent_fd_, &target_parent_status) != 0 ||
                    ::fstat(staging_parent_fd_, &staging_parent_status) != 0)
                {
                    const int error = errno;
                    cleanup();
                    throw io_error("cannot inspect stats export bundle parents", target_, error);
                }
                if (target_parent_status.st_dev != staging_parent_status.st_dev)
                {
                    cleanup();
                    throw std::invalid_argument(
                        "stats export output and staging parents are on different filesystems");
                }

                static std::atomic<std::uint64_t> sequence{0};
                for (std::uint64_t attempt = 0; attempt < 128U; ++attempt)
                {
                    partial_name_ = ".bf-stats-export-partial." +
                                    std::to_string(static_cast<unsigned long long>(::getpid())) +
                                    "." + std::to_string(sequence.fetch_add(1));
                    if (::mkdirat(staging_parent_fd_, partial_name_.c_str(), 0755) == 0)
                    {
                        break;
                    }
                    if (errno != EEXIST)
                    {
                        const int error = errno;
                        cleanup();
                        throw io_error("cannot create stats export bundle temporary",
                                       staging_parent_path_, error);
                    }
                    partial_name_.clear();
                }
                if (partial_name_.empty())
                {
                    cleanup();
                    throw std::runtime_error(
                        "cannot allocate unique stats export bundle directory");
                }
                directory_fd_ = ::openat(staging_parent_fd_, partial_name_.c_str(), flags);
                if (directory_fd_ < 0)
                {
                    const int error = errno;
                    cleanup();
                    throw io_error("cannot open stats export bundle temporary",
                                   staging_parent_path_, error);
                }
            }

            ~AtomicBundleDirectory() { cleanup(); }
            AtomicBundleDirectory(const AtomicBundleDirectory &) = delete;
            AtomicBundleDirectory &operator=(const AtomicBundleDirectory &) = delete;

            std::filesystem::path temporary_path() const
            {
                return staging_parent_path_ / partial_name_;
            }

            void publish()
            {
                if (::fsync(directory_fd_) != 0)
                {
                    throw io_error("cannot fsync stats export bundle temporary directory", target_,
                                   errno);
                }
#if defined(SYS_renameat2)
                if (::syscall(SYS_renameat2, staging_parent_fd_, partial_name_.c_str(),
                              target_parent_fd_, target_name_.c_str(), RENAME_NOREPLACE) != 0)
                {
                    throw io_error("cannot atomically publish stats export bundle directory",
                                   target_, errno);
                }
#else
                throw std::runtime_error("stats export grouped publication requires renameat2");
#endif
                // The output folder now has its final name. Never roll back after this point
                partial_name_.clear();
                if (::fsync(target_parent_fd_) != 0)
                {
                    throw io_error("cannot fsync stats export bundle target parent", target_,
                                   errno);
                }
                if (::fsync(staging_parent_fd_) != 0)
                {
                    throw io_error("cannot fsync stats export bundle staging parent",
                                   staging_parent_path_, errno);
                }
            }

          private:
            void cleanup() noexcept
            {
                // A failed export stays under its hidden temp name, never the final name
                if (directory_fd_ >= 0)
                {
                    ::close(directory_fd_);
                    directory_fd_ = -1;
                }
                if (staging_parent_fd_ >= 0)
                {
                    ::close(staging_parent_fd_);
                    staging_parent_fd_ = -1;
                }
                if (target_parent_fd_ >= 0)
                {
                    ::close(target_parent_fd_);
                    target_parent_fd_ = -1;
                }
                partial_name_.clear();
            }

            std::filesystem::path target_;
            std::filesystem::path target_parent_path_;
            std::filesystem::path staging_parent_path_;
            std::string target_name_;
            std::string partial_name_;
            int target_parent_fd_ = -1;
            int staging_parent_fd_ = -1;
            int directory_fd_ = -1;
        };

        void append_quoted(NoClobberFile &output, std::string_view value)
        {
            // Fast path for plain ASCII. Everything else goes through the full UTF-8 encoder
            const bool plain =
                std::all_of(value.begin(), value.end(), [](unsigned char c)
                            { return c >= 0x20U && c < 0x80U && c != '"' && c != '\\'; });
            if (plain)
            {
                output.append("\"");
                output.append(value);
                output.append("\"");
            }
            else
            {
                output.append(json_string(value));
            }
        }

        void append_bool(NoClobberFile &output, bool value)
        {
            output.append(value ? "true" : "false");
        }

        void append_string_array(NoClobberFile &output, const std::vector<std::string> &values)
        {
            output.append("[");
            for (std::size_t index = 0; index < values.size(); ++index)
            {
                if (index != 0U)
                    output.append(",");
                append_quoted(output, values[index]);
            }
            output.append("]");
        }

        void append_carrier_array(NoClobberFile &output,
                                  const std::vector<CohortCarrierKey> &values)
        {
            output.append("[");
            for (std::size_t index = 0; index < values.size(); ++index)
            {
                if (index != 0U)
                    output.append(",");
                output.append("{\"individual_id\":");
                append_quoted(output, values[index].individual_id);
                output.append(",\"haplotype_slot\":");
                append_quoted(output, values[index].haplotype_slot);
                output.append("}");
            }
            output.append("]");
        }

        void append_pair_fields(NoClobberFile &output, const Pair &pair)
        {
            output.append("\"pair_id\":");
            append_quoted(output, pair_id(pair));
            output.append(",\"boundaries\":{\"boundary_1_node\":");
            append_quoted(output, pair.first.node);
            output.append(",\"boundary_1_reverse\":");
            append_bool(output, pair.first.reverse);
            output.append(",\"boundary_2_node\":");
            append_quoted(output, pair.second.node);
            output.append(",\"boundary_2_reverse\":");
            append_bool(output, pair.second.reverse);
            output.append("}");
        }

        void append_classifier_binding(NoClobberFile &output)
        {
            // This label has no hash of the program, so do not compare results across classifier changes
            output.append(",\"classifier_binding\":{\"algorithm\":"
                          "\"bubblefinder.haplotype_classification\","
                          "\"parameters\":{\"analysis_unit\":"
                          "\"canonical_oriented_boundary_pair\","
                          "\"carrier_key_fields\":[\"individual_id\","
                          "\"haplotype_slot\"],\"carrier_key_order\":"
                          "\"lexicographic_by_individual_id_then_haplotype_slot\","
                          "\"class_vocabulary\":[\"isobubble\","
                          "\"allobubble\",\"unknown\"],"
                          "\"classification_rule\":\"empty H(a) or empty H(b) "
                          "=> unknown; H(a) == H(b) => isobubble; otherwise "
                          "=> allobubble\",\"support_sets_complete_field\":"
                          "\"support_sets_complete\","
                          "\"support_sets_complete_required\":true,"
                          "\"technical_exclusions_field\":\"technical_exclusions\","
                          "\"unknown_is_class\":true},\"version\":"
                          "\"BF_STATS_CLASSIFIER_BINDING_V1\"}");
        }

        struct ValidSite
        {
            const SiteExportRecord *source = nullptr;
            std::vector<std::string> atoms;
            std::vector<std::string> technical;
            std::vector<CohortCarrierKey> boundary_1_carriers;
            std::vector<CohortCarrierKey> boundary_2_carriers;
        };

        std::vector<ValidSite> validate_sites(const ExportBinding &binding,
                                              const std::vector<SiteExportRecord> &records)
        {
            validate_binding(binding, true);
            std::set<std::string> identifiers;
            std::vector<ValidSite> result;
            result.reserve(records.size());
            for (const auto &record : records)
            {
                export_validate_identifier(record.site_id, "site_id");
                if (!identifiers.insert(record.site_id).second)
                {
                    throw std::invalid_argument("duplicate site_id: " + record.site_id);
                }
                validate_canonical_pair(record.boundaries);
                if (record.haplotype_class != "isobubble" &&
                    record.haplotype_class != "allobubble" && record.haplotype_class != "unknown")
                {
                    throw std::invalid_argument("invalid site haplotype_class: " +
                                                record.haplotype_class);
                }
                if (!record.support_sets_complete)
                {
                    throw std::invalid_argument(
                        "site boundary carrier support sets are incomplete: " + record.site_id);
                }
                auto boundary_1_carriers =
                    canonical_carriers(record.boundary_1_carrier_keys, "boundary_1_carrier_keys",
                                       binding.required_haplotype_slots);
                auto boundary_2_carriers =
                    canonical_carriers(record.boundary_2_carrier_keys, "boundary_2_carrier_keys",
                                       binding.required_haplotype_slots);
                const std::string expected_class =
                    boundary_1_carriers.empty() || boundary_2_carriers.empty() ? "unknown"
                    : boundary_1_carriers == boundary_2_carriers               ? "isobubble"
                                                                               : "allobubble";
                if (record.haplotype_class != expected_class)
                {
                    throw std::invalid_argument("site haplotype_class disagrees with H(a)/H(b): " +
                                                record.site_id);
                }
                auto technical = canonical_strings(record.technical_exclusions,
                                                   "site technical exclusion", false);
                auto atoms = canonical_strings(record.region_atoms, "site region atom", false);
                if (record.complete_region_atoms && atoms.empty())
                {
                    throw std::invalid_argument("complete site provenance has empty region_atoms");
                }
                if (!record.complete_region_atoms && technical.empty())
                {
                    throw std::invalid_argument(
                        "incomplete site provenance lacks technical exclusion");
                }
                if (atoms.empty() && technical.empty())
                {
                    throw std::invalid_argument(
                        "site has neither region atoms nor technical exclusion");
                }
                result.push_back({&record, std::move(atoms), std::move(technical),
                                  std::move(boundary_1_carriers), std::move(boundary_2_carriers)});
            }
            std::sort(result.begin(), result.end(),
                      [](const ValidSite &left, const ValidSite &right)
                      {
                          if (left.source->boundaries < right.source->boundaries)
                              return true;
                          if (right.source->boundaries < left.source->boundaries)
                              return false;
                          return left.source->site_id < right.source->site_id;
                      });
            return result;
        }

        struct ValidNative
        {
            const NativeRegionExportRecord *source = nullptr;
            std::vector<std::string> atoms;
            std::vector<std::string> parents;
            std::vector<std::string> technical;
            bool evidence_complete = false;
        };

        bool strict_subset(const std::vector<std::string> &left,
                           const std::vector<std::string> &right)
        {
            return left.size() < right.size() &&
                   std::includes(right.begin(), right.end(), left.begin(), left.end());
        }

        std::vector<ValidNative>
        validate_natives(const ExportBinding &binding,
                         const std::vector<NativeRegionExportRecord> &records)
        {
            validate_binding(binding, true);
            std::set<std::string> identifiers;
            std::vector<ValidNative> result;
            result.reserve(records.size());
            for (const auto &record : records)
            {
                export_validate_identifier(record.snarl_id, "snarl_id");
                if (!identifiers.insert(record.snarl_id).second)
                {
                    throw std::invalid_argument("duplicate snarl_id: " + record.snarl_id);
                }
                validate_canonical_pair(record.boundaries);
                if (record.complete_region_atoms != record.complete_hierarchy)
                {
                    throw std::invalid_argument(
                        "native region provenance/hierarchy completeness differs: " +
                        record.snarl_id);
                }
                auto atoms = canonical_strings(record.region_atoms, "native region atom", false);
                auto parents = canonical_strings(record.parent_ids, "native parent ID", false);
                auto technical = canonical_strings(record.technical_exclusions,
                                                   "native technical exclusion", false);
                const bool evidence_complete = record.complete_region_atoms;
                if (evidence_complete)
                {
                    if (atoms.empty())
                    {
                        throw std::invalid_argument(
                            "complete native provenance has empty region_atoms: " +
                            record.snarl_id);
                    }
                    if (!technical.empty())
                    {
                        throw std::invalid_argument(
                            "complete native provenance carries a technical exclusion: " +
                            record.snarl_id);
                    }
                }
                else
                {
                    if (technical.empty())
                    {
                        throw std::invalid_argument(
                            "excluded native provenance lacks a technical exclusion: " +
                            record.snarl_id);
                    }
                    if (!atoms.empty() || !parents.empty() || record.depth != 0U)
                    {
                        throw std::invalid_argument(
                            "excluded native provenance must have empty atoms/parents and depth zero: " +
                            record.snarl_id);
                    }
                }
                result.push_back({&record, std::move(atoms), std::move(parents),
                                  std::move(technical), evidence_complete});
            }

            std::map<std::string, std::size_t> by_id;
            for (std::size_t index = 0; index < result.size(); ++index)
            {
                if (result[index].evidence_complete)
                {
                    by_id.emplace(result[index].source->snarl_id, index);
                }
            }
            std::vector<std::size_t> order;
            order.reserve(result.size());
            for (std::size_t index = 0; index < result.size(); ++index)
                if (result[index].evidence_complete)
                    order.push_back(index);
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b)
                      { return result[a].atoms.size() < result[b].atoms.size(); });
            {
                // Use the list of regions that hold the rarest atom, instead of comparing every triple of regions
                std::unordered_map<std::string_view, std::vector<std::size_t>> atom_regions;
                for (auto index : order)
                    for (const auto &atom : result[index].atoms)
                        atom_regions[atom].push_back(index);
                std::vector<std::size_t> minimal;
                for (const auto child : order)
                {
                    std::vector<std::string> expected;
                    const std::vector<std::size_t> *candidates = nullptr;
                    for (const auto &atom : result[child].atoms)
                    {
                        const auto &posting = atom_regions.at(atom);
                        if (!candidates || posting.size() < candidates->size())
                            candidates = &posting;
                    }
                    minimal.clear();
                    for (const auto candidate : *candidates)
                    {
                        if (!strict_subset(result[child].atoms, result[candidate].atoms))
                        {
                            continue;
                        }
                        const bool nonminimal = std::any_of(
                            minimal.begin(), minimal.end(),
                            [&](std::size_t middle) {
                                return strict_subset(result[middle].atoms, result[candidate].atoms);
                            });
                        if (!nonminimal)
                        {
                            minimal.push_back(candidate);
                            expected.push_back(result[candidate].source->snarl_id);
                        }
                    }
                    std::sort(expected.begin(), expected.end());
                    if (result[child].parents != expected)
                    {
                        throw std::invalid_argument(
                            "native parent_ids are not the minimal strict atom-set "
                            "containers for " +
                            result[child].source->snarl_id);
                    }
                    for (const auto &parent : result[child].parents)
                    {
                        if (by_id.count(parent) == 0U)
                        {
                            throw std::invalid_argument("native parent_id does not exist: " +
                                                        parent);
                        }
                    }
                }
            }
            std::sort(order.begin(), order.end(),
                      [&](std::size_t left, std::size_t right)
                      {
                          if (result[left].atoms.size() != result[right].atoms.size())
                          {
                              return result[left].atoms.size() > result[right].atoms.size();
                          }
                          return result[left].source->snarl_id < result[right].source->snarl_id;
                      });
            std::map<std::string, std::uint64_t> computed_depth;
            for (const auto index : order)
            {
                std::uint64_t depth = 0;
                for (const auto &parent : result[index].parents)
                {
                    const auto found = computed_depth.find(parent);
                    if (found == computed_depth.end())
                    {
                        throw std::invalid_argument(
                            "native hierarchy is not a strict containment DAG");
                    }
                    depth = std::max(depth, found->second + 1U);
                }
                if (result[index].source->depth != depth)
                {
                    throw std::invalid_argument("native depth is not the longest root path for " +
                                                result[index].source->snarl_id);
                }
                computed_depth.emplace(result[index].source->snarl_id, depth);
            }
            std::sort(result.begin(), result.end(),
                      [](const ValidNative &left, const ValidNative &right)
                      { return left.source->snarl_id < right.source->snarl_id; });
            return result;
        }

        // Standard traversal ids are kept as their 256 bit value, not a hash. Other ids are compared as full strings
        class ExactTraversalIds
        {
            using CanonicalId = std::array<std::uint64_t, 4>;

            struct CanonicalHash
            {
                std::size_t operator()(const CanonicalId &value) const noexcept
                {
                    std::uint64_t hash = UINT64_C(0x9e3779b97f4a7c15);
                    for (const auto word : value)
                    {
                        hash ^= word + UINT64_C(0x9e3779b97f4a7c15) + (hash << 6U) + (hash >> 2U);
                    }
                    return static_cast<std::size_t>(hash);
                }
            };

            static bool decode(std::string_view value, CanonicalId &result) noexcept
            {
                constexpr std::string_view prefix = "bftrav:";
                if (value.size() != prefix.size() + 64U ||
                    value.compare(0U, prefix.size(), prefix) != 0)
                {
                    return false;
                }
                for (std::size_t word = 0; word < result.size(); ++word)
                {
                    std::uint64_t decoded = 0;
                    for (std::size_t digit = 0; digit < 16U; ++digit)
                    {
                        const char byte = value[prefix.size() + word * 16U + digit];
                        unsigned nibble;
                        if (byte >= '0' && byte <= '9')
                        {
                            nibble = static_cast<unsigned>(byte - '0');
                        }
                        else if (byte >= 'a' && byte <= 'f')
                        {
                            nibble = static_cast<unsigned>(byte - 'a') + 10U;
                        }
                        else
                        {
                            return false;
                        }
                        decoded = (decoded << 4U) | nibble;
                    }
                    result[word] = decoded;
                }
                return true;
            }

            std::unordered_set<CanonicalId, CanonicalHash> canonical_;
            std::set<std::string> generic_;

          public:
            bool insert(const std::string &value)
            {
                CanonicalId decoded;
                if (decode(value, decoded))
                    return canonical_.insert(decoded).second;
                return generic_.insert(value).second;
            }
        };

        void validate_traversal_record(const PairTraversals &record,
                                       ExactTraversalIds &traversal_ids,
                                       bool validate_sequence = true)
        {
            validate_canonical_pair(record.boundaries);
            if (!record.enumeration_complete)
            {
                throw std::invalid_argument(
                    "qualified traversal envelope requires complete enumeration");
            }
            std::set<std::string> haplotypes;
            for (const auto &traversal : record.traversals)
            {
                export_validate_identifier(traversal.traversal_id, "traversal_id");
                export_validate_identifier(traversal.haplotype_id, "haplotype_id");
                if (!traversal_ids.insert(traversal.traversal_id))
                {
                    throw std::invalid_argument("duplicate traversal_id: " +
                                                traversal.traversal_id);
                }
                if (!haplotypes.insert(traversal.haplotype_id).second)
                {
                    throw std::invalid_argument("multiple terminal traversals for haplotype_id: " +
                                                traversal.haplotype_id);
                }
                if (traversal.status == TraversalStatus::Complete)
                {
                    if (traversal.orientation != "canonical" &&
                        traversal.orientation != "reverse_complement")
                    {
                        throw std::invalid_argument("complete traversal has invalid orientation");
                    }
                    if (!traversal.reason.empty())
                    {
                        throw std::invalid_argument("complete traversal unexpectedly has a reason");
                    }
                    if (validate_sequence)
                        (void)json_string(traversal.sequence);
                }
                else
                {
                    export_validate_identifier(traversal.reason, "incomplete traversal reason");
                    if (!traversal.sequence.empty() || !traversal.orientation.empty())
                    {
                        throw std::invalid_argument(
                            "incomplete traversal carries sequence/orientation");
                    }
                }
            }
            if (haplotypes.size() != record.haplotype_path_count)
            {
                throw std::invalid_argument("haplotype_path_count does not equal terminal "
                                            "haplotype record count");
            }
        }

        std::vector<const PairTraversals *>
        validate_traversals(const ExportBinding &binding,
                            const std::vector<PairTraversals> &records)
        {
            validate_binding(binding, false);
            std::set<Pair> pairs;
            ExactTraversalIds traversal_ids;
            std::vector<const PairTraversals *> result;
            result.reserve(records.size());
            for (const auto &record : records)
            {
                if (!pairs.insert(record.boundaries).second)
                {
                    throw std::invalid_argument("duplicate pair_traversals terminal record");
                }
                validate_traversal_record(record, traversal_ids);
                result.push_back(&record);
            }
            std::sort(result.begin(), result.end(),
                      [](const PairTraversals *left, const PairTraversals *right)
                      { return left->boundaries < right->boundaries; });
            return result;
        }

        std::vector<Pair> site_pairs(const std::vector<ValidSite> &records)
        {
            std::vector<Pair> result;
            result.reserve(records.size());
            for (const auto &record : records)
            {
                result.push_back(record.source->boundaries);
            }
            std::sort(result.begin(), result.end());
            result.erase(std::unique(result.begin(), result.end()), result.end());
            return result;
        }

        std::vector<Pair> traversal_pairs(const std::vector<const PairTraversals *> &records)
        {
            std::vector<Pair> result;
            result.reserve(records.size());
            for (const auto *record : records)
            {
                result.push_back(record->boundaries);
            }
            return result;
        }

        void write_sites(NoClobberFile &output, const ExportBinding &binding,
                         const std::vector<ValidSite> &records, const std::vector<Pair> &pairs)
        {
            const std::size_t proven_count = static_cast<std::size_t>(
                std::count_if(records.begin(), records.end(), [](const ValidSite &record)
                              { return record.source->complete_region_atoms; }));
            const std::size_t excluded_count = records.size() - proven_count;
            output.append("{\"record_type\":\"header\",\"schema\":"
                          "\"bubblefinder.stats.sites-jsonl/v1\","
                          "\"dataset_id\":");
            append_quoted(output, binding.dataset_id);
            output.append(",\"producer\":\"BubbleFinder\","
                          "\"biological_release\":");
            append_quoted(output, binding.biological_release);
            output.append(",\"cohort_id\":");
            append_quoted(output, binding.cohort_id);
            output.append(",\"physical_input_id\":");
            append_quoted(output, binding.physical_input_id);
            output.append(",\"candidate_universe\":");
            append_quoted(output, binding.candidate_universe);
            output.append(",\"source_sha256\":");
            append_quoted(output, binding.source_sha256);
            output.append(",\"required_haplotype_slots\":");
            append_string_array(
                output, canonical_required_haplotype_slots(binding.required_haplotype_slots));
            output.append(",\"capabilities\":{\"canonical_pairs\":true,"
                          "\"nontrivial_flags\":true,"
                          "\"region_atom_coverage_complete\":true,"
                          "\"haplotype_classes\":true,"
                          "\"complete_boundary_carrier_support_sets\":true}");
            append_classifier_binding(output);
            output.append(",\"proven_region_atom_record_count\":");
            output.append(std::to_string(proven_count));
            output.append(",\"excluded_region_atom_record_count\":");
            output.append(std::to_string(excluded_count));
            output.append(",\"region_atom_universe_sha256\":");
            append_quoted(output, binding.region_atom_universe_sha256);
            output.append(",\"mapping_sha256\":");
            append_quoted(output, binding.mapping_sha256);
            output.append(",\"pair_universe_sha256\":");
            append_quoted(output, pair_universe_sha256(pairs));
            output.append("}\n");

            for (const auto &valid : records)
            {
                const auto &record = *valid.source;
                output.append("{\"record_type\":\"site\",\"site_id\":");
                append_quoted(output, record.site_id);
                output.append(",");
                append_pair_fields(output, record.boundaries);
                output.append(",\"haplotype_class\":");
                append_quoted(output, record.haplotype_class);
                output.append(",\"nontrivial\":");
                append_bool(output, record.nontrivial);
                if (!record.boundary_convention.empty())
                {
                    output.append(",\"boundary_convention\":");
                    append_quoted(output, record.boundary_convention);
                    if (record.boundary_convention == "directed_walk_states")
                    {
                        output.append(",\"walk_source_is_boundary_1\":");
                        append_bool(output, record.walk_source_is_boundary_1);
                    }
                }
                output.append(",\"region_atoms\":");
                append_string_array(output, valid.atoms);
                output.append(",\"region_atoms_proven\":");
                append_bool(output, record.complete_region_atoms);
                output.append(",\"technical_exclusions\":");
                append_string_array(output, valid.technical);
                output.append(",\"boundary_1_carrier_keys\":");
                append_carrier_array(output, valid.boundary_1_carriers);
                output.append(",\"boundary_2_carrier_keys\":");
                append_carrier_array(output, valid.boundary_2_carriers);
                output.append(",\"support_sets_complete\":true");
                output.append("}\n");
            }
            output.append("{\"record_type\":\"footer\",\"record_count\":");
            output.append(std::to_string(records.size()));
            output.append(",\"canonical_pair_count\":");
            output.append(std::to_string(pairs.size()));
            output.append("}\n");
        }

        void write_natives(NoClobberFile &output, const ExportBinding &binding,
                           const std::vector<ValidNative> &records)
        {
            const std::size_t proven_region_count = static_cast<std::size_t>(
                std::count_if(records.begin(), records.end(), [](const ValidNative &record)
                              { return record.source->complete_region_atoms; }));
            const std::size_t proven_hierarchy_count = static_cast<std::size_t>(
                std::count_if(records.begin(), records.end(), [](const ValidNative &record)
                              { return record.source->complete_hierarchy; }));
            const std::size_t excluded_region_count = records.size() - proven_region_count;
            const std::size_t excluded_hierarchy_count = records.size() - proven_hierarchy_count;
            output.append("{\"record_type\":\"header\",\"schema\":"
                          "\"bubblefinder.stats.native-regions-jsonl/v1\","
                          "\"dataset_id\":");
            append_quoted(output, binding.dataset_id);
            output.append(",\"producer\":\"BubbleFinder\","
                          "\"biological_release\":");
            append_quoted(output, binding.biological_release);
            output.append(",\"cohort_id\":");
            append_quoted(output, binding.cohort_id);
            output.append(",\"physical_input_id\":");
            append_quoted(output, binding.physical_input_id);
            output.append(",\"candidate_universe\":");
            append_quoted(output, binding.candidate_universe);
            output.append(",\"source_sha256\":");
            append_quoted(output, binding.source_sha256);
            output.append(",\"required_haplotype_slots\":");
            append_string_array(
                output, canonical_required_haplotype_slots(binding.required_haplotype_slots));
            output.append(",\"capabilities\":{\"canonical_pairs\":true,"
                          "\"region_atom_coverage_complete\":true,"
                          "\"hierarchy_coverage_complete\":true},"
                          "\"proven_region_atom_record_count\":");
            output.append(std::to_string(proven_region_count));
            output.append(",\"excluded_region_atom_record_count\":");
            output.append(std::to_string(excluded_region_count));
            output.append(",\"proven_hierarchy_record_count\":");
            output.append(std::to_string(proven_hierarchy_count));
            output.append(",\"excluded_hierarchy_record_count\":");
            output.append(std::to_string(excluded_hierarchy_count));
            output.append(",\"region_atom_universe_sha256\":");
            append_quoted(output, binding.region_atom_universe_sha256);
            output.append("}\n");

            for (const auto &valid : records)
            {
                const auto &record = *valid.source;
                output.append("{\"record_type\":\"snarl\",\"snarl_id\":");
                append_quoted(output, record.snarl_id);
                output.append(",");
                append_pair_fields(output, record.boundaries);
                output.append(",\"region_atoms\":");
                append_string_array(output, valid.atoms);
                output.append(",\"region_atoms_proven\":");
                append_bool(output, record.complete_region_atoms);
                output.append(",\"depth\":");
                output.append(std::to_string(record.depth));
                output.append(",\"parent_ids\":");
                append_string_array(output, valid.parents);
                output.append(",\"hierarchy_proven\":");
                append_bool(output, record.complete_hierarchy);
                output.append(",\"technical_exclusions\":");
                append_string_array(output, valid.technical);
                output.append("}\n");
            }
            output.append("{\"record_type\":\"footer\",\"record_count\":");
            output.append(std::to_string(records.size()));
            output.append(",\"snarl_count\":");
            output.append(std::to_string(records.size()));
            output.append("}\n");
        }

        void write_traversal_header(NoClobberFile &output, const ExportBinding &binding,
                                    const std::vector<Pair> &pairs)
        {
            output.append("{\"record_type\":\"header\",\"schema\":"
                          "\"bubblefinder.stats.haplotype-traversals-jsonl/v1\","
                          "\"dataset_id\":");
            append_quoted(output, binding.dataset_id);
            output.append(",\"producer\":\"BubbleFinder\","
                          "\"biological_release\":");
            append_quoted(output, binding.biological_release);
            output.append(",\"cohort_id\":");
            append_quoted(output, binding.cohort_id);
            output.append(",\"physical_input_id\":");
            append_quoted(output, binding.physical_input_id);
            output.append(",\"candidate_universe\":");
            append_quoted(output, binding.candidate_universe);
            output.append(",\"source_sha256\":");
            append_quoted(output, binding.source_sha256);
            output.append(",\"required_haplotype_slots\":");
            append_string_array(
                output, canonical_required_haplotype_slots(binding.required_haplotype_slots));
            output.append(",\"capabilities\":{\"canonical_pairs\":true,"
                          "\"haplotype_paths_present\":true,"
                          "\"all_haplotype_paths_enumerated\":true,"
                          "\"complete_traversals_between_boundaries\":true,"
                          "\"per_pair_terminal_records\":true},"
                          "\"pair_universe_sha256\":");
            append_quoted(output, pair_universe_sha256(pairs));
            output.append("}\n");
        }

        void write_traversal_record(NoClobberFile &output, const PairTraversals *source)
        {
            output.append("{\"record_type\":\"pair_traversals\",");
            append_pair_fields(output, source->boundaries);
            output.append(",\"enumeration_complete\":true,"
                          "\"haplotype_path_count\":");
            output.append(std::to_string(source->haplotype_path_count));
            output.append(",\"traversals\":[");
            for (std::size_t index = 0; index < source->traversals.size(); ++index)
            {
                if (index != 0U)
                    output.append(",");
                const auto &record = source->traversals[index];
                output.append("{\"traversal_id\":");
                append_quoted(output, record.traversal_id);
                output.append(",\"haplotype_id\":");
                append_quoted(output, record.haplotype_id);
                output.append(",\"status\":");
                append_quoted(output, traversal_status_name(record.status));
                if (record.status == TraversalStatus::Complete)
                {
                    output.append(",\"sequence\":");
                    append_quoted(output, record.sequence);
                    output.append(",\"orientation\":");
                    append_quoted(output, record.orientation);
                }
                else
                {
                    output.append(",\"reason\":");
                    append_quoted(output, record.reason);
                }
                output.append("}");
            }
            output.append("]}\n");
        }

        void write_traversal_footer(NoClobberFile &output, std::size_t record_count,
                                    std::size_t pair_count)
        {
            output.append("{\"record_type\":\"footer\",\"record_count\":");
            output.append(std::to_string(record_count));
            output.append(",\"canonical_pair_count\":");
            output.append(std::to_string(pair_count));
            output.append("}\n");
        }

        void write_traversals(NoClobberFile &output, const ExportBinding &binding,
                              const std::vector<const PairTraversals *> &records,
                              const std::vector<Pair> &pairs)
        {
            write_traversal_header(output, binding, pairs);
            for (const auto *record : records)
                write_traversal_record(output, record);
            write_traversal_footer(output, records.size(), pairs.size());
        }

        void maybe_inject_failure(const ExportTestHooks &hooks, std::uint32_t member)
        {
            if (hooks.fail_before_member == member)
            {
                throw std::runtime_error(
                    "injected stats export grouped-publication failure before member " +
                    std::to_string(member));
            }
        }

        JsonlPublication write_export_receipt_no_clobber(
            const std::filesystem::path &path, const ExportBinding &binding,
            const ExportBundleNames &bundle_names, const JsonlPublication &sites,
            const JsonlPublication &natives, const JsonlPublication &traversals,
            std::string_view pair_universe_sha256_value)
        {
            NoClobberFile output(path);
            output.append("{\"schema\":\"bubblefinder.stats.export-receipt/v1\","
                          "\"status\":\"PASS\",\"dataset_id\":");
            append_quoted(output, binding.dataset_id);
            output.append(",\"biological_release\":");
            append_quoted(output, binding.biological_release);
            output.append(",\"cohort_id\":");
            append_quoted(output, binding.cohort_id);
            output.append(",\"physical_input_id\":");
            append_quoted(output, binding.physical_input_id);
            output.append(",\"candidate_universe\":");
            append_quoted(output, binding.candidate_universe);
            output.append(",\"source_sha256\":");
            append_quoted(output, binding.source_sha256);
            output.append(",\"required_haplotype_slots\":");
            append_string_array(
                output, canonical_required_haplotype_slots(binding.required_haplotype_slots));
            output.append(",\"region_atom_universe_sha256\":");
            append_quoted(output, binding.region_atom_universe_sha256);
            output.append(",\"mapping_sha256\":");
            append_quoted(output, binding.mapping_sha256);
            output.append(",\"pair_universe_sha256\":");
            append_quoted(output, pair_universe_sha256_value);
            output.append(",\"atomic_publication\":"
                          "\"renameat2_noreplace_directory\",\"files\":[");

            const JsonlPublication *publications[] = {&sites, &natives, &traversals};
            const std::string *names[] = {&bundle_names.sites, &bundle_names.native_regions,
                                          &bundle_names.haplotype_traversals};
            for (std::size_t index = 0; index < 3U; ++index)
            {
                if (index != 0U)
                    output.append(",");
                output.append("{\"name\":");
                append_quoted(output, *names[index]);
                output.append(",\"sha256\":");
                append_quoted(output, publications[index]->sha256);
                output.append(",\"bytes\":");
                output.append(std::to_string(publications[index]->bytes));
                output.append(",\"record_count\":");
                output.append(std::to_string(publications[index]->record_count));
                output.append("}");
            }
            output.append("]}\n");
            return output.publish(1U, sites.canonical_pair_count);
        }

    }

    JsonlPublication write_sites_jsonl_no_clobber(const std::filesystem::path &path,
                                                  const ExportBinding &binding,
                                                  const std::vector<SiteExportRecord> &records)
    {
        const auto valid = validate_sites(binding, records);
        const auto pairs = site_pairs(valid);
        NoClobberFile output(path);
        write_sites(output, binding, valid, pairs);
        return output.publish(records.size(), pairs.size());
    }

    JsonlPublication
    write_native_regions_jsonl_no_clobber(const std::filesystem::path &path,
                                          const ExportBinding &binding,
                                          const std::vector<NativeRegionExportRecord> &records)
    {
        const auto valid = validate_natives(binding, records);
        NoClobberFile output(path);
        write_natives(output, binding, valid);
        return output.publish(records.size(), records.size());
    }

    JsonlPublication
    write_haplotype_traversals_jsonl_no_clobber(const std::filesystem::path &path,
                                                const ExportBinding &binding,
                                                const std::vector<PairTraversals> &records)
    {
        const auto valid = validate_traversals(binding, records);
        const auto pairs = traversal_pairs(valid);
        NoClobberFile output(path);
        write_traversals(output, binding, valid, pairs);
        return output.publish(records.size(), pairs.size());
    }

    ExportBundlePublication write_export_bundle_no_clobber(
        const std::filesystem::path &output_directory, const std::filesystem::path &staging_parent,
        const ExportBinding &binding, const ExportBundleNames &names,
        const std::vector<SiteExportRecord> &sites,
        const std::vector<NativeRegionExportRecord> &native_regions,
        const std::vector<PairTraversals> &haplotype_traversals, const ExportTestHooks &test_hooks)
    {
        if (test_hooks.fail_before_member > 4U)
        {
            throw std::invalid_argument("stats export failure-injection member must be in 0..4");
        }
        std::set<std::string> member_names;
        for (const auto *name :
             {&names.sites, &names.native_regions, &names.haplotype_traversals, &names.receipt})
        {
            export_validate_identifier(*name, "bundle member filename");
            const std::filesystem::path path(*name);
            if (path.has_parent_path() || path.filename().string() != *name || *name == "." ||
                *name == ".." || name->find('\\') != std::string::npos ||
                name->find('\0') != std::string::npos || !member_names.insert(*name).second)
            {
                throw std::invalid_argument("bundle members must be distinct single filenames");
            }
        }
        preflight_absent(output_directory);

        // Check everything before creating any temporary directory
        const auto valid_sites = validate_sites(binding, sites);
        (void)validate_natives(binding, native_regions);
        const auto valid_traversals = validate_traversals(binding, haplotype_traversals);
        const auto site_subjects = site_pairs(valid_sites);
        const auto traversal_subjects = traversal_pairs(valid_traversals);
        if (site_subjects != traversal_subjects)
        {
            throw std::invalid_argument("site/traversal canonical pair universes differ");
        }
        const std::string pair_universe = pair_universe_sha256(site_subjects);

        AtomicBundleDirectory bundle(output_directory, staging_parent);
        const auto temporary = bundle.temporary_path();
        ExportBundlePublication result;
        result.output_directory = output_directory;

        maybe_inject_failure(test_hooks, 1U);
        result.sites = write_sites_jsonl_no_clobber(temporary / names.sites, binding, sites);

        maybe_inject_failure(test_hooks, 2U);
        result.native_regions = write_native_regions_jsonl_no_clobber(
            temporary / names.native_regions, binding, native_regions);

        maybe_inject_failure(test_hooks, 3U);
        result.haplotype_traversals = write_haplotype_traversals_jsonl_no_clobber(
            temporary / names.haplotype_traversals, binding, haplotype_traversals);

        maybe_inject_failure(test_hooks, 4U);
        result.receipt = write_export_receipt_no_clobber(
            temporary / names.receipt, binding, names, result.sites, result.native_regions,
            result.haplotype_traversals, pair_universe);

        bundle.publish();
        result.sites.path = output_directory / names.sites;
        result.native_regions.path = output_directory / names.native_regions;
        result.haplotype_traversals.path = output_directory / names.haplotype_traversals;
        result.receipt.path = output_directory / names.receipt;
        return result;
    }

    ExportBundlePublication write_export_bundle_streamed_no_clobber(
        const std::filesystem::path &output_directory, const std::filesystem::path &staging_parent,
        const ExportBinding &binding, const ExportBundleNames &names,
        const std::vector<SiteExportRecord> &sites,
        const std::vector<NativeRegionExportRecord> &native_regions,
        const PairTraversalProducer &produce, const std::function<void()> &before_commit,
        const ExportTestHooks &test_hooks)
    {
        if (!produce)
            throw std::invalid_argument("traversal producer is required");
        if (test_hooks.fail_before_member > 4U)
            throw std::invalid_argument("stats export failure-injection member must be in 0..4");
        std::set<std::string> member_names;
        for (const auto *name :
             {&names.sites, &names.native_regions, &names.haplotype_traversals, &names.receipt})
        {
            export_validate_identifier(*name, "bundle member filename");
            const std::filesystem::path path(*name);
            if (path.has_parent_path() || path.filename().string() != *name || *name == "." ||
                *name == ".." || name->find('\\') != std::string::npos ||
                name->find('\0') != std::string::npos || !member_names.insert(*name).second)
                throw std::invalid_argument("bundle members must be distinct single filenames");
        }
        preflight_absent(output_directory);
        validate_binding(binding, true);
        AtomicBundleDirectory bundle(output_directory, staging_parent);
        const auto temporary = bundle.temporary_path();
        ExportBundlePublication result;
        result.output_directory = output_directory;
        std::vector<Pair> pairs;
        // Check and write the sites in their own scope, so their copies are freed before the big sequence part
        maybe_inject_failure(test_hooks, 1U);
        {
            const auto valid = validate_sites(binding, sites);
            pairs = site_pairs(valid);
            NoClobberFile output(temporary / names.sites);
            write_sites(output, binding, valid, pairs);
            result.sites = output.publish(sites.size(), pairs.size());
        }
        maybe_inject_failure(test_hooks, 2U);
        result.native_regions = write_native_regions_jsonl_no_clobber(
            temporary / names.native_regions, binding, native_regions);

        maybe_inject_failure(test_hooks, 3U);
        {
            NoClobberFile output(temporary / names.haplotype_traversals);
            write_traversal_header(output, binding, pairs);
            ExactTraversalIds traversal_ids; // ids must be unique across pairs
            std::size_t count = 0;
            produce(
                [&](PairTraversals &&record)
                {
                    if (count >= pairs.size() || !(record.boundaries == pairs[count]))
                        throw std::invalid_argument(
                            "streamed site/traversal canonical pair order or universe differs");
                    // Any bad record stops the whole export, so no partial files are written
                    validate_traversal_record(record, traversal_ids, false);
                    write_traversal_record(output, &record);
                    ++count;
                });
            if (count != pairs.size())
                throw std::invalid_argument(
                    "streamed site/traversal canonical pair universes differ");
            write_traversal_footer(output, count, pairs.size());
            result.haplotype_traversals = output.publish(count, pairs.size());
        }
        maybe_inject_failure(test_hooks, 4U);
        result.receipt = write_export_receipt_no_clobber(
            temporary / names.receipt, binding, names, result.sites, result.native_regions,
            result.haplotype_traversals, pair_universe_sha256(pairs));
        if (before_commit)
            before_commit();
        bundle.publish();
        result.sites.path = output_directory / names.sites;
        result.native_regions.path = output_directory / names.native_regions;
        result.haplotype_traversals.path = output_directory / names.haplotype_traversals;
        result.receipt.path = output_directory / names.receipt;
        return result;
    }

}

// Builds the index that gives the class (isobubble, allobubble or unknown) of each pair
// of bubble ends, writes it to a file and checks it.
namespace bubblefinder::stats::class_index_v2
{
    namespace
    {
        using Key = std::pair<std::string, std::string>;
        void require(bool condition, const char *message)
        {
            if (!condition)
                throw std::invalid_argument(message);
        }
        void valid_carrier(const std::string &sample, const std::string &haplotype)
        {
            require(!sample.empty() && sample != "." && sample != "*" && !haplotype.empty(),
                    "class index v2: incomplete source carrier identity");
        }
        void bytes(std::FILE *output, const void *data, std::size_t size)
        {
            const auto *cursor = static_cast<const unsigned char *>(data);
            while (size != 0)
            {
                const auto count = std::fwrite(cursor, 1, size, output);
                if (count == 0)
                    throw std::runtime_error("class index v2: output write failed");
                cursor += count;
                size -= count;
            }
        }
        void byte(std::FILE *output, std::uint8_t value)
        {
            bytes(output, &value, 1);
        }
        void varuint(std::FILE *output, std::uint64_t value)
        {
            std::array<std::uint8_t, 10> encoded{};
            std::size_t size = 0;
            while (value >= 0x80u)
            {
                encoded[size++] = static_cast<std::uint8_t>(value) | 0x80u;
                value >>= 7u;
            }
            encoded[size++] = static_cast<std::uint8_t>(value);
            bytes(output, encoded.data(), size);
        }
        void string(std::FILE *output, const std::string &value)
        {
            varuint(output, value.size());
            bytes(output, value.data(), value.size());
        }
    }

    void validate_index(const Index &index)
    {
        const auto selection = static_cast<std::uint8_t>(index.selection);
        require(selection >= 1 && selection <= 3, "class index v2: invalid selection");
        require(index.excluded_source_path_count <= index.source_path_count,
                "class index v2: excluded physical path count exceeds source count");
        require(index.carriers.size() <= index.source_path_count,
                "class index v2: carrier count exceeds physical path count");
        for (std::size_t i = 0; i < index.carriers.size(); ++i)
        {
            const auto &carrier = index.carriers[i];
            valid_carrier(carrier.sample, carrier.haplotype);
            if (i != 0)
            {
                const auto &previous = index.carriers[i - 1];
                require(Key{previous.sample, previous.haplotype} <
                            Key{carrier.sample, carrier.haplotype},
                        "class index v2: noncanonical carrier table");
            }
        }
        require(index.source_path_count == 0 || !index.carriers.empty(),
                "class index v2: physical paths require source carriers");
        require(index.endpoints.size() <= (std::numeric_limits<std::uint64_t>::max() >> 1u),
                "class index v2: endpoint IDs cannot be packed");
        std::set<std::string> names;
        for (const auto &endpoint : index.endpoints)
        {
            require(!endpoint.name.empty() && names.insert(endpoint.name).second,
                    "class index v2: empty or duplicate endpoint name");
            std::uint64_t previous = 0;
            for (std::size_t i = 0; i < endpoint.carriers.size(); ++i)
            {
                const auto id = endpoint.carriers[i];
                require(id < index.carriers.size() && (i == 0 || previous < id),
                        "class index v2: invalid carrier posting");
                previous = id;
            }
            require(endpoint.carriers.size() <=
                        index.source_path_count - index.excluded_source_path_count,
                    "class index v2: support exceeds eligible physical path count");
        }
        // Keep repeated endpoints. Removing them would hide a change in the factor list
        std::vector<std::uint8_t> high_orientations(index.endpoints.size(), 0);
        for (const auto &clique : index.native_cliques)
        {
            require(clique.kind == FactorKind::NativeSnarl && clique.sides.size() >= 2,
                    "class index v2: invalid native factor");
            for (const auto side : clique.sides)
            {
                const auto endpoint = side >> 1u;
                require(endpoint < index.endpoints.size(),
                        "class index v2: unknown native endpoint");
                if (clique.sides.size() > 2)
                {
                    const auto mask = static_cast<std::uint8_t>(1u << (side & 1u));
                    require((high_orientations[endpoint] & mask) == 0,
                            "class index v2: high-arity factors reuse an oriented endpoint");
                    high_orientations[endpoint] |= mask;
                }
            }
            for (const auto &exception : clique.trivial_pairs)
                require(exception.first < clique.sides.size() &&
                            exception.second < clique.sides.size() &&
                            exception.first != exception.second,
                        "class index v2: invalid occurrence-level trivial exception");
        }
        for (const auto &pair : index.raw_pairs)
            require(pair.kind == FactorKind::RawSeparatorCandidate && (pair.first_side & 1u) == 0 &&
                        (pair.second_side & 1u) == 0 &&
                        (pair.first_side >> 1u) < index.endpoints.size() &&
                        (pair.second_side >> 1u) < index.endpoints.size() &&
                        pair.first_side != pair.second_side,
                    "class index v2: invalid raw separator factor");
    }

    Index build_index(const std::vector<provenance::source::Path> &paths, const Factors &factors,
                      Selection selection, bool include_trivial)
    {
        Index result;
        result.selection = selection;
        result.include_trivial = include_trivial;
        result.source_path_count = paths.size();
        std::map<Key, std::uint64_t> carrier_ids;
        std::set<std::uint64_t> physical_ordinals;
        for (const auto &path : paths)
        {
            valid_carrier(path.sample, path.haplotype);
            require(path.source_record_ordinal != 0 &&
                        physical_ordinals.insert(path.source_record_ordinal).second,
                    "class index v2: missing or duplicate physical source ordinal");
            carrier_ids.emplace(Key{path.sample, path.haplotype}, 0);
            if (!path.eligible)
                ++result.excluded_source_path_count;
        }
        for (auto &item : carrier_ids)
        {
            item.second = result.carriers.size();
            result.carriers.push_back({item.first.first, item.first.second});
        }
        std::map<std::string, std::uint64_t> endpoint_ids;
        const auto register_side = [&](const NamedSide &side)
        {
            require(!side.name.empty(), "class index v2: empty candidate name");
            endpoint_ids.emplace(side.name, 0);
        };
        for (const auto &clique : factors.native_cliques)
            for (const auto &side : clique.sides)
                register_side(side);
        for (const auto &pair : factors.raw_pairs)
        {
            register_side(pair.first);
            register_side(pair.second);
        }
        require(endpoint_ids.size() <= (std::numeric_limits<std::uint64_t>::max() >> 1u),
                "class index v2: endpoint IDs cannot be packed");
        for (auto &item : endpoint_ids)
        {
            item.second = result.endpoints.size();
            result.endpoints.push_back({item.first, {}});
        }
        const auto pack = [&](const NamedSide &side)
        { return (endpoint_ids.at(side.name) << 1u) | static_cast<std::uint64_t>(side.reverse); };
        for (const auto &source : factors.native_cliques)
        {
            Clique clique;
            clique.kind = source.kind;
            clique.default_nontrivial = source.default_nontrivial;
            clique.trivial_pairs = source.trivial_pairs;
            for (const auto &side : source.sides)
                clique.sides.push_back(pack(side));
            result.native_cliques.push_back(std::move(clique));
        }
        for (const auto &source : factors.raw_pairs)
            result.raw_pairs.push_back({source.kind, pack(source.first), pack(source.second)});
        for (const auto &path : paths)
        {
            if (!path.eligible)
                continue;
            const auto carrier = carrier_ids.at(Key{path.sample, path.haplotype});
            for (const auto &step : path.endpoints)
            {
                require(!step.name.empty(), "class index v2: empty eligible source step");
                const auto endpoint = endpoint_ids.find(step.name);
                if (endpoint != endpoint_ids.end())
                {
                    auto &postings = result.endpoints[endpoint->second].carriers;
                    if (postings.empty() || postings.back() != carrier)
                        postings.push_back(carrier);
                }
            }
        }
        for (auto &endpoint : result.endpoints)
        {
            auto &postings = endpoint.carriers;
            std::sort(postings.begin(), postings.end());
            postings.erase(std::unique(postings.begin(), postings.end()), postings.end());
        }
        validate_index(result);
        return result;
    }

    void write_index(std::FILE *output, const Index &index)
    {
        require(output != nullptr, "class index v2: null output");
        validate_index(index);
        constexpr std::array<char, 8> magic{{'B', 'F', 'P', 'A', 'I', 'R', '\0', '\2'}};
        bytes(output, magic.data(), magic.size());
        byte(output, static_cast<std::uint8_t>(index.selection));
        byte(output, index.include_trivial ? 1u : 0u);
        varuint(output, index.source_path_count);
        varuint(output, index.excluded_source_path_count);
        varuint(output, index.carriers.size());
        for (const auto &carrier : index.carriers)
        {
            string(output, carrier.sample);
            string(output, carrier.haplotype);
        }
        varuint(output, index.endpoints.size());
        for (const auto &endpoint : index.endpoints)
        {
            string(output, endpoint.name);
            varuint(output, endpoint.carriers.size());
            std::uint64_t previous = 0;
            for (std::size_t i = 0; i < endpoint.carriers.size(); ++i)
            {
                const auto id = endpoint.carriers[i];
                varuint(output, i == 0 ? id : id - previous);
                previous = id;
            }
        }
        varuint(output, index.native_cliques.size());
        for (const auto &clique : index.native_cliques)
        {
            byte(output, static_cast<std::uint8_t>(clique.kind));
            byte(output, clique.default_nontrivial ? 1u : 0u);
            varuint(output, clique.sides.size());
            for (const auto side : clique.sides)
                varuint(output, side);
            varuint(output, clique.trivial_pairs.size());
            for (const auto &exception : clique.trivial_pairs)
            {
                varuint(output, exception.first);
                varuint(output, exception.second);
            }
        }
        varuint(output, index.raw_pairs.size());
        for (const auto &pair : index.raw_pairs)
        {
            byte(output, static_cast<std::uint8_t>(pair.kind));
            varuint(output, pair.first_side);
            varuint(output, pair.second_side);
        }
    }

    SupportClass classify_pair(const Index &index, std::uint64_t first, std::uint64_t second)
    {
        validate_index(index);
        require(first < index.endpoints.size() && second < index.endpoints.size() &&
                    first != second,
                "class index v2: invalid query endpoints");
        const auto &a = index.endpoints[first].carriers;
        const auto &b = index.endpoints[second].carriers;
        if (a.empty() || b.empty())
            return SupportClass::Unknown;
        return a == b ? SupportClass::Iso : SupportClass::Allo;
    }

    namespace
    {
        using BarePair = std::pair<std::uint64_t, std::uint64_t>;
        using ClassTally = std::array<std::uint64_t, 3>;
        constexpr auto no_membership = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t count_add(std::uint64_t a, std::uint64_t b)
        {
            if (a > std::numeric_limits<std::uint64_t>::max() - b)
                throw std::overflow_error("class index v2: class count overflow");
            return a + b;
        }
        std::uint64_t count_mul(std::uint64_t a, std::uint64_t b)
        {
            if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
                throw std::overflow_error("class index v2: occurrence product overflow");
            return a * b;
        }
        std::uint64_t count_choose_two(std::uint64_t n)
        {
            return n < 2 ? 0 : count_mul(n % 2 ? n : n / 2, n % 2 ? (n - 1) / 2 : n - 1);
        }
        BarePair bare_pair(std::uint64_t a, std::uint64_t b)
        {
            return {std::min(a, b), std::max(a, b)};
        }
        template <class T> void sort_unique(std::vector<T> &values)
        {
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()), values.end());
        }
        void subtract_tally(ClassTally &target, const ClassTally &value)
        {
            for (std::size_t i = 0; i < target.size(); ++i)
            {
                if (target[i] < value[i])
                    throw std::logic_error("class index v2: class count underflow");
                target[i] -= value[i];
            }
        }
        struct CountClique
        {
            std::vector<std::uint64_t> endpoints;
            std::vector<BarePair> exclusions;
        };
        CountClique summarize_clique(const Clique &clique, bool include_trivial)
        {
            CountClique summary;
            if (!include_trivial && !clique.default_nontrivial)
                return summary;
            for (auto side : clique.sides)
                summary.endpoints.push_back(side >> 1u);
            std::sort(summary.endpoints.begin(), summary.endpoints.end());
            std::vector<std::uint64_t> multiplicities;
            for (std::size_t i = 0; i < summary.endpoints.size();)
            {
                auto end = i + 1;
                while (end < summary.endpoints.size() &&
                       summary.endpoints[end] == summary.endpoints[i])
                    ++end;
                multiplicities.push_back(end - i);
                i = end;
            }
            summary.endpoints.erase(std::unique(summary.endpoints.begin(), summary.endpoints.end()),
                                    summary.endpoints.end());
            if (include_trivial)
                return summary;
            std::vector<BarePair> positions = clique.trivial_pairs;
            for (auto &pair : positions)
                pair = bare_pair(pair.first, pair.second);
            sort_unique(positions);
            std::vector<BarePair> exceptions;
            exceptions.reserve(positions.size());
            for (auto pair : positions)
            {
                const auto a = clique.sides[pair.first] >> 1u, b = clique.sides[pair.second] >> 1u;
                if (a != b)
                    exceptions.push_back(bare_pair(a, b));
            }
            std::sort(exceptions.begin(), exceptions.end());
            for (std::size_t i = 0; i < exceptions.size();)
            {
                auto end = i + 1;
                while (end < exceptions.size() && exceptions[end] == exceptions[i])
                    ++end;
                const auto a = std::lower_bound(summary.endpoints.begin(), summary.endpoints.end(),
                                                exceptions[i].first) -
                               summary.endpoints.begin();
                const auto b = std::lower_bound(summary.endpoints.begin(), summary.endpoints.end(),
                                                exceptions[i].second) -
                               summary.endpoints.begin();
                if (end - i == count_mul(multiplicities[a], multiplicities[b]))
                    summary.exclusions.push_back(exceptions[i]);
                i = end;
            }
            return summary;
        }
    }

    // Count classes without listing every pair of a clique.
    // Group endpoints with the same haplotype set, correct overlaps of big factors, then add loose pairs
    SupportClassCounts count_classes(const Index &index)
    {
        validate_index(index);
        std::vector<std::uint64_t> order(index.endpoints.size()), profiles(order.size());
        for (std::size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        std::sort(order.begin(), order.end(), [&](auto a, auto b)
                  { return index.endpoints[a].carriers < index.endpoints[b].carriers; });
        std::uint64_t next = 0;
        for (std::size_t i = 0; i < order.size(); ++i)
        {
            if (i && index.endpoints[order[i - 1]].carriers != index.endpoints[order[i]].carriers)
                ++next;
            profiles[order[i]] = next;
        }
        const auto support = [&](BarePair pair) -> std::size_t
        {
            if (index.endpoints[pair.first].carriers.empty() ||
                index.endpoints[pair.second].carriers.empty())
                return 0;
            return profiles[pair.first] == profiles[pair.second] ? 1 : 2;
        };
        const auto set_counts = [&](const std::vector<std::uint64_t> &endpoints)
        {
            std::vector<std::uint64_t> nonempty;
            nonempty.reserve(endpoints.size());
            for (auto e : endpoints)
                if (!index.endpoints[e].carriers.empty())
                    nonempty.push_back(profiles[e]);
            std::sort(nonempty.begin(), nonempty.end());
            std::uint64_t iso = 0;
            for (std::size_t i = 0; i < nonempty.size();)
            {
                auto end = i + 1;
                while (end < nonempty.size() && nonempty[end] == nonempty[i])
                    ++end;
                iso = count_add(iso, count_choose_two(end - i));
                i = end;
            }
            const auto known = count_choose_two(nonempty.size());
            return ClassTally{{count_choose_two(endpoints.size()) - known, iso, known - iso}};
        };
        const auto decrement = [&](ClassTally &counts, BarePair pair)
        {
            auto &count = counts[support(pair)];
            if (!count)
                throw std::logic_error("class index v2: exclusion underflow");
            --count;
        };
        ClassTally counts{};
        std::vector<CountClique> high;
        std::vector<std::array<std::uint64_t, 2>> memberships(index.endpoints.size(),
                                                              {{no_membership, no_membership}});
        std::vector<BarePair> sparse;
        for (const auto &clique : index.native_cliques)
        {
            auto summary = summarize_clique(clique, index.include_trivial);
            if (summary.endpoints.size() < 2)
                continue;
            if (clique.sides.size() == 2)
            {
                const auto pair = bare_pair(summary.endpoints[0], summary.endpoints[1]);
                if (!std::binary_search(summary.exclusions.begin(), summary.exclusions.end(), pair))
                    sparse.push_back(pair);
                continue;
            }
            auto own = set_counts(summary.endpoints);
            for (auto pair : summary.exclusions)
                decrement(own, pair);
            for (std::size_t i = 0; i < counts.size(); ++i)
                counts[i] = count_add(counts[i], own[i]);
            for (auto e : summary.endpoints)
            {
                auto &m = memberships[e];
                if (m[0] == no_membership)
                    m[0] = high.size();
                else if (m[1] == no_membership)
                    m[1] = high.size();
                else
                    throw std::logic_error(
                        "class index v2: endpoint belongs to more than two high factors");
            }
            high.push_back(std::move(summary));
        }
        std::map<BarePair, std::vector<std::uint64_t>> overlaps;
        for (std::size_t e = 0; e < memberships.size(); ++e)
        {
            const auto &m = memberships[e];
            if (m[1] != no_membership)
                overlaps[{m[0], m[1]}].push_back(e);
        }
        std::map<BarePair, std::vector<BarePair>> overlap_exclusions;
        for (const auto &summary : high)
            for (auto pair : summary.exclusions)
            {
                const auto &m = memberships[pair.first];
                if (m[1] != no_membership && m == memberships[pair.second])
                    overlap_exclusions[{m[0], m[1]}].push_back(pair);
            }
        for (const auto &group : overlaps)
        {
            auto duplicate = set_counts(group.second);
            auto &exclusions = overlap_exclusions[group.first];
            sort_unique(exclusions);
            for (auto pair : exclusions)
                decrement(duplicate, pair);
            subtract_tally(counts, duplicate);
        }
        for (const auto &pair : index.raw_pairs)
            sparse.push_back(bare_pair(pair.first_side >> 1u, pair.second_side >> 1u));
        sort_unique(sparse);
        for (auto pair : sparse)
        {
            bool covered = false;
            for (auto a : memberships[pair.first])
            {
                if (a == no_membership)
                    continue;
                for (auto b : memberships[pair.second])
                    if (a == b && !std::binary_search(high[a].exclusions.begin(),
                                                      high[a].exclusions.end(), pair))
                        covered = true;
            }
            if (!covered)
                counts[support(pair)] = count_add(counts[support(pair)], 1);
        }
        if (index.selection == Selection::Iso)
            counts[0] = counts[2] = 0;
        if (index.selection == Selection::Allo)
            counts[0] = counts[1] = 0;
        return {counts[1], counts[2], counts[0]};
    }

}
