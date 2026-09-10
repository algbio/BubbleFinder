// Provenance of bubbles, which haplotype paths go through each bubble, from reading the paths to the exported
// JSONL records.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>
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
