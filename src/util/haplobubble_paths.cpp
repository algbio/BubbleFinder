// Reads the haplotype paths from GFA and GBZ files for the haplobubble steps.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <gbwt/support.h>
#include <gbwtgraph/gbz.h>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>

#include "util/haplobubble.hpp"
#include "io/partitioned_input.hpp"

// Turns the input paths into steps over links and nodes for the haplotype index.
namespace haplobubble
{
    namespace
    {

        using Fields = std::vector<std::string>;

        // Private to this reader. Step separators and graph links are kept only for checks
        struct SegmentRecord
        {
            std::string name;
            std::uint64_t name_id = 0;
            std::size_t line = 0;
        };

        struct LinkRecord
        {
            std::string from;
            std::string to;
            std::uint64_t from_id = 0;
            std::uint64_t to_id = 0;
            bool from_reverse = false;
            bool to_reverse = false;
            bool zero_overlap = false;
        };

        struct GfaTopology
        {
            std::vector<SegmentRecord> segments;
            std::vector<LinkRecord> links;
        };

        struct ParsedSteps
        {
            std::vector<Endpoint> endpoints;
            // One comma or semicolon between each pair of P steps, empty for W lines
            std::vector<char> separators;
        };

        struct ParsedPathRecord
        {
            Path path;
            ParsedSteps p_steps;
            std::vector<std::uint64_t> endpoint_ids;
            std::size_t transition_begin = 0;
            bool is_w = false;
            std::size_t line = 0;
        };

        struct ParsedGfaInput
        {
            std::vector<ParsedPathRecord> records;
            GfaTopology topology;
        };

        struct NameOccurrence
        {
            const std::string *name = nullptr;
            std::uint64_t *id = nullptr;
        };

        struct TransitionCode
        {
            std::uint64_t from = 0;
            std::uint64_t to = 0;
            std::uint8_t orientation = 0;
            std::uint8_t kind = 0;

            bool operator==(const TransitionCode &other) const noexcept
            {
                return from == other.from && to == other.to && orientation == other.orientation &&
                       kind == other.kind;
            }
        };

        struct IndexedTransition
        {
            TransitionCode code;
            std::size_t original_index = 0;
        };

        [[noreturn]] void fail(const std::string &source, std::size_t line,
                               const std::string &message)
        {
            std::ostringstream out;
            out << source << ':' << line << ": " << message;
            throw GfaPathParseError(out.str());
        }

        std::size_t name_bucket(const std::string &name, std::size_t depth) noexcept
        {
            return depth == name.size()
                       ? 0u
                       : static_cast<std::size_t>(static_cast<unsigned char>(name[depth])) + 1u;
        }

        void radix_sort_names(std::vector<NameOccurrence> &names)
        {
            if (names.size() < 2u)
                return;
            struct Task
            {
                std::size_t begin = 0;
                std::size_t end = 0;
                std::size_t depth = 0;
            };

            constexpr std::size_t bucket_count = 257u;
            std::vector<NameOccurrence> scratch(names.size());
            std::vector<Task> tasks;
            tasks.reserve(names.size());
            tasks.push_back({0u, names.size(), 0u});
            std::array<std::size_t, bucket_count> counts{};
            std::array<std::size_t, bucket_count> offsets{};
            std::array<std::size_t, bucket_count> starts{};

            while (!tasks.empty())
            {
                const Task task = tasks.back();
                tasks.pop_back();
                counts.fill(0u);
                for (std::size_t i = task.begin; i < task.end; ++i)
                {
                    ++counts[name_bucket(*names[i].name, task.depth)];
                }

                std::size_t next = task.begin;
                for (std::size_t bucket = 0u; bucket < bucket_count; ++bucket)
                {
                    starts[bucket] = next;
                    offsets[bucket] = next;
                    next += counts[bucket];
                }
                for (std::size_t i = task.begin; i < task.end; ++i)
                {
                    const std::size_t bucket = name_bucket(*names[i].name, task.depth);
                    scratch[offsets[bucket]++] = names[i];
                }
                std::copy(scratch.begin() + static_cast<std::ptrdiff_t>(task.begin),
                          scratch.begin() + static_cast<std::ptrdiff_t>(task.end),
                          names.begin() + static_cast<std::ptrdiff_t>(task.begin));

                for (std::size_t bucket = bucket_count; bucket-- > 1u;)
                {
                    if (counts[bucket] > 1u)
                    {
                        tasks.push_back(
                            {starts[bucket], starts[bucket] + counts[bucket], task.depth + 1u});
                    }
                }
            }
        }

        std::size_t intern_names(std::vector<NameOccurrence> &names,
                                 std::vector<std::string> *unique_names = nullptr)
        {
            radix_sort_names(names);
            if (unique_names != nullptr)
                unique_names->clear();
            std::size_t unique_count = 0u;
            std::size_t begin = 0u;
            while (begin < names.size())
            {
                std::size_t end = begin + 1u;
                while (end < names.size() && *names[end].name == *names[begin].name)
                {
                    ++end;
                }
                if (unique_count ==
                    static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max()))
                {
                    throw std::length_error("too many distinct GFA segment names");
                }
                const std::uint64_t id = static_cast<std::uint64_t>(unique_count++);
                if (unique_names != nullptr)
                {
                    unique_names->push_back(*names[begin].name);
                }
                for (std::size_t i = begin; i < end; ++i)
                    *names[i].id = id;
                begin = end;
            }
            return unique_count;
        }

        TransitionCode transition_code(std::uint64_t from, std::uint64_t to, bool from_reverse,
                                       bool to_reverse, bool zero_only) noexcept
        {
            const std::uint8_t orientation = static_cast<std::uint8_t>(from_reverse ? 1u : 0u) |
                                             static_cast<std::uint8_t>(to_reverse ? 2u : 0u);
            return {from, to, orientation, static_cast<std::uint8_t>(zero_only ? 1u : 0u)};
        }

        bool transition_less(const TransitionCode &left, const TransitionCode &right) noexcept
        {
            if (left.from != right.from)
                return left.from < right.from;
            if (left.to != right.to)
                return left.to < right.to;
            if (left.orientation != right.orientation)
            {
                return left.orientation < right.orientation;
            }
            return left.kind < right.kind;
        }

        std::uint8_t transition_byte(const TransitionCode &code, unsigned pass) noexcept
        {
            if (pass == 0u)
                return code.kind;
            if (pass == 1u)
                return code.orientation;
            if (pass <= 9u)
            {
                return static_cast<std::uint8_t>(code.to >> ((pass - 2u) * 8u));
            }
            return static_cast<std::uint8_t>(code.from >> ((pass - 10u) * 8u));
        }

        template <class Value, class KeyOf>
        void radix_sort_transitions(std::vector<Value> &values, const KeyOf &key_of)
        {
            if (values.size() < 2u)
                return;
            constexpr std::size_t radix_size = 256u;
            std::vector<Value> scratch(values.size());
            std::array<std::size_t, radix_size> counts{};
            std::array<std::size_t, radix_size> offsets{};
            for (unsigned pass = 0u; pass < 18u; ++pass)
            {
                counts.fill(0u);
                for (const Value &value : values)
                {
                    ++counts[transition_byte(key_of(value), pass)];
                }
                std::size_t next = 0u;
                for (std::size_t byte = 0u; byte < radix_size; ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const Value &value : values)
                {
                    const std::uint8_t byte = transition_byte(key_of(value), pass);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        template <char Delimiter> Fields split_fields(const std::string &line)
        {
            Fields result;
            std::size_t begin = 0;
            while (true)
            {
                const std::size_t end = line.find(Delimiter, begin);
                result.emplace_back(
                    line.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
                if (end == std::string::npos)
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

        bool valid_segment_name(const std::string &value) noexcept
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

        bool looks_like_relaxed_endpoint_field(const std::string &value) noexcept
        {
            if (value.size() < 3 || (value.back() != '+' && value.back() != '-'))
            {
                return false;
            }
            std::size_t name_length = value.size() - 1;
            while (name_length != 0 && is_ascii_horizontal_space(value[name_length - 1]))
            {
                --name_length;
            }
            if (name_length == value.size() - 1 || name_length == 0)
            {
                return false;
            }
            for (std::size_t i = 0; i < name_length; ++i)
            {
                if (is_ascii_horizontal_space(value[i]) || is_ascii_control(value[i]))
                {
                    return false;
                }
            }
            return true;
        }

        Fields split_link_fields(const std::string &line, const std::string &source,
                                 std::size_t line_number)
        {
            Fields tab_fields = split_fields<'\t'>(line);
            const auto invalid_orientation = [](const std::string &value)
            { return value.size() != 1 || (value[0] != '+' && value[0] != '-'); };
            const bool shifted =
                tab_fields.size() >= 5 &&
                (invalid_orientation(tab_fields[2]) || invalid_orientation(tab_fields[4])) &&
                (looks_like_relaxed_endpoint_field(tab_fields[1]) ||
                 looks_like_relaxed_endpoint_field(tab_fields[3]));
            if (!shifted)
            {
                return tab_fields;
            }
            if (line.size() < 2 || line[0] != 'L' || line[1] != '\t')
            {
                fail(source, line_number, "malformed L record");
            }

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
                {
                    fail(source, line_number, "invalid L record");
                }
                tab_count += separators;
                const std::size_t begin = current;
                while (current < line.size() && !is_ascii_horizontal_space(line[current]))
                {
                    if (is_ascii_control(line[current]))
                    {
                        fail(source, line_number, "invalid L field");
                    }
                    ++current;
                }
                if (begin == current)
                {
                    fail(source, line_number, "malformed L record");
                }
                fields.push_back(line.substr(begin, current - begin));
            }
            if (tab_count < 4 || (current < line.size() && line[current] != '\t'))
            {
                fail(source, line_number, "invalid L record");
            }
            fields.insert(fields.begin(), "L");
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

        std::optional<std::size_t> relevant_tag(const std::string &field, std::size_t separator)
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
                const std::string &field = fields[i];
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
                {
                    fail(source, line, "empty optional tag value");
                }

                const std::uint32_t slot =
                    tag_separator == 3u
                        ? 65536u
                        : (static_cast<std::uint32_t>(static_cast<unsigned char>(field[0])) << 8u) |
                              static_cast<std::uint32_t>(static_cast<unsigned char>(field[1]));
                if (!tag_table.mark(slot))
                {
                    fail(source, line, "duplicate optional tag " + field.substr(0, tag_separator));
                }
                const auto value = relevant_tag(field, tag_separator);
                if (value)
                {
                    tags.values[*value] = field.substr(value_begin);
                }
            }
            return tags;
        }

        Endpoint parse_p_endpoint(std::string_view token, const std::string &source,
                                  std::size_t line)
        {
            if (token.size() < 2 || (token.back() != '+' && token.back() != '-'))
            {
                fail(source, line, "malformed P path step");
            }
            Endpoint endpoint;
            endpoint.name.assign(token.data(), token.size() - 1);
            endpoint.reverse = token.back() == '-';
            if (endpoint.name.empty() || endpoint.name == "*")
            {
                fail(source, line, "empty P path step");
            }
            return endpoint;
        }

        ParsedSteps parse_p_steps(const std::string &encoded, const std::string &source,
                                  std::size_t line)
        {
            if (encoded.empty() || encoded == "*")
            {
                fail(source, line, "empty P path");
            }

            ParsedSteps result;
            std::size_t begin = 0;
            while (true)
            {
                const std::size_t end = encoded.find_first_of(",;", begin);
                const std::size_t token_size =
                    end == std::string::npos ? encoded.size() - begin : end - begin;
                const std::string_view token(encoded.data() + begin, token_size);
                result.endpoints.push_back(parse_p_endpoint(token, source, line));
                if (end == std::string::npos)
                    break;
                result.separators.push_back(encoded[end]);
                begin = end + 1;
            }
            return result;
        }

        bool valid_jump_distance(const std::string &value)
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

        bool valid_cigar(const std::string &value)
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

        bool valid_p_overlap(const std::string &value)
        {
            // GFA 1.2 also allows jump distances or '.'
            return valid_cigar(value) || value == "." || valid_jump_distance(value);
        }

        std::vector<Endpoint> parse_w_steps(const std::string &encoded, const std::string &source,
                                            std::size_t line)
        {
            if (encoded.empty() || encoded == "*")
            {
                fail(source, line, "empty W path");
            }
            std::vector<Endpoint> result;
            std::size_t position = 0;
            while (position < encoded.size())
            {
                const char direction = encoded[position];
                if (direction != '>' && direction != '<')
                {
                    fail(source, line, "malformed W path step");
                }
                const std::size_t next = encoded.find_first_of("<>", position + 1);
                const std::size_t name_begin = position + 1;
                const std::size_t name_size =
                    next == std::string::npos ? encoded.size() - name_begin : next - name_begin;
                if (name_size == 0)
                    fail(source, line, "empty W path step");
                Endpoint endpoint;
                endpoint.name = encoded.substr(name_begin, name_size);
                endpoint.reverse = direction == '<';
                if (endpoint.name == "*")
                    fail(source, line, "invalid W path step");
                result.push_back(std::move(endpoint));
                if (next == std::string::npos)
                    break;
                position = next;
            }
            if (result.empty())
                fail(source, line, "empty W path");
            return result;
        }

        std::uint64_t parse_u64(const std::string &value, const std::string &source,
                                std::size_t line, const char *field)
        {
            if (value.empty())
                fail(source, line, std::string("empty W ") + field);
            std::uint64_t result = 0;
            for (char character : value)
            {
                if (character < '0' || character > '9')
                {
                    fail(source, line, std::string("invalid W ") + field);
                }
                const std::uint64_t digit = static_cast<std::uint64_t>(character - '0');
                if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                {
                    fail(source, line, std::string("W ") + field + " overflows uint64");
                }
                result = result * 10 + digit;
            }
            return result;
        }

        std::optional<std::uint64_t> parse_optional_u64(const std::string &value,
                                                        const std::string &source, std::size_t line,
                                                        const char *field)
        {
            if (value == "*")
                return std::nullopt;
            return parse_u64(value, source, line, field);
        }

        ParsedPathRecord parse_path_record(const Fields &fields, const std::string &source,
                                           std::size_t line, std::uint64_t ordinal,
                                           TagTable &tag_table)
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
                {
                    fail(source, line, "invalid P path name");
                }
                record.path.name = fields[1];
                record.p_steps = parse_p_steps(fields[2], source, line);
                record.path.endpoints = std::move(record.p_steps.endpoints);

                if (fields[3] != "*")
                {
                    const Fields overlaps = split_fields<','>(fields[3]);
                    if (overlaps.size() != record.path.endpoints.size() - 1)
                    {
                        fail(source, line, "P overlap count does not match path steps");
                    }
                    for (const std::string &overlap : overlaps)
                    {
                        if (!valid_p_overlap(overlap))
                        {
                            fail(source, line, "malformed P overlap");
                        }
                    }
                }

                Tags tags = parse_tags(fields, 4, source, line, tag_table);
                record.path.sample = std::move(tags.values[TagSample]);
                record.path.haplotype = std::move(tags.values[TagHaplotype]);
                record.path.contig = std::move(tags.values[TagContig]);
                record.path.completeness = std::move(tags.values[TagCompleteness]);
                record.path.quality = std::move(tags.values[TagQuality]);
                if (record.path.sample.empty())
                    record.path.sample = ".";
                if (record.path.haplotype.empty())
                    record.path.haplotype = record.path.name;
                if (record.path.contig.empty())
                    record.path.contig = record.path.name;
                return record;
            }

            record.is_w = true;
            if (fields.size() < 7)
                fail(source, line, "malformed W record");
            if (fields[1].empty() || fields[1] == "*" || fields[3].empty() || fields[3] == "*")
            {
                fail(source, line, "invalid W metadata field");
            }
            (void)parse_u64(fields[2], source, line, "haplotype");
            const auto start = parse_optional_u64(fields[4], source, line, "start");
            const auto end = parse_optional_u64(fields[5], source, line, "end");
            if (start && end && *end < *start)
            {
                fail(source, line, "W end precedes start");
            }

            record.path.sample = fields[1];
            record.path.haplotype = fields[2];
            record.path.contig = fields[3];
            record.path.name =
                record.path.sample + '#' + record.path.haplotype + '#' + record.path.contig;
            record.path.endpoints = parse_w_steps(fields[6], source, line);

            Tags tags = parse_tags(fields, 7, source, line, tag_table);
            record.path.completeness = std::move(tags.values[TagCompleteness]);
            record.path.quality = std::move(tags.values[TagQuality]);
            return record;
        }

        void collect_topology_record(const Fields &fields, const std::string &source,
                                     std::size_t line, GfaTopology &topology)
        {
            if (fields[0] == "S")
            {
                if (fields.size() < 2 || fields[1].empty() || fields[1] == "*")
                {
                    fail(source, line, "malformed S record");
                }
                if (!valid_segment_name(fields[1]))
                {
                    fail(source, line, "invalid S segment name");
                }
                topology.segments.push_back({fields[1], 0u, line});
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
            {
                fail(source, line, "invalid L segment name");
            }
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

            topology.links.push_back({fields[1], fields[3], 0u, 0u, fields[2][0] == '-',
                                      fields[4][0] == '-', fields[5] == "0M"});
        }

        void add_checked(std::size_t &total, std::size_t amount, const char *description)
        {
            if (total > std::numeric_limits<std::size_t>::max() - amount)
            {
                throw std::length_error(description);
            }
            total += amount;
        }

        std::size_t intern_topology_names(std::vector<ParsedPathRecord> &records,
                                          GfaTopology &topology,
                                          std::vector<std::string> *unique_names = nullptr)
        {
            std::size_t occurrence_count = topology.segments.size();
            if (topology.links.size() >
                (std::numeric_limits<std::size_t>::max() - occurrence_count) / 2u)
            {
                throw std::length_error("too many GFA topology names");
            }
            occurrence_count += topology.links.size() * 2u;
            for (ParsedPathRecord &record : records)
            {
                record.endpoint_ids.resize(record.path.endpoints.size());
                add_checked(occurrence_count, record.endpoint_ids.size(),
                            "too many GFA path step names");
            }

            std::vector<NameOccurrence> occurrences;
            occurrences.reserve(occurrence_count);
            for (SegmentRecord &segment : topology.segments)
            {
                occurrences.push_back({&segment.name, &segment.name_id});
            }
            for (LinkRecord &link : topology.links)
            {
                occurrences.push_back({&link.from, &link.from_id});
                occurrences.push_back({&link.to, &link.to_id});
            }
            for (ParsedPathRecord &record : records)
            {
                for (std::size_t i = 0u; i < record.path.endpoints.size(); ++i)
                {
                    occurrences.push_back(
                        {&record.path.endpoints[i].name, &record.endpoint_ids[i]});
                }
            }
            return intern_names(occurrences, unique_names);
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
                {
                    fail(source, segment.line, "duplicate GFA segment name");
                }
                declared[id] = 1u;
            }
            return declared;
        }

        void append_link_transitions(std::vector<TransitionCode> &transitions,
                                     const LinkRecord &link, bool zero_only)
        {
            transitions.push_back(transition_code(link.from_id, link.to_id, link.from_reverse,
                                                  link.to_reverse, zero_only));
            transitions.push_back(transition_code(link.to_id, link.from_id, !link.to_reverse,
                                                  !link.from_reverse, zero_only));
        }

        std::vector<std::uint8_t> match_path_transitions(std::vector<ParsedPathRecord> &records,
                                                         const GfaTopology &topology)
        {
            std::size_t available_count = 0u;
            for (const LinkRecord &link : topology.links)
            {
                add_checked(available_count, link.zero_overlap ? 4u : 2u,
                            "too many encoded GFA link transitions");
            }
            std::vector<TransitionCode> available;
            available.reserve(available_count);
            for (const LinkRecord &link : topology.links)
            {
                append_link_transitions(available, link, false);
                if (link.zero_overlap)
                    append_link_transitions(available, link, true);
            }

            std::size_t request_count = 0u;
            for (const ParsedPathRecord &record : records)
            {
                if (!record.path.endpoints.empty())
                {
                    add_checked(request_count, record.path.endpoints.size() - 1u,
                                "too many GFA path transitions");
                }
            }
            std::vector<IndexedTransition> requests;
            requests.reserve(request_count);
            for (ParsedPathRecord &record : records)
            {
                record.transition_begin = requests.size();
                for (std::size_t i = 0u; i + 1u < record.path.endpoints.size(); ++i)
                {
                    const Endpoint &from = record.path.endpoints[i];
                    const Endpoint &to = record.path.endpoints[i + 1u];
                    requests.push_back(
                        {transition_code(record.endpoint_ids[i], record.endpoint_ids[i + 1u],
                                         from.reverse, to.reverse, record.is_w),
                         requests.size()});
                }
            }

            radix_sort_transitions(available,
                                   [](const TransitionCode &code) -> const TransitionCode &
                                   { return code; });
            radix_sort_transitions(requests,
                                   [](const IndexedTransition &transition) -> const TransitionCode &
                                   { return transition.code; });

            std::vector<std::uint8_t> matched(request_count, 0u);
            std::size_t available_position = 0u;
            for (const IndexedTransition &request : requests)
            {
                while (available_position < available.size() &&
                       transition_less(available[available_position], request.code))
                {
                    ++available_position;
                }
                if (available_position < available.size() &&
                    available[available_position] == request.code)
                {
                    matched[request.original_index] = 1u;
                }
            }
            return matched;
        }

        void validate_topology(std::vector<ParsedPathRecord> &records, GfaTopology &topology,
                               const std::string &source,
                               std::vector<std::string> *unique_names = nullptr)
        {
            const std::size_t name_count = intern_topology_names(records, topology, unique_names);
            const std::vector<std::uint8_t> declared =
                declared_segments(topology, name_count, source);
            const std::vector<std::uint8_t> matched = match_path_transitions(records, topology);

            for (const ParsedPathRecord &record : records)
            {
                const auto &endpoints = record.path.endpoints;
                for (std::size_t i = 0u; i < endpoints.size(); ++i)
                {
                    const std::size_t id = static_cast<std::size_t>(record.endpoint_ids[i]);
                    if (declared[id] == 0u)
                    {
                        fail(source, record.line,
                             "P/W path step names no declared S segment: " + endpoints[i].name);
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
                    collect_topology_record(fields, source_name, line_number, result.topology);
                    continue;
                }
                if (fields[0] != "P" && fields[0] != "W")
                    continue;
                if (path_ordinal == std::numeric_limits<std::uint64_t>::max())
                {
                    fail(source_name, line_number, "too many P/W records");
                }
                ++path_ordinal;
                result.records.push_back(
                    parse_path_record(fields, source_name, line_number, path_ordinal, tag_table));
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
                {
                    character = static_cast<char>(character - 'A' + 'a');
                }
            }
            return value;
        }

        bool directly_eligible(const Path &path)
        {
            if (path.endpoints.empty())
                return false;
            const std::string quality = ascii_lowercase(path.quality);
            if (!quality.empty() && quality != "pass")
                return false;
            const std::string completeness = ascii_lowercase(path.completeness);
            return completeness != "incomplete" && completeness != "partial" &&
                   completeness != "failed" && completeness != "fail";
        }

    }

    CompactEvidence parse_gfa_compact_evidence(std::istream &input, const std::string &source_name)
    {
        ParsedGfaInput parsed = parse_gfa_input(input, source_name);
        CompactEvidence result;
        validate_topology(parsed.records, parsed.topology, source_name, &result.names);
        if (result.names.size() > static_cast<std::size_t>(std::numeric_limits<NameId>::max()) + 1u)
        {
            throw std::length_error("too many distinct GFA segment names");
        }
        result.paths.reserve(parsed.records.size());
        std::size_t step_count = 0u;
        for (const ParsedPathRecord &record : parsed.records)
        {
            add_checked(step_count, record.endpoint_ids.size(), "too many GFA path steps");
        }
        result.steps.reserve(step_count);
        for (ParsedPathRecord &record : parsed.records)
        {
            const std::uint64_t begin = static_cast<std::uint64_t>(result.steps.size());
            for (const std::uint64_t id : record.endpoint_ids)
            {
                if (id > std::numeric_limits<NameId>::max())
                {
                    throw std::length_error("GFA segment ID exceeds haplobubble NameId");
                }
                result.steps.push_back(static_cast<NameId>(id));
            }
            result.paths.push_back({begin, static_cast<std::uint64_t>(result.steps.size()),
                                    directly_eligible(record.path)});
        }
        return result;
    }

    CompactEvidence read_gfa_compact_evidence(const std::filesystem::path &path)
    {
        std::ifstream input(path);
        if (!input)
        {
            throw GfaPathParseError("cannot open GFA: " + path.string());
        }
        return parse_gfa_compact_evidence(input, path.string());
    }

    // Reads haplotype paths from a GBZ file and finds which paths visit each bubble end.
    namespace
    {

        struct CompactNodeInfo
        {
            NameId name = 0u;
            std::size_t forward_offset = 0u;
            std::size_t reverse_offset = 0u;
            std::size_t length = 0u;
            bool present = false;
        };

        [[noreturn]] void gbz_fail(const std::string &message)
        {
            throw GbzPathParseError(message);
        }

        std::string path_label(std::uint64_t path_id)
        {
            return "gbwt:" + std::to_string(path_id);
        }

    }

    CompactEvidence extract_gbz_compact_evidence(const gbwtgraph::GBZ &gbz)
    {
        const gbwt::GBWT &index = gbz.index;
        const auto &graph = gbz.graph;
        const gbwt::size_type sequence_count = index.sequences();
        if (!index.bidirectional())
            gbz_fail("GBZ GBWT is not bidirectional");
        if ((sequence_count & 1u) != 0u)
        {
            gbz_fail("GBZ GBWT has an odd number of sequences");
        }

        CompactEvidence result;
        if (graph.get_node_count() == 0u)
            return result;
        const handlegraph::nid_t min_node = graph.min_node_id();
        const handlegraph::nid_t max_node = graph.max_node_id();
        const std::uint64_t span64 = gbz_parser_detail::node_span(min_node, max_node);
        const std::size_t entries =
            graph.has_segment_names() ? graph.segments.size() : graph.get_node_count();
        if (span64 > std::numeric_limits<std::size_t>::max() ||
            gbz_parser_detail::sparse_node_map(span64, entries))
        {
            gbz_fail("GBZ strict bubble mode requires a dense 32-bit graph");
        }
        const std::size_t span = static_cast<std::size_t>(span64);
        std::vector<CompactNodeInfo> nodes(span);
        const auto node_offset = [&](handlegraph::nid_t node)
        { return gbz_parser_detail::node_offset(node, min_node, span); };

        if (graph.has_segment_names())
        {
            if (graph.segments.size() >
                static_cast<std::size_t>(std::numeric_limits<NameId>::max()) + 1u)
            {
                gbz_fail("GBZ has too many segment names for haplobubble");
            }
            result.names.reserve(graph.segments.size());

            auto boundary = graph.node_to_segment.one_begin();
            const auto boundary_end = graph.node_to_segment.one_end();
            while (boundary != boundary_end)
            {
                const std::size_t segment = boundary->first;
                const handlegraph::nid_t first = boundary->second;
                auto next = boundary;
                ++next;
                const handlegraph::nid_t limit = next->second;
                if (segment >= graph.segments.size() || limit < first)
                {
                    gbz_fail("GBZ has an invalid segment translation");
                }
                const std::string_view segment_name = graph.segments.view(segment);
                if (limit == first)
                {
                    if (segment_name.empty())
                    {
                        boundary = next;
                        continue;
                    }
                    gbz_fail("GBZ has an invalid segment translation");
                }
                if (!graph.has_node(first))
                {
                    boundary = next;
                    continue;
                }
                if (segment_name.empty())
                    gbz_fail("GBZ contains an empty segment name");
                const NameId name_id = static_cast<NameId>(result.names.size());
                result.names.emplace_back(segment_name);
                for (handlegraph::nid_t node = first; node < limit; ++node)
                {
                    if (!graph.has_node(node))
                        continue;
                    CompactNodeInfo &info = nodes[node_offset(node)];
                    const auto handle = graph.get_handle(node, false);
                    const std::size_t length = graph.get_length(handle);
                    info.name = name_id;
                    info.forward_offset = graph.get_segment_offset(handle);
                    info.reverse_offset = graph.get_segment_offset(graph.get_handle(node, true));
                    info.length = length;
                    info.present = true;
                }
                boundary = next;
            }
        }
        else
        {
            if (graph.get_node_count() >
                static_cast<std::size_t>(std::numeric_limits<NameId>::max()) + 1u)
            {
                gbz_fail("GBZ has too many node names for haplobubble");
            }
            result.names.reserve(graph.get_node_count());
            graph.for_each_handle(
                [&](const handlegraph::handle_t &handle)
                {
                    const handlegraph::nid_t node = graph.get_id(handle);
                    CompactNodeInfo &info = nodes[node_offset(node)];
                    if (info.present)
                        gbz_fail("GBZ exposes a graph node more than once");
                    info.name = static_cast<NameId>(result.names.size());
                    info.length = graph.get_length(handle);
                    info.present = true;
                    result.names.push_back(std::to_string(node));
                    return true;
                });
        }

        const gbwt::size_type path_count = sequence_count / 2u;
        if (path_count > static_cast<gbwt::size_type>(std::numeric_limits<std::size_t>::max()))
        {
            gbz_fail("GBZ path count overflows host size_t");
        }
        result.paths.reserve(static_cast<std::size_t>(path_count));
        for (gbwt::size_type path_id = 0u; path_id < path_count; ++path_id)
        {
            const gbwt::size_type forward = gbwt::Path::encode(path_id, false);
            const gbwt::size_type reverse = gbwt::Path::encode(path_id, true);
            const gbwt::vector_type path = index.extract(forward);
            if (path.empty())
            {
                gbz_fail("GBZ contains an empty forward path " + path_label(path_id));
            }
            const gbwt::vector_type mate = index.extract(reverse);
            if (mate.size() != path.size() ||
                !std::equal(mate.begin(), mate.end(), path.rbegin(),
                            [](gbwt::node_type left, gbwt::node_type right)
                            { return left == gbwt::Node::reverse(right); }))
            {
                gbz_fail("GBZ forward/reverse path mismatch for " + path_label(path_id));
            }

            const std::uint64_t begin = static_cast<std::uint64_t>(result.steps.size());
            bool have_previous = false;
            NameId previous_name = 0u;
            bool previous_reverse = false;
            std::size_t previous_offset = 0u;
            std::size_t previous_length = 0u;
            for (const gbwt::node_type encoded : path)
            {
                if (encoded == gbwt::ENDMARKER)
                {
                    gbz_fail("GBZ path contains an endmarker in " + path_label(path_id));
                }
                const gbwt::size_type raw_id = gbwt::Node::id(encoded);
                if (raw_id == 0u || raw_id > static_cast<gbwt::size_type>(
                                                 std::numeric_limits<handlegraph::nid_t>::max()))
                {
                    gbz_fail("GBZ path contains an invalid node id in " + path_label(path_id));
                }
                const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                if (node < min_node || node > max_node)
                {
                    gbz_fail("GBZ path references a node absent from its graph in " +
                             path_label(path_id));
                }
                const CompactNodeInfo &info = nodes[node_offset(node)];
                if (!info.present)
                {
                    gbz_fail("GBZ path references a node absent from its graph in " +
                             path_label(path_id));
                }
                const bool is_reverse = gbwt::Node::is_reverse(encoded);
                const std::size_t offset = is_reverse ? info.reverse_offset : info.forward_offset;
                const bool merge =
                    have_previous && info.name == previous_name && is_reverse == previous_reverse &&
                    previous_length != 0u && info.length != 0u &&
                    ((!is_reverse &&
                      previous_length <=
                          std::numeric_limits<std::size_t>::max() - previous_offset &&
                      offset == previous_offset + previous_length) ||
                     (is_reverse &&
                      info.length <= std::numeric_limits<std::size_t>::max() - offset &&
                      offset + info.length == previous_offset));
                if (!merge)
                    result.steps.push_back(info.name);
                previous_name = info.name;
                previous_reverse = is_reverse;
                previous_offset = offset;
                previous_length = info.length;
                have_previous = true;
            }
            if (result.steps.size() == begin)
            {
                gbz_fail("GBZ path produced no segment endpoints in " + path_label(path_id));
            }
            result.paths.push_back({begin, static_cast<std::uint64_t>(result.steps.size()), true});
        }
        return result;
    }

}
