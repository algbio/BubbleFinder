// Reads the haplotype paths from GFA and GBZ files for the haplobubble steps.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gbwt/support.h>
#include <gbwtgraph/gbz.h>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>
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

        struct NumericStep
        {
            NameId id = 0;
            bool reverse = false;
        };

        [[noreturn]] void fail(const std::string &source, std::size_t line,
                               const std::string &message)
        {
            std::ostringstream out;
            out << source << ':' << line << ": " << message;
            throw GfaPathParseError(out.str());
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

        CompactEvidence parse_gfa_adaptive_compact_evidence(std::istream &input,
                                                            const std::string &source_name);

    }

    CompactEvidence parse_gfa_compact_evidence(std::istream &input, const std::string &source_name)
    {
        return parse_gfa_adaptive_compact_evidence(input, source_name);
    }

    namespace
    {

        bool parse_decimal_u64_fast(std::string_view text, std::uint64_t &out) noexcept
        {
            if (text.empty())
                return false;
            if (text.size() > 1u && text.front() == '0')
                return false;
            std::uint64_t value = 0u;
            for (const char c : text)
            {
                if (c < '0' || c > '9')
                    return false;
                const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
                if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10u)
                {
                    return false;
                }
                value = value * 10u + digit;
            }
            out = value;
            return true;
        }

        class AdaptiveNameTable
        {
          public:
            NameId declare(std::string_view name, const std::string &source, std::size_t line)
            {
                if (numeric_direct_)
                {
                    std::uint64_t value = 0u;
                    if (parse_decimal_u64_fast(name, value))
                    {
                        if (!saw_numeric_base_)
                        {
                            saw_numeric_base_ = true;
                            numeric_base_ = value;
                        }
                        const std::uint64_t local = value - numeric_base_;
                        if (value >= numeric_base_ && local == numeric_count_)
                        {
                            if (numeric_count_ >
                                static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()))
                            {
                                throw std::length_error("too many distinct GFA segment names");
                            }
                            const NameId id = static_cast<NameId>(numeric_count_++);
                            declared_.push_back(1u);
                            return id;
                        }
                    }
                    validate_name(name, source, line, "S");
                    switch_to_generic();
                }
                else
                {
                    validate_name(name, source, line, "S");
                }
                const NameId id = intern_generic(name, source, line);
                if (declared_[id] != 0u)
                {
                    fail(source, line, "duplicate GFA segment name");
                }
                declared_[id] = 1u;
                return id;
            }

            NameId resolve(std::string_view name, const std::string &source, std::size_t line)
            {
                if (numeric_direct_)
                {
                    std::uint64_t value = 0u;
                    if (saw_numeric_base_ && parse_decimal_u64_fast(name, value) &&
                        value >= numeric_base_)
                    {
                        const std::uint64_t local = value - numeric_base_;
                        if (local < numeric_count_)
                        {
                            return static_cast<NameId>(local);
                        }
                    }
                    validate_name(name, source, line, "path/link");
                    switch_to_generic();
                }
                else
                {
                    validate_name(name, source, line, "path/link");
                }
                return intern_generic(name, source, line);
            }

            void validate_steps_declared(const std::vector<NameId> &steps,
                                         const std::string &source) const
            {
                for (NameId id : steps)
                {
                    if (static_cast<std::size_t>(id) >= declared_.size() || declared_[id] == 0u)
                    {
                        fail(source, 0u, "P/W path step names no declared S segment");
                    }
                }
            }

            std::size_t name_count() const noexcept
            {
                return numeric_direct_ ? static_cast<std::size_t>(numeric_count_) : names_.size();
            }
            bool numeric_direct() const noexcept { return numeric_direct_; }
            std::uint64_t numeric_base() const noexcept { return numeric_base_; }
            std::uint64_t numeric_count() const noexcept { return numeric_count_; }

            std::vector<std::string> release_names()
            {
                if (!numeric_direct_)
                    return std::move(names_);
                std::vector<std::string> result;
                result.reserve(static_cast<std::size_t>(numeric_count_));
                for (std::uint64_t i = 0u; i < numeric_count_; ++i)
                {
                    result.push_back(std::to_string(numeric_base_ + i));
                }
                return result;
            }

          private:
            static void validate_name(std::string_view name, const std::string &source,
                                      std::size_t line, const char *kind)
            {
                if (name.empty() || name == "*")
                {
                    fail(source, line, std::string("empty ") + kind + " segment name");
                }
                for (char character : name)
                {
                    if (is_ascii_horizontal_space(character) || is_ascii_control(character))
                    {
                        fail(source, line, std::string("invalid ") + kind + " segment name");
                    }
                }
            }

            NameId make_new_name(std::string_view name)
            {
                if (names_.size() > static_cast<std::size_t>(std::numeric_limits<NameId>::max()))
                {
                    throw std::length_error("too many distinct GFA segment names");
                }
                const NameId id = static_cast<NameId>(names_.size());
                names_.emplace_back(name.data(), name.size());
                declared_.push_back(0u);
                return id;
            }

            void switch_to_generic()
            {
                if (!numeric_direct_)
                    return;
                names_.reserve(static_cast<std::size_t>(numeric_count_));
                generic_ids_.reserve(static_cast<std::size_t>(numeric_count_) * 2u + 1u);
                for (std::uint64_t i = 0u; i < numeric_count_; ++i)
                {
                    if (i > static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()))
                    {
                        throw std::length_error("too many distinct GFA segment names");
                    }
                    names_.push_back(std::to_string(numeric_base_ + i));
                    generic_ids_.emplace(names_.back(), static_cast<NameId>(i));
                }
                numeric_direct_ = false;
            }

            NameId intern_generic(std::string_view name, const std::string &, std::size_t)
            {
                const auto found = generic_ids_.find(std::string(name));
                if (found != generic_ids_.end())
                    return found->second;
                const NameId id = make_new_name(name);
                generic_ids_.emplace(names_.back(), id);
                return id;
            }

            bool numeric_direct_ = true;
            bool saw_numeric_base_ = false;
            std::uint64_t numeric_base_ = 0u;
            std::uint64_t numeric_count_ = 0u;
            std::vector<std::string> names_;
            std::vector<std::uint8_t> declared_;
            std::unordered_map<std::string, NameId> generic_ids_;
        };

        bool compact_fields_eligible(const Fields &fields, std::size_t first,
                                     const std::string &source, std::size_t line,
                                     TagTable &tag_table)
        {
            Tags tags = parse_tags(fields, first, source, line, tag_table);
            const std::string q = ascii_lowercase(std::move(tags.values[TagQuality]));
            if (!q.empty() && q != "pass")
                return false;
            const std::string c = ascii_lowercase(std::move(tags.values[TagCompleteness]));
            return c != "incomplete" && c != "partial" && c != "failed" && c != "fail";
        }

        class TransitionValidator
        {
          public:
            void add_link(NameId from, NameId to, bool from_reverse, bool to_reverse,
                          bool zero_overlap, const std::string &source, std::size_t line)
            {
                std::array<TransitionCode, 4> codes{
                    transition_code(from, to, from_reverse, to_reverse, false),
                    transition_code(to, from, !to_reverse, !from_reverse, false),
                    transition_code(from, to, from_reverse, to_reverse, true),
                    transition_code(to, from, !to_reverse, !from_reverse, true)};
                const std::size_t count = zero_overlap ? 4u : 2u;
                if (prepared_)
                {
                    for (std::size_t i = 0u; i < count; ++i)
                    {
                        if (!contains(codes[i]))
                        {
                            fail(
                                source, line,
                                "new GFA L record after P/W records cannot be used by the streaming haplobubble evidence validator");
                        }
                    }
                    return;
                }
                for (std::size_t i = 0u; i < count; ++i)
                    add_code(codes[i]);
            }

            void require(NumericStep previous, NumericStep current, bool zero_only,
                         std::size_t name_count, const std::string &source, std::size_t line,
                         bool is_w)
            {
                prepare(name_count);
                const TransitionCode code = transition_code(
                    previous.id, current.id, previous.reverse, current.reverse, zero_only);
                if (!contains(code))
                {
                    fail(source, line,
                         is_w ? "W transition has no matching 0M L record"
                              : "P transition has no matching L record");
                }
            }

          private:
            static unsigned bits_for_count(std::size_t count) noexcept
            {
                if (count <= 1u)
                    return 1u;
                unsigned bits = 0u;
                std::size_t value = count - 1u;
                while (value != 0u)
                {
                    ++bits;
                    value >>= 1u;
                }
                return bits;
            }

            static bool encode_key(const TransitionCode &code, unsigned bits,
                                   std::uint64_t &key) noexcept
            {
                if (bits * 2u + 3u > 64u)
                    return false;
                const std::uint64_t limit =
                    bits == 64u ? std::numeric_limits<std::uint64_t>::max() : (1ull << bits);
                if (code.from >= limit || code.to >= limit || code.orientation > 3u ||
                    code.kind > 1u)
                {
                    return false;
                }
                key = (((code.from << bits) | code.to) << 3u) |
                      (static_cast<std::uint64_t>(code.orientation) << 1u) |
                      static_cast<std::uint64_t>(code.kind);
                return true;
            }

            void add_code(const TransitionCode &code) { available_.push_back(code); }

            void prepare(std::size_t name_count)
            {
                if (prepared_)
                    return;
                prepared_ = true;
                bits_ = bits_for_count(name_count);
                if (bits_ * 2u + 3u <= 64u)
                {
                    encoded_.reserve(available_.size());
                    for (const TransitionCode &code : available_)
                    {
                        std::uint64_t key = 0u;
                        if (!encode_key(code, bits_, key))
                        {
                            encoded_.clear();
                            use_encoded_ = false;
                            break;
                        }
                        encoded_.push_back(key);
                    }
                    if (!encoded_.empty() || available_.empty())
                    {
                        std::sort(encoded_.begin(), encoded_.end());
                        encoded_.erase(std::unique(encoded_.begin(), encoded_.end()),
                                       encoded_.end());
                        std::vector<TransitionCode>().swap(available_);
                        use_encoded_ = true;
                        return;
                    }
                }
                radix_sort_transitions(available_,
                                       [](const TransitionCode &code) -> const TransitionCode &
                                       { return code; });
                available_.erase(std::unique(available_.begin(), available_.end()),
                                 available_.end());
                use_encoded_ = false;
            }

            bool contains(const TransitionCode &code) const
            {
                if (use_encoded_)
                {
                    std::uint64_t key = 0u;
                    return encode_key(code, bits_, key) &&
                           std::binary_search(encoded_.begin(), encoded_.end(), key);
                }
                return std::binary_search(
                    available_.begin(), available_.end(), code,
                    [](const TransitionCode &left, const TransitionCode &right)
                    { return transition_less(left, right); });
            }

            bool prepared_ = false;
            bool use_encoded_ = false;
            unsigned bits_ = 0u;
            std::vector<TransitionCode> available_;
            std::vector<std::uint64_t> encoded_;
        };

        void append_adaptive_link_transitions(TransitionValidator &validator,
                                              AdaptiveNameTable &names, const Fields &fields,
                                              const std::string &source, std::size_t line)
        {
            if (fields.size() < 6u)
                fail(source, line, "malformed L record");
            if (fields[2].size() != 1u || (fields[2][0] != '+' && fields[2][0] != '-'))
            {
                fail(source, line, "invalid L source orientation");
            }
            if (fields[4].size() != 1u || (fields[4][0] != '+' && fields[4][0] != '-'))
            {
                fail(source, line, "invalid L target orientation");
            }
            if (fields[5].empty())
                fail(source, line, "empty L overlap");

            const NameId from = names.resolve(fields[1], source, line);
            const NameId to = names.resolve(fields[3], source, line);
            if (!names.numeric_direct())
            {
                validator.add_link(from, to, fields[2][0] == '-', fields[4][0] == '-',
                                   fields[5] == "0M", source, line);
            }
        }

        std::size_t append_adaptive_p_steps(CompactEvidence &result, AdaptiveNameTable &names,
                                            const std::string &encoded,
                                            TransitionValidator &validator,
                                            const std::string &source, std::size_t line)
        {
            if (encoded.empty() || encoded == "*")
                fail(source, line, "empty P path");
            std::size_t begin = 0u;
            std::size_t step_count = 0u;
            bool have_previous = false;
            NumericStep previous;
            while (true)
            {
                const std::size_t end = encoded.find_first_of(",;", begin);
                const std::size_t token_end = end == std::string::npos ? encoded.size() : end;
                if (token_end <= begin + 1u)
                    fail(source, line, "malformed P path step");
                const char orientation = encoded[token_end - 1u];
                if (orientation != '+' && orientation != '-')
                {
                    fail(source, line, "malformed P path step");
                }
                NumericStep current{
                    names.resolve(std::string_view(encoded.data() + begin, token_end - begin - 1u),
                                  source, line),
                    orientation == '-'};
                if (have_previous && !names.numeric_direct())
                {
                    validator.require(previous, current, false, names.name_count(), source, line,
                                      false);
                }
                result.steps.push_back(current.id);
                previous = current;
                have_previous = true;
                ++step_count;
                if (end == std::string::npos)
                    break;
                if (encoded[end] == ';')
                {
                    fail(
                        source, line,
                        "P jump transitions (';') are unsupported because GFA J records are not loaded by the graph topology builder");
                }
                begin = end + 1u;
            }
            return step_count;
        }

        std::size_t append_adaptive_w_steps(CompactEvidence &result, AdaptiveNameTable &names,
                                            const std::string &encoded,
                                            TransitionValidator &validator,
                                            const std::string &source, std::size_t line)
        {
            if (encoded.empty() || encoded == "*")
                fail(source, line, "empty W path");
            std::size_t position = 0u;
            std::size_t step_count = 0u;
            bool have_previous = false;
            NumericStep previous;
            while (position < encoded.size())
            {
                const char direction = encoded[position];
                if (direction != '>' && direction != '<')
                {
                    fail(source, line, "malformed W path step");
                }
                const std::size_t name_begin = position + 1u;
                const std::size_t next = encoded.find_first_of("<>", name_begin);
                const std::size_t name_end = next == std::string::npos ? encoded.size() : next;
                if (name_end == name_begin)
                    fail(source, line, "empty W path step");
                NumericStep current{names.resolve(std::string_view(encoded.data() + name_begin,
                                                                   name_end - name_begin),
                                                  source, line),
                                    direction == '<'};
                if (have_previous && !names.numeric_direct())
                {
                    validator.require(previous, current, true, names.name_count(), source, line,
                                      true);
                }
                result.steps.push_back(current.id);
                previous = current;
                have_previous = true;
                ++step_count;
                if (next == std::string::npos)
                    break;
                position = next;
            }
            return step_count;
        }

        void validate_p_overlaps(const std::string &encoded, std::size_t step_count,
                                 const std::string &source, std::size_t line)
        {
            if (encoded == "*")
                return;
            const Fields overlaps = split_fields<','>(encoded);
            const std::size_t expected = step_count == 0u ? 0u : step_count - 1u;
            if (overlaps.size() != expected)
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

        CompactEvidence parse_gfa_adaptive_compact_evidence(std::istream &input,
                                                            const std::string &source_name)
        {
            CompactEvidence result;
            AdaptiveNameTable names;
            std::string line;
            std::size_t line_number = 0u;
            std::uint64_t path_ordinal = 0u;
            TransitionValidator transitions;
            TagTable tag_table;

            while (std::getline(input, line))
            {
                ++line_number;
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                if (line.empty())
                    continue;
                if (line.size() < 2u || line[1] != '\t')
                    continue;

                if (line[0] == 'S')
                {
                    Fields fields = split_fields<'\t'>(line);
                    if (fields.size() < 2u)
                        fail(source_name, line_number, "malformed S record");
                    (void)names.declare(fields[1], source_name, line_number);
                    continue;
                }

                if (line[0] == 'L')
                {
                    if (names.numeric_direct())
                    {
                        continue;
                    }
                    Fields fields = split_link_fields(line, source_name, line_number);
                    append_adaptive_link_transitions(transitions, names, fields, source_name,
                                                     line_number);
                    continue;
                }

                if (line[0] != 'P' && line[0] != 'W')
                    continue;
                if (path_ordinal == std::numeric_limits<std::uint64_t>::max())
                {
                    fail(source_name, line_number, "too many P/W records");
                }
                ++path_ordinal;
                Fields fields = split_fields<'\t'>(line);
                const std::uint64_t begin = static_cast<std::uint64_t>(result.steps.size());
                bool eligible = true;
                const bool is_w = line[0] == 'W';
                if (!is_w)
                {
                    if (fields.size() < 4u)
                        fail(source_name, line_number, "malformed P record");
                    if (fields[1].empty() || fields[1] == "*")
                    {
                        fail(source_name, line_number, "invalid P path name");
                    }
                    const std::size_t step_count = append_adaptive_p_steps(
                        result, names, fields[2], transitions, source_name, line_number);
                    validate_p_overlaps(fields[3], step_count, source_name, line_number);
                    eligible =
                        compact_fields_eligible(fields, 4u, source_name, line_number, tag_table);
                }
                else
                {
                    if (fields.size() < 7u)
                        fail(source_name, line_number, "malformed W record");
                    if (fields[1].empty() || fields[1] == "*" || fields[3].empty() ||
                        fields[3] == "*")
                    {
                        fail(source_name, line_number, "invalid W metadata field");
                    }
                    (void)parse_u64(fields[2], source_name, line_number, "haplotype");
                    const auto start =
                        parse_optional_u64(fields[4], source_name, line_number, "start");
                    const auto end = parse_optional_u64(fields[5], source_name, line_number, "end");
                    if (start && end && *end < *start)
                    {
                        fail(source_name, line_number, "W end precedes start");
                    }
                    (void)append_adaptive_w_steps(result, names, fields[6], transitions,
                                                  source_name, line_number);
                    eligible =
                        compact_fields_eligible(fields, 7u, source_name, line_number, tag_table);
                }
                result.paths.push_back(
                    {begin, static_cast<std::uint64_t>(result.steps.size()), eligible});
            }
            if (input.bad())
                fail(source_name, line_number, "I/O error while reading GFA");

            if (!names.numeric_direct())
            {
                names.validate_steps_declared(result.steps, source_name);
                result.names = names.release_names();
            }
            else if (names.numeric_count() > 1000000ull)
            {
                result.dense_numeric_names = true;
                result.dense_numeric_base = names.numeric_base();
                result.dense_numeric_count = names.numeric_count();
            }
            else
            {
                result.names = names.release_names();
            }
            return result;
        }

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

        using LFCacheNode = gbwt::node_type;
        inline constexpr LFCacheNode LF_CACHE_EMPTY_NODE = gbwt::invalid_node();
        static_assert(
            static_cast<LFCacheNode>(std::numeric_limits<gbwt::short_type>::max()) !=
                LF_CACHE_EMPTY_NODE,
            "the targeted GBZ LF cache requires a sentinel outside the serialized node domain");

        struct TargetedLFRunWindow
        {
            gbwt::edge_type at_begin = gbwt::invalid_edge();
            gbwt::short_type begin = 1u;
            gbwt::short_type end = 0u;

            void clear() noexcept
            {
                at_begin = gbwt::invalid_edge();
                begin = 1u;
                end = 0u;
            }
        };

        struct TargetedLFRunLookup
        {
            gbwt::edge_type result;
            bool derived_from_window = false;
        };

        template <class ExactLF>
        TargetedLFRunLookup lookup_targeted_lf_run_window(TargetedLFRunWindow &window,
                                                          gbwt::short_type offset,
                                                          ExactLF &&exact_lf)
        {
            if (window.begin <= offset && offset <= window.end)
            {
                gbwt::edge_type result = window.at_begin;
                const gbwt::short_type delta = offset - window.begin;
                if (delta <= std::numeric_limits<gbwt::short_type>::max() - result.second)
                {
                    result.second += delta;
                    return {result, true};
                }
            }

            gbwt::range_type run(0u, 0u);
            gbwt::size_type run_id = 0u;
            const gbwt::edge_type result = std::forward<ExactLF>(exact_lf)(offset, run, run_id);
            window.clear();
            if (result != gbwt::invalid_edge() && run.first <= offset && offset <= run.second &&
                run.second <= std::numeric_limits<gbwt::short_type>::max())
            {
                const gbwt::size_type delta = static_cast<gbwt::size_type>(offset) - run.first;
                if (delta <= result.second)
                {
                    window.begin = static_cast<gbwt::short_type>(run.first);
                    window.end = static_cast<gbwt::short_type>(run.second);
                    window.at_begin = result;
                    window.at_begin.second -= static_cast<gbwt::short_type>(delta);
                }
            }
            return {result, false};
        }

        class TargetedLFCache
        {
          public:
            TargetedLFCache(const gbwt::GBWT &index, std::size_t raw_nodes)
                : index_(index), budget_bytes_(cache_budget_bytes())
            {
                set_count_ = choose_set_count(raw_nodes, budget_bytes_);
                if (set_count_ == 0u)
                    return;
                set_mask_ = set_count_ - 1u;
                slots_.resize(set_count_ * 2u);
                victims_.resize(set_count_, 0u);
                cache_bytes_ = static_cast<std::uint64_t>(slots_.size()) * sizeof(Slot) +
                               static_cast<std::uint64_t>(victims_.size());
                peak_cache_bytes_ = cache_bytes_;
                if (cache_bytes_ > budget_bytes_)
                {
                    disable();
                }
            }

            gbwt::edge_type advance(gbwt::edge_type position)
            {
                if (position.first == gbwt::ENDMARKER)
                {
                    throw std::logic_error(
                        "haplobubble targeted GBZ LF cache cannot advance the endmarker");
                }
                if (set_count_ == 0u)
                    return index_.LF(position);

                const std::size_t set =
                    static_cast<std::size_t>(gbwt::wang_hash_64(position.first)) & set_mask_;
                Slot &first = slots_[set * 2u];
                Slot &second = slots_[set * 2u + 1u];
                if (first.node == position.first)
                {
                    increment(hits_, "haplobubble targeted GBZ LF cache hit counter overflow");
                    return cached_lf(first, position.second);
                }
                if (second.node == position.first)
                {
                    increment(hits_, "haplobubble targeted GBZ LF cache hit counter overflow");
                    return cached_lf(second, position.second);
                }

                increment(misses_, "haplobubble targeted GBZ LF cache miss counter overflow");
                gbwt::CompressedRecord decoded = index_.record(position.first);
                const gbwt::edge_type advanced = decoded.LF(position.second);
                const std::uint64_t decoded_charge = record_charge(decoded);
                Slot *selected = nullptr;
                if (first.node == LF_CACHE_EMPTY_NODE)
                {
                    selected = &first;
                }
                else if (second.node == LF_CACHE_EMPTY_NODE)
                {
                    selected = &second;
                }
                else
                {
                    selected = (victims_[set] == 0u ? &first : &second);
                }

                const std::uint64_t selected_charge = record_charge(selected->record);
                if (decoded_charge <= budget_bytes_ - (cache_bytes_ - selected_charge))
                {
                    cache_bytes_ = cache_bytes_ - selected_charge + decoded_charge;
                    selected->record = std::move(decoded);
                    selected->node = position.first;
                    selected->clear_window();
                    victims_[set] ^= 1u;
                    peak_cache_bytes_ = std::max(peak_cache_bytes_, cache_bytes_);
                }
                return advanced;
            }

            std::uint64_t hits() const noexcept { return hits_; }
            std::uint64_t misses() const noexcept { return misses_; }
            std::uint64_t run_window_hits() const noexcept { return run_window_hits_; }
            std::uint64_t peak_cache_bytes() const noexcept { return peak_cache_bytes_; }
            std::size_t set_count() const noexcept { return set_count_; }

          private:
            static constexpr std::uint64_t kDefaultCacheBudgetBytes = 128ull * 1024ull * 1024ull;
            static constexpr std::size_t kMaximumSets = 1u << 20u;
            static constexpr std::uint64_t kAllocationChargeBytes = 32u;

            struct Slot
            {
                gbwt::CompressedRecord record;
                TargetedLFRunWindow window;
                LFCacheNode node = LF_CACHE_EMPTY_NODE;

                void clear_window() noexcept { window.clear(); }
            };

            static bool cache_disabled_by_env()
            {
                const char *value = std::getenv("BF_HAPLOBUBBLE_GBZ_LF_CACHE");
                return value != nullptr && value[0] == '0' && value[1] == '\0';
            }

            static std::uint64_t cache_budget_bytes()
            {
                if (cache_disabled_by_env())
                    return 0u;
                return kDefaultCacheBudgetBytes;
            }

            static std::size_t choose_set_count(std::size_t raw_nodes, std::uint64_t budget_bytes)
            {
                if (budget_bytes == 0u)
                    return 0u;
                const std::uint64_t bytes_per_set =
                    static_cast<std::uint64_t>(sizeof(Slot)) * 2u + 1u;
                if (bytes_per_set == 0u)
                    return 0u;
                const std::uint64_t base_budget = budget_bytes / 2u;
                const std::uint64_t max_sets_by_budget = base_budget / bytes_per_set;
                if (max_sets_by_budget == 0u)
                    return 0u;
                std::size_t wanted = kMaximumSets;
                if (raw_nodes <= kMaximumSets / 2u)
                {
                    wanted = std::max<std::size_t>(1u, raw_nodes * 2u);
                }
                const std::uint64_t limited64 =
                    std::min<std::uint64_t>(static_cast<std::uint64_t>(wanted), max_sets_by_budget);
                std::size_t result = 1u;
                while (result <= static_cast<std::size_t>(limited64 / 2u))
                    result <<= 1u;
                return result;
            }

            static std::uint64_t record_charge(const gbwt::CompressedRecord &record)
            {
                const std::uint64_t capacity =
                    static_cast<std::uint64_t>(record.outgoing.capacity());
                if (capacity == 0u)
                    return 0u;
                if (capacity >
                    (std::numeric_limits<std::uint64_t>::max() - kAllocationChargeBytes) /
                        sizeof(gbwt::edge_type))
                {
                    throw std::overflow_error(
                        "haplobubble targeted GBZ LF cache record size overflow");
                }
                return capacity * sizeof(gbwt::edge_type) + kAllocationChargeBytes;
            }

            gbwt::edge_type cached_lf(Slot &slot, gbwt::short_type offset)
            {
                const TargetedLFRunLookup lookup = lookup_targeted_lf_run_window(
                    slot.window, offset,
                    [&](gbwt::short_type exact_offset, gbwt::range_type &run,
                        gbwt::size_type &run_id)
                    { return slot.record.LF(exact_offset, run, run_id); });
                if (lookup.derived_from_window)
                {
                    increment(run_window_hits_,
                              "haplobubble targeted GBZ LF run-window hit counter overflow");
                }
                return lookup.result;
            }

            static void increment(std::uint64_t &value, const char *message)
            {
                if (value == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error(message);
                }
                ++value;
            }

            void disable()
            {
                set_count_ = 0u;
                set_mask_ = 0u;
                cache_bytes_ = 0u;
                peak_cache_bytes_ = 0u;
                std::vector<Slot>().swap(slots_);
                std::vector<std::uint8_t>().swap(victims_);
            }

            const gbwt::GBWT &index_;
            std::uint64_t budget_bytes_ = 0u;
            std::size_t set_count_ = 0u;
            std::size_t set_mask_ = 0u;
            std::vector<Slot> slots_;
            std::vector<std::uint8_t> victims_;
            std::uint64_t cache_bytes_ = 0u;
            std::uint64_t peak_cache_bytes_ = 0u;
            std::uint64_t hits_ = 0u;
            std::uint64_t misses_ = 0u;
            std::uint64_t run_window_hits_ = 0u;
        };

        [[noreturn]] void gbz_fail(const std::string &message)
        {
            throw GbzPathParseError(message);
        }

        std::string path_label(std::uint64_t path_id)
        {
            return "gbwt:" + std::to_string(path_id);
        }

        std::uint64_t pack_targeted_side(std::size_t endpoint_id, bool reverse)
        {
            if (endpoint_id > (std::numeric_limits<std::uint64_t>::max() >> 1u))
            {
                throw std::length_error("too many haplobubble compact endpoints");
            }
            return (static_cast<std::uint64_t>(endpoint_id) << 1u) |
                   static_cast<std::uint64_t>(reverse);
        }

        void mark_candidate_name_used(const CompactIdCandidates &candidates,
                                      std::vector<std::uint8_t> &used, const CompactSide &side)
        {
            if (side.name >= candidates.names.size())
            {
                gbz_fail("haplobubble compact candidate references an unknown local name");
            }
            used[side.name] = 1u;
        }

        bool parse_canonical_uint64_view(std::string_view value, std::uint64_t &output)
        {
            if (value.empty())
                return false;
            if (value.size() > 1u && value.front() == '0')
                return false;
            std::uint64_t result = 0u;
            for (char ch : value)
            {
                if (ch < '0' || ch > '9')
                    return false;
                const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
                if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10u)
                {
                    return false;
                }
                result = result * 10u + digit;
            }
            output = result;
            return true;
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

    CompactIndex build_gbz_compact_index_targeted(const gbwtgraph::GBZ &gbz,
                                                  CompactIdCandidates candidates,
                                                  CompactSelection selection, bool include_trivial,
                                                  bool include_superbubbles,
                                                  bool include_ultrabubbles,
                                                  bool presence_only_for_tsv)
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
        const gbwt::size_type path_count_gbwt = sequence_count / 2u;
        if (path_count_gbwt >
            static_cast<gbwt::size_type>(std::numeric_limits<std::uint64_t>::max()))
        {
            gbz_fail("GBZ path count overflows uint64_t");
        }

        CompactIndex result;
        result.selection = selection;
        result.include_trivial = include_trivial;
        result.include_superbubbles = include_superbubbles;
        result.include_ultrabubbles = include_ultrabubbles;
        result.path_count = static_cast<std::uint64_t>(path_count_gbwt);
        if (path_count_gbwt >
            static_cast<gbwt::size_type>(std::numeric_limits<CompactPathId>::max()))
        {
            gbz_fail("GBZ path count exceeds the haplobubble compact in-memory path-id range");
        }

        std::vector<std::uint8_t> candidate_name_used(candidates.names.size(), 0u);
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            for (const CompactSide &side : clique.endpoints)
            {
                mark_candidate_name_used(candidates, candidate_name_used, side);
            }
        }
        constexpr std::uint8_t known_topologies =
            TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep;
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            mark_candidate_name_used(candidates, candidate_name_used, pair.first);
            mark_candidate_name_used(candidates, candidate_name_used, pair.second);
            if (pair.topology_mask == 0u || (pair.topology_mask & ~known_topologies) != 0u ||
                (pair.nontrivial_topology_mask & ~pair.topology_mask) != 0u)
            {
                gbz_fail("haplobubble compact candidate has an invalid topology");
            }
        }

        bool numeric_candidates = true;
        std::vector<std::uint64_t> numeric_endpoint_values;
        numeric_endpoint_values.reserve(candidates.names.size());
        std::vector<std::uint64_t> candidate_numeric(candidates.names.size(), 0u);
        std::vector<std::size_t> endpoint_name_ids;
        endpoint_name_ids.reserve(candidates.names.size());
        for (std::size_t i = 0u; i < candidates.names.size(); ++i)
        {
            if (candidate_name_used[i] == 0u)
                continue;
            if (candidates.names[i].empty())
            {
                gbz_fail("haplobubble compact candidate name table has an empty name");
            }
            std::uint64_t value = 0u;
            if (numeric_candidates && parse_canonical_uint64_view(candidates.names[i], value))
            {
                candidate_numeric[i] = value;
                numeric_endpoint_values.push_back(value);
            }
            else
            {
                numeric_candidates = false;
            }
            endpoint_name_ids.push_back(i);
        }

        constexpr std::uint32_t no_endpoint32 = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::uint32_t> candidate_ids(candidates.names.size(), no_endpoint32);
        std::vector<std::uint32_t> dense_numeric_lookup;
        std::uint64_t dense_numeric_base = 0u;
        std::vector<std::uint64_t> sparse_numeric_values;

        if (numeric_candidates && !numeric_endpoint_values.empty())
        {
            std::sort(numeric_endpoint_values.begin(), numeric_endpoint_values.end());
            numeric_endpoint_values.erase(
                std::unique(numeric_endpoint_values.begin(), numeric_endpoint_values.end()),
                numeric_endpoint_values.end());
            if (numeric_endpoint_values.size() >=
                static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                throw std::length_error("too many haplobubble compact endpoints");
            }
            result.endpoints.reserve(numeric_endpoint_values.size());
            for (const std::uint64_t value : numeric_endpoint_values)
            {
                result.endpoints.push_back({std::to_string(value), {}, {}});
            }
            const std::uint64_t min_value = numeric_endpoint_values.front();
            const std::uint64_t max_value = numeric_endpoint_values.back();
            const std::uint64_t distance = max_value - min_value;
            const std::uint64_t endpoint_budget =
                static_cast<std::uint64_t>(numeric_endpoint_values.size()) * 8u + 1000000u;
            if (distance < 250000000ull && distance < endpoint_budget &&
                distance < static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                const std::uint64_t span = distance + 1u;
                dense_numeric_base = min_value;
                dense_numeric_lookup.assign(static_cast<std::size_t>(span), no_endpoint32);
                for (std::size_t endpoint_id = 0u; endpoint_id < numeric_endpoint_values.size();
                     ++endpoint_id)
                {
                    dense_numeric_lookup[static_cast<std::size_t>(
                        numeric_endpoint_values[endpoint_id] - dense_numeric_base)] =
                        static_cast<std::uint32_t>(endpoint_id);
                }
            }
            else
            {
                sparse_numeric_values = numeric_endpoint_values;
            }
            const auto lookup_numeric_endpoint = [&](std::uint64_t value) -> std::uint32_t
            {
                if (!dense_numeric_lookup.empty())
                {
                    if (value < dense_numeric_base)
                        return no_endpoint32;
                    const std::uint64_t offset = value - dense_numeric_base;
                    if (offset >= dense_numeric_lookup.size())
                        return no_endpoint32;
                    return dense_numeric_lookup[static_cast<std::size_t>(offset)];
                }
                const auto found = std::lower_bound(sparse_numeric_values.begin(),
                                                    sparse_numeric_values.end(), value);
                if (found == sparse_numeric_values.end() || *found != value)
                {
                    return no_endpoint32;
                }
                return static_cast<std::uint32_t>(found - sparse_numeric_values.begin());
            };
            for (std::size_t i = 0u; i < candidates.names.size(); ++i)
            {
                if (candidate_name_used[i] == 0u)
                    continue;
                const std::uint32_t endpoint_id = lookup_numeric_endpoint(candidate_numeric[i]);
                if (endpoint_id == no_endpoint32)
                {
                    throw std::logic_error(
                        "haplobubble targeted GBZ candidate endpoint disappeared");
                }
                candidate_ids[i] = endpoint_id;
            }
        }
        else
        {
            numeric_candidates = false;
            const auto by_candidate_name = [&](std::size_t left, std::size_t right)
            { return candidates.names[left] < candidates.names[right]; };
            std::sort(endpoint_name_ids.begin(), endpoint_name_ids.end(), by_candidate_name);
            endpoint_name_ids.erase(
                std::unique(endpoint_name_ids.begin(), endpoint_name_ids.end(),
                            [&](std::size_t left, std::size_t right)
                            { return candidates.names[left] == candidates.names[right]; }),
                endpoint_name_ids.end());
            if (endpoint_name_ids.size() >=
                static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                throw std::length_error("too many haplobubble compact endpoints");
            }
            result.endpoints.reserve(endpoint_name_ids.size());
            std::unordered_map<std::string_view, std::uint32_t> endpoint_by_name;
            endpoint_by_name.reserve(endpoint_name_ids.size() * 2u + 1u);
            for (std::size_t endpoint_id = 0u; endpoint_id < endpoint_name_ids.size();
                 ++endpoint_id)
            {
                result.endpoints.push_back(
                    {candidates.names[endpoint_name_ids[endpoint_id]], {}, {}});
                endpoint_by_name.emplace(std::string_view(result.endpoints.back().name),
                                         static_cast<std::uint32_t>(endpoint_id));
            }
            for (std::size_t i = 0u; i < candidates.names.size(); ++i)
            {
                if (candidate_name_used[i] == 0u)
                    continue;
                const auto found = endpoint_by_name.find(std::string_view(candidates.names[i]));
                if (found == endpoint_by_name.end())
                {
                    throw std::logic_error(
                        "haplobubble targeted GBZ candidate endpoint disappeared");
                }
                candidate_ids[i] = found->second;
            }
            endpoint_name_ids.clear();
            endpoint_name_ids.shrink_to_fit();
            endpoint_by_name.clear();
        }

        result.snarls.reserve(candidates.snarls.size());
        for (const CompactIdSnarlClique &source : candidates.snarls)
        {
            if (source.endpoints.size() < 2u)
                continue;
            CompactCliqueRecord clique;
            clique.default_nontrivial = source.default_nontrivial;
            clique.sides.reserve(source.endpoints.size());
            for (const CompactSide &side : source.endpoints)
            {
                const std::uint32_t endpoint_id = candidate_ids[side.name];
                if (endpoint_id == no_endpoint32)
                {
                    gbz_fail("haplobubble compact snarl references an unresolved endpoint");
                }
                clique.sides.push_back(pack_targeted_side(endpoint_id, side.reverse));
            }
            clique.trivial_pairs.reserve(source.trivial_pairs.size());
            for (const auto &pair : source.trivial_pairs)
            {
                if (pair.first >= source.endpoints.size() ||
                    pair.second >= source.endpoints.size() || pair.first == pair.second)
                {
                    gbz_fail("haplobubble compact snarl has an invalid trivial pair");
                }
                clique.trivial_pairs.emplace_back(pair.first, pair.second);
            }
            result.snarls.push_back(std::move(clique));
        }

        if (std::getenv("BF_DEBUG_HAPLOBUBBLE_TIMING") != nullptr)
        {
            std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_index_inputs"
                      << " paths=" << static_cast<std::uint64_t>(path_count_gbwt)
                      << " graph_nodes=" << static_cast<std::uint64_t>(graph.get_node_count())
                      << " graph_segments="
                      << (graph.has_segment_names() ? graph.segments.size() : 0u)
                      << " endpoint_count=" << result.endpoints.size()
                      << " snarl_cliques=" << candidates.snarls.size()
                      << " explicit_pairs=" << candidates.explicit_pairs.size()
                      << " numeric_candidates=" << (numeric_candidates ? 1 : 0)
                      << " presence_only=" << (presence_only_for_tsv ? 1 : 0) << "\n";
        }

        result.explicit_pairs.reserve(candidates.explicit_pairs.size());
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            const std::uint32_t first = candidate_ids[pair.first.name];
            const std::uint32_t second = candidate_ids[pair.second.name];
            if (first == no_endpoint32 || second == no_endpoint32)
            {
                gbz_fail("haplobubble compact explicit pair references an unresolved endpoint");
            }
            if (first == second)
            {
                gbz_fail("haplobubble compact candidate has an invalid topology");
            }
            result.explicit_pairs.push_back({pack_targeted_side(first, pair.first.reverse),
                                             pack_targeted_side(second, pair.second.reverse),
                                             pair.topology_mask, pair.nontrivial_topology_mask});
        }

        candidate_name_used.clear();
        candidate_name_used.shrink_to_fit();
        candidate_numeric.clear();
        candidate_numeric.shrink_to_fit();
        numeric_endpoint_values.clear();
        numeric_endpoint_values.shrink_to_fit();
        endpoint_name_ids.clear();
        endpoint_name_ids.shrink_to_fit();

        if (graph.get_node_count() == 0u || result.endpoints.empty())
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
        std::vector<std::uint32_t> node_to_endpoint(span, no_endpoint32);
        const auto node_offset = [&](handlegraph::nid_t node)
        { return gbz_parser_detail::node_offset(node, min_node, span); };

        if (numeric_candidates)
        {
            const auto lookup_numeric_endpoint = [&](std::uint64_t value) -> std::uint32_t
            {
                if (!dense_numeric_lookup.empty())
                {
                    if (value < dense_numeric_base)
                        return no_endpoint32;
                    const std::uint64_t offset = value - dense_numeric_base;
                    if (offset >= dense_numeric_lookup.size())
                        return no_endpoint32;
                    return dense_numeric_lookup[static_cast<std::size_t>(offset)];
                }
                const auto found = std::lower_bound(sparse_numeric_values.begin(),
                                                    sparse_numeric_values.end(), value);
                if (found == sparse_numeric_values.end() || *found != value)
                {
                    return no_endpoint32;
                }
                return static_cast<std::uint32_t>(found - sparse_numeric_values.begin());
            };
            if (graph.has_segment_names())
            {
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
                    std::uint64_t value = 0u;
                    if (parse_canonical_uint64_view(graph.segments.view(segment), value))
                    {
                        const std::uint32_t endpoint_id = lookup_numeric_endpoint(value);
                        if (endpoint_id != no_endpoint32 && graph.has_node(first))
                        {
                            const std::size_t begin = node_offset(first);
                            const std::uint64_t count64 = static_cast<std::uint64_t>(limit) -
                                                          static_cast<std::uint64_t>(first);
                            if (count64 > static_cast<std::uint64_t>(span - begin))
                            {
                                gbz_fail("GBZ has an invalid segment translation");
                            }
                            std::fill_n(node_to_endpoint.begin() + begin,
                                        static_cast<std::size_t>(count64), endpoint_id);
                        }
                    }
                    boundary = next;
                }
            }
            else
            {
                graph.for_each_handle(
                    [&](const handlegraph::handle_t &handle)
                    {
                        const handlegraph::nid_t node = graph.get_id(handle);
                        const std::uint32_t endpoint_id =
                            lookup_numeric_endpoint(static_cast<std::uint64_t>(node));
                        if (endpoint_id != no_endpoint32)
                        {
                            node_to_endpoint[node_offset(node)] = endpoint_id;
                        }
                        return true;
                    });
            }
        }
        else
        {
            std::unordered_map<std::string_view, std::uint32_t> endpoint_by_name;
            endpoint_by_name.reserve(result.endpoints.size() * 2u + 1u);
            for (std::size_t endpoint_id = 0u; endpoint_id < result.endpoints.size(); ++endpoint_id)
            {
                endpoint_by_name.emplace(std::string_view(result.endpoints[endpoint_id].name),
                                         static_cast<std::uint32_t>(endpoint_id));
            }
            if (graph.has_segment_names())
            {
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
                    const auto found = endpoint_by_name.find(graph.segments.view(segment));
                    if (found != endpoint_by_name.end() && graph.has_node(first))
                    {
                        const std::size_t begin = node_offset(first);
                        const std::uint64_t count64 =
                            static_cast<std::uint64_t>(limit) - static_cast<std::uint64_t>(first);
                        if (count64 > static_cast<std::uint64_t>(span - begin))
                        {
                            gbz_fail("GBZ has an invalid segment translation");
                        }
                        std::fill_n(node_to_endpoint.begin() + begin,
                                    static_cast<std::size_t>(count64), found->second);
                    }
                    boundary = next;
                }
            }
            else
            {
                graph.for_each_handle(
                    [&](const handlegraph::handle_t &handle)
                    {
                        const handlegraph::nid_t node = graph.get_id(handle);
                        const auto found = endpoint_by_name.find(std::to_string(node));
                        if (found != endpoint_by_name.end())
                        {
                            node_to_endpoint[node_offset(node)] = found->second;
                        }
                        return true;
                    });
            }
        }

        dense_numeric_lookup.clear();
        dense_numeric_lookup.shrink_to_fit();
        sparse_numeric_values.clear();
        sparse_numeric_values.shrink_to_fit();
        candidate_ids.clear();
        candidate_ids.shrink_to_fit();
        CompactIdCandidates().names.swap(candidates.names);
        CompactIdCandidates().snarls.swap(candidates.snarls);
        CompactIdCandidates().explicit_pairs.swap(candidates.explicit_pairs);

        if (presence_only_for_tsv)
        {
            std::vector<std::uint8_t> local_seen(result.endpoints.size(), 0u);
            std::vector<std::uint32_t> touched;
            TargetedLFCache lf_cache(index, graph.get_node_count());
            std::uint64_t scanned_paths = 0u;
            std::uint64_t scanned_steps = 0u;
            std::uint64_t endpoint_hits = 0u;

            for (gbwt::size_type path_id = 0u; path_id < path_count_gbwt; ++path_id)
            {
                const gbwt::size_type forward = gbwt::Path::encode(path_id, false);
                gbwt::edge_type position = index.start(forward);
                if (position == gbwt::invalid_edge() || !index.contains(position) ||
                    position.first == gbwt::ENDMARKER)
                {
                    gbz_fail("GBZ contains an empty forward path " + path_label(path_id));
                }
                touched.clear();
                while (position.first != gbwt::ENDMARKER)
                {
                    const gbwt::size_type raw_id = gbwt::Node::id(position.first);
                    if (raw_id == 0u ||
                        raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        gbz_fail("GBZ path contains an invalid node id in " + path_label(path_id));
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                    if (node >= min_node && node <= max_node)
                    {
                        const std::uint32_t endpoint_id = node_to_endpoint[node_offset(node)];
                        if (endpoint_id != no_endpoint32 && local_seen[endpoint_id] == 0u)
                        {
                            local_seen[endpoint_id] = 1u;
                            touched.push_back(endpoint_id);
                            ++endpoint_hits;
                        }
                    }
                    ++scanned_steps;
                    position = lf_cache.advance(position);
                }
                const CompactPathId posting_path_id = static_cast<CompactPathId>(path_id);
                for (const std::uint32_t endpoint_id : touched)
                {
                    result.endpoints[endpoint_id].single_paths.push_back(posting_path_id);
                    local_seen[endpoint_id] = 0u;
                }
                ++scanned_paths;
            }

            std::uint64_t final_postings = 0u;
            for (const CompactEndpointProfile &endpoint : result.endpoints)
            {
                final_postings += static_cast<std::uint64_t>(endpoint.single_paths.size());
            }
            if (std::getenv("BF_DEBUG_HAPLOBUBBLE_TIMING") != nullptr)
            {
                std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_scan"
                          << " scanned_paths=" << scanned_paths
                          << " scanned_steps=" << scanned_steps
                          << " endpoint_hits=" << endpoint_hits
                          << " final_postings=" << final_postings
                          << " lf_cache_sets=" << lf_cache.set_count()
                          << " lf_cache_peak_bytes=" << lf_cache.peak_cache_bytes()
                          << " lf_cache_hits=" << lf_cache.hits()
                          << " lf_cache_misses=" << lf_cache.misses()
                          << " lf_run_window_hits=" << lf_cache.run_window_hits() << "\n";
            }
            return result;
        }

        std::vector<std::uint8_t> local_counts(result.endpoints.size(), 0u);
        std::vector<std::uint32_t> touched;
        TargetedLFCache lf_cache(index, graph.get_node_count());
        std::uint64_t scanned_paths = 0u;
        std::uint64_t scanned_steps = 0u;
        std::uint64_t endpoint_hits = 0u;
        for (gbwt::size_type path_id = 0u; path_id < path_count_gbwt; ++path_id)
        {
            const gbwt::size_type forward = gbwt::Path::encode(path_id, false);
            gbwt::edge_type position = index.start(forward);
            if (position == gbwt::invalid_edge() || !index.contains(position) ||
                position.first == gbwt::ENDMARKER)
            {
                gbz_fail("GBZ contains an empty forward path " + path_label(path_id));
            }
            touched.clear();
            while (position.first != gbwt::ENDMARKER)
            {
                const gbwt::node_type encoded = position.first;
                const gbwt::size_type raw_id = gbwt::Node::id(encoded);
                if (raw_id == 0u || raw_id > static_cast<gbwt::size_type>(
                                                 std::numeric_limits<handlegraph::nid_t>::max()))
                {
                    gbz_fail("GBZ path contains an invalid node id in " + path_label(path_id));
                }
                const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                if (node >= min_node && node <= max_node)
                {
                    const std::uint32_t endpoint_id = node_to_endpoint[node_offset(node)];
                    if (endpoint_id != no_endpoint32)
                    {
                        std::uint8_t &count = local_counts[endpoint_id];
                        if (count == 0u)
                            touched.push_back(endpoint_id);
                        if (count < 2u)
                            ++count;
                        ++endpoint_hits;
                    }
                }
                ++scanned_steps;
                position = lf_cache.advance(position);
            }
            const CompactPathId posting_path_id = static_cast<CompactPathId>(path_id);
            for (const std::uint32_t endpoint_id : touched)
            {
                if (local_counts[endpoint_id] == 1u)
                {
                    result.endpoints[endpoint_id].single_paths.push_back(posting_path_id);
                }
                else
                {
                    result.endpoints[endpoint_id].multivisit_paths.push_back(posting_path_id);
                }
                local_counts[endpoint_id] = 0u;
            }
            ++scanned_paths;
        }

        if (std::getenv("BF_DEBUG_HAPLOBUBBLE_TIMING") != nullptr)
        {
            std::uint64_t final_single_postings = 0u;
            std::uint64_t final_multivisit_postings = 0u;
            for (const CompactEndpointProfile &endpoint : result.endpoints)
            {
                final_single_postings += static_cast<std::uint64_t>(endpoint.single_paths.size());
                final_multivisit_postings +=
                    static_cast<std::uint64_t>(endpoint.multivisit_paths.size());
            }
            std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_exact_scan"
                      << " scanned_paths=" << scanned_paths << " scanned_steps=" << scanned_steps
                      << " endpoint_hits=" << endpoint_hits
                      << " final_single_postings=" << final_single_postings
                      << " final_multivisit_postings=" << final_multivisit_postings
                      << " lf_cache_sets=" << lf_cache.set_count()
                      << " lf_cache_peak_bytes=" << lf_cache.peak_cache_bytes()
                      << " lf_cache_hits=" << lf_cache.hits()
                      << " lf_cache_misses=" << lf_cache.misses()
                      << " lf_run_window_hits=" << lf_cache.run_window_hits() << "\n";
        }

        return result;
    }

}
