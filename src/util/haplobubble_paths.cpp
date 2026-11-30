// Reads the haplotype paths from GFA and GBZ files for the haplobubble steps.

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <gbwt/fast_locate.h>
#include <gbwt/internal.h>
#include <gbwt/support.h>
#include <gbwtgraph/gbz.h>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "util/haplobubble.hpp"
#include "io/partitioned_input.hpp"
#include "util/index_haplotypes.hpp"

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

}

// Reads haplotype paths from a GBZ file and finds which paths visit each bubble end.
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <unordered_map>
#include <fstream>
#include <limits>
#include <cstdint>
#include <unistd.h>
#include <sys/stat.h>
#include <cstring>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <utility>
#include <string_view>
#include <iostream>
#include <memory>
#include <vector>
#include <stdexcept>

namespace haplobubble
{
    namespace
    {

        // Like record.LF() for each sorted offset, but scans the record's runs only once
        template <class Iterator>
        void lf_sorted_loop(const gbwt::CompressedRecord &record,
                            const std::vector<gbwt::size_type> &offsets,
                            std::vector<gbwt::edge_type> &results,
                            std::vector<gbwt::range_type> &runs)
        {
            results.resize(offsets.size());
            runs.resize(offsets.size());
            if (offsets.empty())
                return;
            Iterator iter(record);
            gbwt::size_type previous = 0;
            bool have_previous = false;
            for (std::size_t k = 0; k < offsets.size(); ++k)
            {
                const gbwt::size_type i = offsets[k];
                if (have_previous && i < previous)
                    throw std::invalid_argument("LF over a record requires sorted offsets");
                previous = i;
                have_previous = true;
                const gbwt::edge_type result = iter.edgeAt(i);
                gbwt::range_type run(1, 0);
                if (result.first == gbwt::ENDMARKER)
                {
                    run.first = run.second = i;
                }
                else if (result != gbwt::invalid_edge())
                {
                    run.first = iter.offset() - iter->second;
                    run.second = iter.offset() - 1;
                }
                results[k] = result;
                runs[k] = run;
            }
        }

        void lf_sorted(const gbwt::CompressedRecord &record,
                       const std::vector<gbwt::size_type> &offsets,
                       std::vector<gbwt::edge_type> &results, std::vector<gbwt::range_type> &runs)
        {
            if (record.outdegree() == 0)
            {
                results.assign(offsets.size(), gbwt::invalid_edge());
                runs.assign(offsets.size(), gbwt::range_type(1, 0));
                return;
            }
            if (record.outdegree() <= gbwt::MAX_OUTDEGREE_FOR_ARRAY)
                lf_sorted_loop<gbwt::CompressedRecordArrayIterator>(record, offsets, results, runs);
            else
                lf_sorted_loop<gbwt::CompressedRecordFullIterator>(record, offsets, results, runs);
        }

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
            gbwt::size_type begin = 1u;
            gbwt::size_type end = 0u;

            void clear() noexcept
            {
                at_begin = gbwt::invalid_edge();
                begin = 1u;
                end = 0u;
            }

            bool contains(gbwt::size_type offset) const noexcept
            {
                return at_begin != gbwt::invalid_edge() && begin <= offset && offset <= end;
            }
        };

        struct TargetedLFStep
        {
            gbwt::edge_type result = gbwt::invalid_edge();
            gbwt::range_type run = gbwt::range_type(1u, 0u);
            bool derived_from_window = false;
        };

        struct TargetedJumpWindow
        {
            gbwt::edge_type terminal_at_begin = gbwt::invalid_edge();
            gbwt::size_type begin = 1u;
            gbwt::size_type end = 0u;
            std::uint64_t distance = 0u;

            void clear() noexcept
            {
                terminal_at_begin = gbwt::invalid_edge();
                begin = 1u;
                end = 0u;
                distance = 0u;
            }

            bool contains(gbwt::size_type offset) const noexcept
            {
                return distance != 0u && terminal_at_begin != gbwt::invalid_edge() &&
                       begin <= offset && offset <= end;
            }
        };

        struct TargetedJumpResult
        {
            gbwt::edge_type terminal = gbwt::invalid_edge();
            std::uint64_t distance = 0u;
            bool hit = false;
        };

        template <class ExactLF>
        TargetedLFStep lookup_targeted_lf_run_window(TargetedLFRunWindow &window,
                                                     gbwt::size_type offset, ExactLF &&exact_lf)
        {
            if (window.contains(offset))
            {
                gbwt::edge_type result = window.at_begin;
                const gbwt::size_type delta = offset - window.begin;
                if (delta <= std::numeric_limits<decltype(result.second)>::max() - result.second)
                {
                    result.second += static_cast<decltype(result.second)>(delta);
                    return {result, gbwt::range_type(window.begin, window.end), true};
                }
            }

            gbwt::range_type run(0u, 0u);
            gbwt::size_type run_id = 0u;
            const gbwt::edge_type result = std::forward<ExactLF>(exact_lf)(offset, run, run_id);
            window.clear();
            if (result != gbwt::invalid_edge() && run.first <= offset && offset <= run.second)
            {
                const gbwt::size_type delta = offset - run.first;
                if (delta <= result.second)
                {
                    window.begin = run.first;
                    window.end = run.second;
                    window.at_begin = result;
                    window.at_begin.second -= static_cast<decltype(window.at_begin.second)>(delta);
                }
            }
            return {result, run, false};
        }

        std::uint64_t read_env_u64_relaxed(const char *name, std::uint64_t fallback)
        {
            const char *value = std::getenv(name);
            if (value == nullptr || value[0] == '\0')
                return fallback;
            char *end = nullptr;
            const unsigned long long parsed = std::strtoull(value, &end, 10);
            if (end == value || *end != '\0')
                return fallback;
            return static_cast<std::uint64_t>(parsed);
        }

        std::uint64_t read_env_mib_relaxed(const char *name, std::uint64_t fallback_bytes)
        {
            const std::uint64_t mib =
                read_env_u64_relaxed(name, fallback_bytes / (1024ull * 1024ull));
            if (mib == 0u)
                return 0u;
            if (mib > std::numeric_limits<std::uint64_t>::max() / (1024ull * 1024ull))
            {
                return fallback_bytes;
            }
            return mib * 1024ull * 1024ull;
        }

        std::size_t read_env_size_relaxed(const char *name, std::size_t fallback)
        {
            const std::uint64_t parsed =
                read_env_u64_relaxed(name, static_cast<std::uint64_t>(fallback));
            if (parsed == 0u)
                return 0u;
            if (parsed > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                return fallback;
            }
            return static_cast<std::size_t>(parsed);
        }

        class TargetedLFCache
        {
          public:
            TargetedLFCache(const gbwt::GBWT &index, std::size_t raw_nodes)
                : index_(index), budget_bytes_(cache_budget_bytes()),
                  target_jump_enabled_(!target_jump_disabled_by_env())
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

            TargetedLFStep advance_with_run(gbwt::edge_type position)
            {
                if (position.first == gbwt::ENDMARKER)
                {
                    throw std::logic_error(
                        "haplobubble targeted GBZ LF cache cannot advance the endmarker");
                }
                if (set_count_ == 0u)
                {
                    gbwt::CompressedRecord decoded = index_.record(position.first);
                    gbwt::range_type run(0u, 0u);
                    gbwt::size_type run_id = 0u;
                    return {decoded.LF(position.second, run, run_id), run, false};
                }

                const std::size_t set = cache_set(position.first);
                Slot &first = slots_[set * 2u];
                Slot &second = slots_[set * 2u + 1u];
                if (first.node == position.first)
                {
                    increment(hits_, "haplobubble targeted GBZ LF cache hit counter overflow");
                    return cached_lf_step(first, position.second);
                }
                if (second.node == position.first)
                {
                    increment(hits_, "haplobubble targeted GBZ LF cache hit counter overflow");
                    return cached_lf_step(second, position.second);
                }

                increment(misses_, "haplobubble targeted GBZ LF cache miss counter overflow");
                gbwt::CompressedRecord decoded = index_.record(position.first);
                gbwt::range_type run(0u, 0u);
                gbwt::size_type run_id = 0u;
                const gbwt::edge_type advanced = decoded.LF(position.second, run, run_id);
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
                    selected->clear_windows();
                    victims_[set] ^= 1u;
                    peak_cache_bytes_ = std::max(peak_cache_bytes_, cache_bytes_);
                }
                return {advanced, run, false};
            }

            gbwt::edge_type advance(gbwt::edge_type position)
            {
                return advance_with_run(position).result;
            }

            TargetedJumpResult try_target_jump(gbwt::edge_type position)
            {
                if (!target_jump_enabled_ || set_count_ == 0u || position.first == gbwt::ENDMARKER)
                {
                    return {};
                }
                Slot *slot = lookup_resident_slot(position.first);
                if (slot == nullptr)
                    return {};
                for (TargetedJumpWindow &window : slot->jump_windows)
                {
                    if (!window.contains(position.second))
                        continue;
                    gbwt::edge_type terminal = window.terminal_at_begin;
                    const gbwt::size_type delta = position.second - window.begin;
                    if (terminal.first != gbwt::ENDMARKER)
                    {
                        if (delta >
                            std::numeric_limits<decltype(terminal.second)>::max() - terminal.second)
                        {
                            continue;
                        }
                        terminal.second += static_cast<decltype(terminal.second)>(delta);
                    }
                    else
                    {
                        terminal.second = 0u;
                    }
                    increment(target_jump_hits_,
                              "haplobubble targeted GBZ jump hit counter overflow");
                    add_counter(target_jump_hops_reused_, window.distance,
                                "haplobubble targeted GBZ jump hop counter overflow");
                    return {terminal, window.distance, true};
                }
                return {};
            }

            void maybe_install_target_jump(gbwt::edge_type origin, gbwt::size_type begin,
                                           gbwt::size_type end, gbwt::edge_type terminal_at_begin,
                                           std::uint64_t distance)
            {
                if (!target_jump_enabled_ || set_count_ == 0u || distance == 0u ||
                    origin.first == gbwt::ENDMARKER || terminal_at_begin == gbwt::invalid_edge() ||
                    begin > end || origin.second < begin || origin.second > end)
                {
                    return;
                }
                if (distance == 1u)
                {
                    increment(target_jump_singletons_,
                              "haplobubble targeted GBZ singleton jump counter overflow");
                    return;
                }
                Slot *slot = lookup_resident_slot(origin.first);
                if (slot == nullptr)
                    return;
                TargetedJumpWindow *selected = nullptr;
                for (TargetedJumpWindow &window : slot->jump_windows)
                {
                    if (window.distance == 0u)
                    {
                        selected = &window;
                        break;
                    }
                }
                if (selected == nullptr)
                {
                    selected = &slot->jump_windows[slot->jump_victim & 1u];
                    slot->jump_victim ^= 1u;
                }
                selected->begin = begin;
                selected->end = end;
                selected->terminal_at_begin = terminal_at_begin;
                selected->distance = distance;
                increment(target_jump_builds_,
                          "haplobubble targeted GBZ jump build counter overflow");
            }

            std::uint64_t hits() const noexcept { return hits_; }
            std::uint64_t misses() const noexcept { return misses_; }
            std::uint64_t run_window_hits() const noexcept { return run_window_hits_; }
            std::uint64_t target_jump_hits() const noexcept { return target_jump_hits_; }
            std::uint64_t target_jump_builds() const noexcept { return target_jump_builds_; }
            std::uint64_t target_jump_hops_reused() const noexcept
            {
                return target_jump_hops_reused_;
            }
            std::uint64_t target_jump_singletons() const noexcept
            {
                return target_jump_singletons_;
            }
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
                TargetedJumpWindow jump_windows[2];
                LFCacheNode node = LF_CACHE_EMPTY_NODE;
                std::uint8_t jump_victim = 0u;

                void clear_windows() noexcept
                {
                    window.clear();
                    jump_windows[0].clear();
                    jump_windows[1].clear();
                    jump_victim = 0u;
                }
            };

            static bool cache_disabled_by_env()
            {
                const char *value = std::getenv("BF_HAPLOBUBBLE_GBZ_LF_CACHE");
                return value != nullptr && value[0] == '0' && value[1] == '\0';
            }

            static bool target_jump_disabled_by_env()
            {
                const char *value = std::getenv("BF_HAPLOBUBBLE_GBZ_TARGET_JUMP");
                return value != nullptr && value[0] == '0' && value[1] == '\0';
            }

            static std::uint64_t cache_budget_bytes()
            {
                if (cache_disabled_by_env())
                    return 0u;
                return read_env_mib_relaxed("BF_HAPLOBUBBLE_GBZ_LF_CACHE_MB",
                                            kDefaultCacheBudgetBytes);
            }

            static std::size_t cache_max_sets()
            {
                return read_env_size_relaxed("BF_HAPLOBUBBLE_GBZ_LF_CACHE_MAX_SETS", kMaximumSets);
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
                const std::size_t maximum_sets = cache_max_sets();
                if (maximum_sets == 0u)
                    return 0u;
                std::size_t wanted = maximum_sets;
                if (raw_nodes <= maximum_sets / 2u)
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

            std::size_t cache_set(LFCacheNode node) const noexcept
            {
                return static_cast<std::size_t>(gbwt::wang_hash_64(node)) & set_mask_;
            }

            Slot *lookup_resident_slot(LFCacheNode node)
            {
                if (set_count_ == 0u)
                    return nullptr;
                const std::size_t set = cache_set(node);
                Slot &first = slots_[set * 2u];
                if (first.node == node)
                    return &first;
                Slot &second = slots_[set * 2u + 1u];
                if (second.node == node)
                    return &second;
                return nullptr;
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

            TargetedLFStep cached_lf_step(Slot &slot, gbwt::size_type offset)
            {
                const TargetedLFStep step = lookup_targeted_lf_run_window(
                    slot.window, offset,
                    [&](gbwt::size_type exact_offset, gbwt::range_type &run,
                        gbwt::size_type &run_id)
                    { return slot.record.LF(exact_offset, run, run_id); });
                if (step.derived_from_window)
                {
                    increment(run_window_hits_,
                              "haplobubble targeted GBZ LF run-window hit counter overflow");
                }
                return step;
            }

            static void increment(std::uint64_t &value, const char *message)
            {
                if (value == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error(message);
                }
                ++value;
            }

            static void add_counter(std::uint64_t &value, std::uint64_t delta, const char *message)
            {
                if (delta > std::numeric_limits<std::uint64_t>::max() - value)
                {
                    throw std::overflow_error(message);
                }
                value += delta;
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
            std::uint64_t target_jump_hits_ = 0u;
            std::uint64_t target_jump_builds_ = 0u;
            std::uint64_t target_jump_hops_reused_ = 0u;
            std::uint64_t target_jump_singletons_ = 0u;
            bool target_jump_enabled_ = true;
        };

        class TargetedJumpCache
        {
          public:
            explicit TargetedJumpCache(std::size_t raw_nodes)
                : budget_bytes_(cache_budget_bytes()), enabled_(!disabled_by_env())
            {
                if (!enabled_)
                    return;
                set_count_ = choose_set_count(raw_nodes, budget_bytes_);
                if (set_count_ == 0u)
                    return;
                set_mask_ = set_count_ - 1u;
                slots_.resize(set_count_ * kWays);
                victims_.resize(set_count_, 0u);
                cache_bytes_ = static_cast<std::uint64_t>(slots_.size()) * sizeof(Slot) +
                               static_cast<std::uint64_t>(victims_.size());
                if (cache_bytes_ > budget_bytes_)
                    clear();
            }

            TargetedJumpResult try_target_jump(gbwt::edge_type position)
            {
                if (!enabled_ || set_count_ == 0u || position.first == gbwt::ENDMARKER)
                {
                    return {};
                }
                Slot *slot = lookup(position.first);
                if (slot == nullptr)
                    return {};
                for (const TargetedJumpWindow &window : slot->windows)
                {
                    if (!window.contains(position.second))
                        continue;
                    gbwt::edge_type terminal = window.terminal_at_begin;
                    const gbwt::size_type delta = position.second - window.begin;
                    if (terminal.first != gbwt::ENDMARKER)
                    {
                        if (delta >
                            std::numeric_limits<decltype(terminal.second)>::max() - terminal.second)
                        {
                            continue;
                        }
                        terminal.second += static_cast<decltype(terminal.second)>(delta);
                    }
                    else
                    {
                        terminal.second = 0u;
                    }
                    increment(hits_, "haplobubble targeted GBZ jump-cache hit counter overflow");
                    add_counter(hops_reused_, window.distance,
                                "haplobubble targeted GBZ jump-cache hop counter overflow");
                    return {terminal, window.distance, true};
                }
                return {};
            }

            void maybe_install_target_jump(gbwt::edge_type origin, gbwt::size_type begin,
                                           gbwt::size_type end, gbwt::edge_type terminal_at_begin,
                                           std::uint64_t distance)
            {
                if (!enabled_ || set_count_ == 0u || distance == 0u ||
                    origin.first == gbwt::ENDMARKER || terminal_at_begin == gbwt::invalid_edge() ||
                    begin > end || origin.second < begin || origin.second > end)
                {
                    return;
                }
                if (distance == 1u)
                {
                    increment(singletons_,
                              "haplobubble targeted GBZ jump-cache singleton counter overflow");
                    return;
                }
                Slot &slot = resident_or_victim(origin.first);
                TargetedJumpWindow *selected = nullptr;
                for (TargetedJumpWindow &window : slot.windows)
                {
                    if (window.distance == 0u)
                    {
                        selected = &window;
                        break;
                    }
                    if (window.begin == begin && window.end == end && window.distance == distance &&
                        window.terminal_at_begin == terminal_at_begin)
                    {
                        return;
                    }
                }
                if (selected == nullptr)
                {
                    selected = &slot.windows[slot.victim & (kWindowsPerSlot - 1u)];
                    slot.victim =
                        static_cast<std::uint8_t>((slot.victim + 1u) & (kWindowsPerSlot - 1u));
                }
                selected->begin = begin;
                selected->end = end;
                selected->terminal_at_begin = terminal_at_begin;
                selected->distance = distance;
                increment(builds_, "haplobubble targeted GBZ jump-cache build counter overflow");
            }

            std::uint64_t hits() const noexcept { return hits_; }
            std::uint64_t builds() const noexcept { return builds_; }
            std::uint64_t hops_reused() const noexcept { return hops_reused_; }
            std::uint64_t singletons() const noexcept { return singletons_; }
            std::size_t set_count() const noexcept { return set_count_; }
            std::uint64_t cache_bytes() const noexcept { return cache_bytes_; }

          private:
            static constexpr std::uint64_t kDefaultBudgetBytes = 512ull * 1024ull * 1024ull;
            static constexpr std::size_t kMaximumSets = 1u << 20u;
            static constexpr std::size_t kWays = 2u;
            static constexpr std::uint8_t kWindowsPerSlot = 8u;
            static_assert((kWindowsPerSlot & (kWindowsPerSlot - 1u)) == 0u,
                          "jump-cache window count must be a power of two");

            struct Slot
            {
                LFCacheNode node = LF_CACHE_EMPTY_NODE;
                TargetedJumpWindow windows[kWindowsPerSlot];
                std::uint8_t victim = 0u;

                void reset(LFCacheNode new_node) noexcept
                {
                    node = new_node;
                    for (TargetedJumpWindow &window : windows)
                        window.clear();
                    victim = 0u;
                }
            };

            static bool disabled_by_env()
            {
                const char *value = std::getenv("BF_HAPLOBUBBLE_GBZ_TARGET_JUMP");
                return value != nullptr && value[0] == '0' && value[1] == '\0';
            }

            static std::uint64_t cache_budget_bytes()
            {
                return read_env_mib_relaxed("BF_HAPLOBUBBLE_GBZ_TARGET_JUMP_CACHE_MB",
                                            kDefaultBudgetBytes);
            }

            static std::size_t cache_max_sets()
            {
                return read_env_size_relaxed("BF_HAPLOBUBBLE_GBZ_TARGET_JUMP_CACHE_MAX_SETS",
                                             kMaximumSets);
            }

            static std::size_t choose_set_count(std::size_t raw_nodes, std::uint64_t budget_bytes)
            {
                if (budget_bytes == 0u)
                    return 0u;
                const std::uint64_t bytes_per_set =
                    static_cast<std::uint64_t>(sizeof(Slot)) * kWays + 1u;
                if (bytes_per_set == 0u)
                    return 0u;
                const std::uint64_t max_sets_by_budget = budget_bytes / bytes_per_set;
                if (max_sets_by_budget == 0u)
                    return 0u;
                const std::size_t maximum_sets = cache_max_sets();
                if (maximum_sets == 0u)
                    return 0u;
                std::size_t wanted = maximum_sets;
                if (raw_nodes <= maximum_sets / 2u)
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

            std::size_t cache_set(LFCacheNode node) const noexcept
            {
                return static_cast<std::size_t>(gbwt::wang_hash_64(node)) & set_mask_;
            }

            Slot *lookup(LFCacheNode node)
            {
                const std::size_t set = cache_set(node);
                for (std::size_t way = 0u; way < kWays; ++way)
                {
                    Slot &slot = slots_[set * kWays + way];
                    if (slot.node == node)
                        return &slot;
                }
                return nullptr;
            }

            Slot &resident_or_victim(LFCacheNode node)
            {
                const std::size_t set = cache_set(node);
                for (std::size_t way = 0u; way < kWays; ++way)
                {
                    Slot &slot = slots_[set * kWays + way];
                    if (slot.node == node)
                        return slot;
                    if (slot.node == LF_CACHE_EMPTY_NODE)
                    {
                        slot.reset(node);
                        return slot;
                    }
                }
                const std::size_t victim_way = victims_[set] & (kWays - 1u);
                victims_[set] = static_cast<std::uint8_t>((victims_[set] + 1u) & (kWays - 1u));
                Slot &slot = slots_[set * kWays + victim_way];
                slot.reset(node);
                return slot;
            }

            static void increment(std::uint64_t &value, const char *message)
            {
                if (value == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error(message);
                }
                ++value;
            }

            static void add_counter(std::uint64_t &value, std::uint64_t delta, const char *message)
            {
                if (delta > std::numeric_limits<std::uint64_t>::max() - value)
                {
                    throw std::overflow_error(message);
                }
                value += delta;
            }

            void clear()
            {
                enabled_ = false;
                set_count_ = 0u;
                set_mask_ = 0u;
                cache_bytes_ = 0u;
                std::vector<Slot>().swap(slots_);
                std::vector<std::uint8_t>().swap(victims_);
            }

            std::uint64_t budget_bytes_ = 0u;
            std::size_t set_count_ = 0u;
            std::size_t set_mask_ = 0u;
            std::vector<Slot> slots_;
            std::vector<std::uint8_t> victims_;
            std::uint64_t cache_bytes_ = 0u;
            std::uint64_t hits_ = 0u;
            std::uint64_t builds_ = 0u;
            std::uint64_t hops_reused_ = 0u;
            std::uint64_t singletons_ = 0u;
            bool enabled_ = true;
        };

        [[noreturn]] void gbz_fail(const std::string &message)
        {
            throw GbzPathParseError(message);
        }

        std::string path_label(std::uint64_t path_id)
        {
            return "gbwt:" + std::to_string(path_id);
        }

        class LogicalPresenceBitsets
        {
          public:
            LogicalPresenceBitsets(std::size_t endpoint_count, std::uint64_t path_count)
                : path_count_(path_count), word_count_(words_for(path_count)),
                  counts_(endpoint_count, 0u)
            {
                if (path_count_ == 0u)
                    return;
                if (word_count_ != 0u &&
                    endpoint_count > std::numeric_limits<std::size_t>::max() / word_count_)
                {
                    throw std::length_error("haplobubble GBZ logical presence bitset is too large");
                }
                words_.assign(endpoint_count * word_count_, 0u);
            }

            bool set(std::size_t endpoint_id, CompactPathId path_id)
            {
                if (static_cast<std::uint64_t>(path_id) >= path_count_)
                {
                    gbz_fail("GBZ logical haplotype id exceeds declared path count");
                }
                const std::size_t word = static_cast<std::size_t>(path_id >> 6u);
                const std::uint64_t bit = 1ull << (path_id & 63u);
                return set_prechecked(endpoint_id, word, bit);
            }

            bool set_prechecked(std::size_t endpoint_id, std::size_t word, std::uint64_t bit)
            {
                if (endpoint_id >= counts_.size())
                {
                    throw std::out_of_range("haplobubble endpoint id is out of range");
                }
                if (word >= word_count_ || bit == 0u)
                {
                    throw std::out_of_range("haplobubble logical haplotype bit is out of range");
                }
                return set_known(endpoint_id, word, bit);
            }

            bool set_known(std::size_t endpoint_id, std::size_t word, std::uint64_t bit) noexcept
            {
                std::uint64_t &slot = words_[endpoint_id * word_count_ + word];
                if ((slot & bit) != 0u)
                    return false;
                slot |= bit;
                ++counts_[endpoint_id];
                return true;
            }

            std::uint64_t count(std::size_t endpoint_id) const
            {
                if (endpoint_id >= counts_.size())
                {
                    throw std::out_of_range("haplobubble endpoint id is out of range");
                }
                return static_cast<std::uint64_t>(counts_[endpoint_id]);
            }

            bool saturated(std::size_t endpoint_id) const
            {
                return path_count_ != 0u && count(endpoint_id) >= path_count_;
            }

            bool saturated_known(std::size_t endpoint_id) const noexcept
            {
                return path_count_ != 0u &&
                       static_cast<std::uint64_t>(counts_[endpoint_id]) >= path_count_;
            }

            const std::uint64_t *words(std::size_t endpoint_id) const
            {
                if (endpoint_id >= counts_.size())
                {
                    throw std::out_of_range("haplobubble endpoint id is out of range");
                }
                if (word_count_ == 0u)
                    return nullptr;
                return words_.data() + endpoint_id * word_count_;
            }

            std::size_t word_count() const noexcept { return word_count_; }

            std::uint64_t or_words(std::size_t endpoint_id, const std::uint64_t *source_words,
                                   std::size_t source_word_count)
            {
                if (endpoint_id >= counts_.size())
                {
                    throw std::out_of_range("haplobubble endpoint id is out of range");
                }
                if (source_word_count != word_count_)
                {
                    throw std::logic_error(
                        "haplobubble GBZ logical presence bitset width mismatch");
                }
                if (word_count_ == 0u)
                    return 0u;
                const std::size_t base = endpoint_id * word_count_;
                std::uint64_t added = 0u;
                for (std::size_t word = 0u; word < word_count_; ++word)
                {
                    std::uint64_t value = source_words[word];
                    if (word + 1u == word_count_)
                    {
                        const unsigned valid_bits = static_cast<unsigned>(path_count_ & 63u);
                        if (valid_bits != 0u)
                        {
                            const std::uint64_t mask = (1ull << valid_bits) - 1ull;
                            if ((value & ~mask) != 0u)
                            {
                                gbz_fail(
                                    "GBZ logical presence OR contains out-of-range haplotype bits");
                            }
                            value &= mask;
                        }
                    }
                    std::uint64_t &slot = words_[base + word];
                    const std::uint64_t delta = value & ~slot;
                    if (delta != 0u)
                    {
                        slot |= value;
                        added += static_cast<std::uint64_t>(__builtin_popcountll(delta));
                    }
                }
                if (added > static_cast<std::uint64_t>(std::numeric_limits<CompactPathId>::max() -
                                                       counts_[endpoint_id]))
                {
                    throw std::overflow_error("haplobubble GBZ logical presence count overflow");
                }
                counts_[endpoint_id] = static_cast<CompactPathId>(
                    static_cast<std::uint64_t>(counts_[endpoint_id]) + added);
                return added;
            }

            void materialize(std::size_t endpoint_id, std::vector<CompactPathId> &postings) const
            {
                postings.clear();
                if (endpoint_id >= counts_.size())
                {
                    throw std::out_of_range("haplobubble endpoint id is out of range");
                }
                postings.reserve(counts_[endpoint_id]);
                if (counts_[endpoint_id] == 0u || word_count_ == 0u)
                    return;
                const std::size_t base = endpoint_id * word_count_;
                for (std::size_t word = 0u; word < word_count_; ++word)
                {
                    std::uint64_t value = words_[base + word];
                    while (value != 0u)
                    {
                        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(value));
                        const std::uint64_t path_id = static_cast<std::uint64_t>(word) * 64u + bit;
                        if (path_id < path_count_)
                        {
                            postings.push_back(static_cast<CompactPathId>(path_id));
                        }
                        value &= value - 1u;
                    }
                }
                if (postings.size() != counts_[endpoint_id])
                {
                    throw std::logic_error(
                        "haplobubble GBZ logical presence bitset materialization mismatch");
                }
            }

          private:
            static std::size_t words_for(std::uint64_t path_count)
            {
                return static_cast<std::size_t>((path_count + 63u) / 64u);
            }

            std::uint64_t path_count_ = 0u;
            std::size_t word_count_ = 0u;
            std::vector<std::uint64_t> words_;
            std::vector<CompactPathId> counts_;
        };

        struct RangeLfPresenceStats
        {
            std::uint64_t roots = 0u;
            std::uint64_t nonempty_roots = 0u;
            std::uint64_t range_states = 0u;
            std::uint64_t run_fragments = 0u;
            std::uint64_t sampled_positions = 0u;
            std::uint64_t sequence_hits = 0u;
            std::uint64_t unique_postings = 0u;
            std::uint64_t duplicate_postings = 0u;
            std::uint64_t saturated_roots = 0u;
            std::uint64_t invalid_sequences = 0u;
            std::uint64_t max_pending = 0u;
            std::uint64_t full_record_alias_hops = 0u;
            std::uint64_t root_classes = 0u;
        };

        struct RangeLfTask
        {
            gbwt::node_type node = gbwt::invalid_node();
            gbwt::size_type first = 1u;
            gbwt::size_type last = 0u;
        };

        struct RangeLfRootRef
        {
            gbwt::node_type root = gbwt::invalid_node();
            std::uint32_t endpoint_id = 0u;
        };

        // The memo key has no endpoint id on purpose, so the same GBWT ranges share one mask
        using MemoDaDocMask = std::array<std::uint64_t, 8u>;
        inline constexpr std::uint64_t MEMO_DA_MAX_LOGICAL_PATHS =
            8ull * static_cast<std::uint64_t>(std::numeric_limits<std::uint64_t>::digits);
        inline constexpr std::uint64_t MEMO_DA_MAX_PROBE_ROOTS = 100000ull;
        inline constexpr std::uint64_t MEMO_DA_DEFAULT_MAX_STATES = 20000000ull;
        inline constexpr std::uint64_t MEMO_DA_DEFAULT_MAX_BYTES =
            8ull * 1024ull * 1024ull * 1024ull;

        struct MemoDaRangeKey
        {
            gbwt::node_type node = gbwt::invalid_node();
            gbwt::size_type first = 1u;
            gbwt::size_type last = 0u;

            bool operator==(const MemoDaRangeKey &other) const noexcept
            {
                return node == other.node && first == other.first && last == other.last;
            }
        };

        struct MemoDaRangeKeyHash
        {
            std::size_t operator()(const MemoDaRangeKey &key) const noexcept
            {
                std::size_t value = std::hash<gbwt::node_type>{}(key.node);
                const auto combine = [&](std::size_t part)
                {
                    value ^= part + static_cast<std::size_t>(0x9e3779b97f4a7c15ull) +
                             (value << 6u) + (value >> 2u);
                };
                combine(std::hash<gbwt::size_type>{}(key.first));
                combine(std::hash<gbwt::size_type>{}(key.last));
                return value;
            }
        };

        enum class MemoDaState : std::uint8_t
        {
            Computing,
            Ready
        };

        struct MemoDaMemoEntry
        {
            MemoDaDocMask mask{};
            MemoDaState state = MemoDaState::Computing;
        };

        struct MemoDaProbeStats
        {
            std::uint64_t roots = 0u;
            std::uint64_t completed_root_masks = 0u;
            std::uint64_t completed_masks = 0u;
            std::uint64_t unique_states = 0u;
            std::uint64_t memo_hits = 0u;
            std::uint64_t in_progress_cycle_hits = 0u;
            // Not implemented yet, so this stays zero
            std::uint64_t partial_overlap_atoms = 0u;
            std::uint64_t run_fragments = 0u;
            std::uint64_t sample_hits = 0u;
            std::uint64_t source_positions = 0u;
            std::uint64_t sampled_positions = 0u;
            std::uint64_t fragment_positions = 0u;
            std::uint64_t state_postings = 0u;
            std::uint64_t root_postings = 0u;
            std::uint64_t peak_queue_frames = 0u;
            std::uint64_t peak_queue_bytes = 0u;
            std::uint64_t peak_state_bytes = 0u;
            std::uint64_t peak_estimated_bytes = 0u;
        };

        void memo_da_increment(std::uint64_t &value, const char *message)
        {
            if (value == std::numeric_limits<std::uint64_t>::max())
                gbz_fail(message);
            ++value;
        }

        void memo_da_add(std::uint64_t &value, std::uint64_t delta, const char *message)
        {
            if (delta > std::numeric_limits<std::uint64_t>::max() - value)
                gbz_fail(message);
            value += delta;
        }

        std::uint64_t memo_da_size_bytes(std::size_t count, std::size_t width, const char *message)
        {
            if (width != 0u &&
                count > static_cast<std::size_t>(std::numeric_limits<std::uint64_t>::max() /
                                                 static_cast<std::uint64_t>(width)))
            {
                gbz_fail(message);
            }
            return static_cast<std::uint64_t>(count) * static_cast<std::uint64_t>(width);
        }

        void memo_da_or(MemoDaDocMask &destination, const MemoDaDocMask &source) noexcept
        {
            for (std::size_t word = 0u; word < destination.size(); ++word)
            {
                destination[word] |= source[word];
            }
        }

        void memo_da_set(MemoDaDocMask &mask, CompactPathId logical_id,
                         std::uint64_t logical_path_count)
        {
            if (static_cast<std::uint64_t>(logical_id) >= logical_path_count ||
                static_cast<std::uint64_t>(logical_id) >= MEMO_DA_MAX_LOGICAL_PATHS)
            {
                gbz_fail(
                    "haplobubble MemoDA probe logical path id exceeds its checked 512-bit mask");
            }
            const std::size_t word = static_cast<std::size_t>(logical_id) >> 6u;
            const unsigned bit = static_cast<unsigned>(logical_id) & 63u;
            mask[word] |= 1ull << bit;
        }

        std::uint64_t memo_da_popcount(const MemoDaDocMask &mask) noexcept
        {
            std::uint64_t result = 0u;
            for (const std::uint64_t word : mask)
            {
                result += static_cast<std::uint64_t>(__builtin_popcountll(word));
            }
            return result;
        }

        struct MemoDaFrame
        {
            MemoDaRangeKey key;
            MemoDaDocMask mask{};
            std::vector<MemoDaRangeKey> children;
            std::size_t next_child = 0u;
        };

        template <class LogicalPathForGbwtPath> class MemoDaExactResolver
        {
          public:
            MemoDaExactResolver(const gbwt::GBWT &index, gbwt::size_type sequence_count,
                                std::uint64_t logical_path_count,
                                const LogicalPathForGbwtPath &logical_path_for_gbwt_path,
                                MemoDaProbeStats &stats, std::uint64_t max_states,
                                std::uint64_t max_bytes)
                : index_(index), sequence_count_(sequence_count),
                  logical_path_count_(logical_path_count),
                  logical_path_for_gbwt_path_(logical_path_for_gbwt_path), stats_(stats),
                  max_states_(max_states), max_bytes_(max_bytes)
            {
                if (logical_path_count_ == 0u || logical_path_count_ > MEMO_DA_MAX_LOGICAL_PATHS)
                {
                    gbz_fail("haplobubble MemoDA probe requires 1..512 logical paths");
                }
                if (max_states_ == 0u || max_bytes_ == 0u)
                {
                    gbz_fail("haplobubble MemoDA probe state and byte budgets must be positive");
                }
            }

            MemoDaDocMask resolve(const MemoDaRangeKey &root)
            {
                const auto existing = memo_.find(root);
                if (existing != memo_.end())
                {
                    if (existing->second.state == MemoDaState::Computing)
                    {
                        memo_da_increment(stats_.in_progress_cycle_hits,
                                          "haplobubble MemoDA in-progress cycle counter overflow");
                        gbz_fail(
                            "haplobubble MemoDA probe encountered an exact in-progress range cycle");
                    }
                    memo_da_increment(stats_.memo_hits,
                                      "haplobubble MemoDA memo hit counter overflow");
                    return existing->second.mask;
                }

                push(root);
                while (!stack_.empty())
                {
                    MemoDaFrame &frame = stack_.back();
                    if (frame.next_child < frame.children.size())
                    {
                        const MemoDaRangeKey child = frame.children[frame.next_child];
                        const auto found = memo_.find(child);
                        if (found == memo_.end())
                        {
                            push(child);
                            continue;
                        }
                        if (found->second.state == MemoDaState::Computing)
                        {
                            memo_da_increment(
                                stats_.in_progress_cycle_hits,
                                "haplobubble MemoDA in-progress cycle counter overflow");
                            gbz_fail(
                                "haplobubble MemoDA probe encountered an exact in-progress range cycle");
                        }
                        memo_da_increment(stats_.memo_hits,
                                          "haplobubble MemoDA memo hit counter overflow");
                        memo_da_or(frame.mask, found->second.mask);
                        ++frame.next_child;
                        continue;
                    }

                    const MemoDaRangeKey completed_key = frame.key;
                    const MemoDaDocMask completed_mask = frame.mask;
                    const std::uint64_t child_bytes = memo_da_size_bytes(
                        frame.children.capacity(), sizeof(MemoDaRangeKey),
                        "haplobubble MemoDA active child storage exceeds uint64_t");
                    if (child_bytes > active_child_bytes_)
                    {
                        throw std::logic_error(
                            "haplobubble MemoDA active child byte accounting underflow");
                    }
                    active_child_bytes_ -= child_bytes;
                    stack_.pop_back();

                    auto completed = memo_.find(completed_key);
                    if (completed == memo_.end() ||
                        completed->second.state != MemoDaState::Computing)
                    {
                        throw std::logic_error(
                            "haplobubble MemoDA completion lost its in-progress state");
                    }
                    completed->second.mask = completed_mask;
                    completed->second.state = MemoDaState::Ready;
                    memo_da_increment(stats_.completed_masks,
                                      "haplobubble MemoDA completed mask counter overflow");
                    memo_da_add(stats_.state_postings, memo_da_popcount(completed_mask),
                                "haplobubble MemoDA state posting counter overflow");

                    if (stack_.empty())
                    {
                        stats_.unique_states = static_cast<std::uint64_t>(memo_.size());
                        return completed_mask;
                    }
                    MemoDaFrame &parent = stack_.back();
                    memo_da_or(parent.mask, completed_mask);
                    ++parent.next_child;
                }
                throw std::logic_error(
                    "haplobubble MemoDA resolver exhausted its stack without a root mask");
            }

            std::uint64_t unique_states() const noexcept
            {
                return static_cast<std::uint64_t>(memo_.size());
            }

            bool all_ready() const noexcept
            {
                for (const auto &entry : memo_)
                {
                    if (entry.second.state != MemoDaState::Ready)
                        return false;
                }
                return true;
            }

          private:
            void push(const MemoDaRangeKey &key)
            {
                if (static_cast<std::uint64_t>(memo_.size()) >= max_states_)
                {
                    gbz_fail("haplobubble MemoDA probe state budget exceeded");
                }
                const auto inserted = memo_.emplace(key, MemoDaMemoEntry{});
                if (!inserted.second)
                {
                    throw std::logic_error(
                        "haplobubble MemoDA attempted to push a duplicate state");
                }
                MemoDaFrame frame;
                frame.key = key;
                expand(frame);
                const std::uint64_t child_bytes =
                    memo_da_size_bytes(frame.children.capacity(), sizeof(MemoDaRangeKey),
                                       "haplobubble MemoDA active child storage exceeds uint64_t");
                memo_da_add(active_child_bytes_, child_bytes,
                            "haplobubble MemoDA active child byte counter overflow");
                stack_.push_back(std::move(frame));
                update_peaks();
            }

            void expand(MemoDaFrame &frame)
            {
                const MemoDaRangeKey &key = frame.key;
                if (key.node == gbwt::invalid_node() || !index_.contains(key.node))
                {
                    gbz_fail("haplobubble MemoDA probe encountered a record absent from the GBWT");
                }
                if (key.first > key.last || key.last >= index_.nodeSize(key.node))
                {
                    gbz_fail("haplobubble MemoDA probe encountered an invalid record range");
                }

                const gbwt::CompressedRecord record = index_.record(key.node);
                const gbwt::size_type comp = index_.toComp(key.node);
                const gbwt::size_type source_delta = key.last - key.first;
                if (source_delta == std::numeric_limits<gbwt::size_type>::max())
                {
                    gbz_fail("haplobubble MemoDA source range width overflow");
                }
                const std::uint64_t source_width = static_cast<std::uint64_t>(source_delta) + 1u;
                std::uint64_t accounted_width = 0u;
                gbwt::size_type cursor = key.first;
                while (cursor <= key.last)
                {
                    const gbwt::sample_type sample = index_.da_samples.nextSample(comp, cursor);
                    if (sample != gbwt::invalid_sample() && sample.first < cursor)
                    {
                        gbz_fail("haplobubble MemoDA probe DA sample order moved backwards");
                    }
                    if (sample != gbwt::invalid_sample() && sample.first == cursor)
                    {
                        if (sample.second >= sequence_count_)
                        {
                            gbz_fail(
                                "haplobubble MemoDA probe sample sequence id exceeds sequence count");
                        }
                        const gbwt::size_type path_id = gbwt::Path::id(sample.second);
                        const CompactPathId logical_id = logical_path_for_gbwt_path_(path_id);
                        memo_da_set(frame.mask, logical_id, logical_path_count_);
                        memo_da_increment(stats_.sample_hits,
                                          "haplobubble MemoDA sample hit counter overflow");
                        memo_da_increment(stats_.sampled_positions,
                                          "haplobubble MemoDA sampled position counter overflow");
                        memo_da_increment(accounted_width,
                                          "haplobubble MemoDA accounted source width overflow");
                        if (cursor == std::numeric_limits<gbwt::size_type>::max())
                        {
                            gbz_fail("haplobubble MemoDA sample cursor overflow");
                        }
                        ++cursor;
                        continue;
                    }

                    if (key.node == gbwt::ENDMARKER)
                    {
                        gbz_fail(
                            "haplobubble MemoDA probe encountered an unsampled END record position");
                    }

                    gbwt::size_type gap_end = key.last;
                    if (sample != gbwt::invalid_sample() && sample.first <= key.last)
                    {
                        if (sample.first == 0u)
                        {
                            gbz_fail("haplobubble MemoDA probe DA sample boundary underflow");
                        }
                        gap_end = sample.first - 1u;
                    }

                    gbwt::size_type run_cursor = cursor;
                    while (run_cursor <= gap_end)
                    {
                        gbwt::size_type run_end = 0u;
                        const gbwt::edge_type edge = record.runLF(run_cursor, run_end);
                        if (run_end < run_cursor)
                        {
                            gbz_fail(
                                "haplobubble MemoDA probe LF run ended before its source offset");
                        }
                        if (edge == gbwt::invalid_edge() || edge.first == gbwt::invalid_node() ||
                            !index_.contains(edge.first))
                        {
                            gbz_fail(
                                "haplobubble MemoDA probe could not advance an unsampled exact run");
                        }
                        const gbwt::size_type take_end = std::min(run_end, gap_end);
                        const gbwt::size_type width = take_end - run_cursor;
                        if (edge.second > std::numeric_limits<gbwt::size_type>::max() - width)
                        {
                            gbz_fail("haplobubble MemoDA probe child range overflow");
                        }
                        const MemoDaRangeKey child{edge.first, edge.second, edge.second + width};
                        if (child.last >= index_.nodeSize(child.node))
                        {
                            gbz_fail(
                                "haplobubble MemoDA probe child range exceeds its GBWT record");
                        }
                        frame.children.push_back(child);
                        memo_da_increment(stats_.run_fragments,
                                          "haplobubble MemoDA run fragment counter overflow");
                        if (width == std::numeric_limits<gbwt::size_type>::max())
                        {
                            gbz_fail("haplobubble MemoDA run fragment width overflow");
                        }
                        const std::uint64_t fragment_width = static_cast<std::uint64_t>(width) + 1u;
                        memo_da_add(stats_.fragment_positions, fragment_width,
                                    "haplobubble MemoDA fragment position counter overflow");
                        memo_da_add(accounted_width, fragment_width,
                                    "haplobubble MemoDA accounted source width overflow");
                        if (take_end == std::numeric_limits<gbwt::size_type>::max())
                        {
                            gbz_fail("haplobubble MemoDA run cursor overflow");
                        }
                        run_cursor = take_end + 1u;
                    }
                    if (gap_end == std::numeric_limits<gbwt::size_type>::max())
                    {
                        gbz_fail("haplobubble MemoDA gap cursor overflow");
                    }
                    cursor = gap_end + 1u;
                }
                if (accounted_width != source_width)
                {
                    gbz_fail(
                        "haplobubble MemoDA source width is not samples plus exact LF fragments");
                }
                memo_da_add(stats_.source_positions, source_width,
                            "haplobubble MemoDA source position counter overflow");
            }

            void update_peaks()
            {
                const std::uint64_t frames = static_cast<std::uint64_t>(stack_.size());
                stats_.peak_queue_frames = std::max(stats_.peak_queue_frames, frames);
                std::uint64_t queue_bytes =
                    memo_da_size_bytes(stack_.capacity(), sizeof(MemoDaFrame),
                                       "haplobubble MemoDA frame storage exceeds uint64_t");
                memo_da_add(queue_bytes, active_child_bytes_,
                            "haplobubble MemoDA queue byte counter overflow");
                stats_.peak_queue_bytes = std::max(stats_.peak_queue_bytes, queue_bytes);

                const std::size_t charged_entry_width =
                    sizeof(typename decltype(memo_)::value_type) + 3u * sizeof(void *);
                std::uint64_t state_bytes =
                    memo_da_size_bytes(memo_.size(), charged_entry_width,
                                       "haplobubble MemoDA state storage exceeds uint64_t");
                const std::uint64_t bucket_bytes =
                    memo_da_size_bytes(memo_.bucket_count(), sizeof(void *),
                                       "haplobubble MemoDA bucket storage exceeds uint64_t");
                memo_da_add(state_bytes, bucket_bytes,
                            "haplobubble MemoDA state byte counter overflow");
                stats_.peak_state_bytes = std::max(stats_.peak_state_bytes, state_bytes);
                std::uint64_t charged_bytes = state_bytes;
                memo_da_add(charged_bytes, queue_bytes,
                            "haplobubble MemoDA charged byte counter overflow");
                stats_.peak_estimated_bytes = std::max(stats_.peak_estimated_bytes, charged_bytes);
                if (charged_bytes > max_bytes_)
                {
                    gbz_fail("haplobubble MemoDA probe charged byte budget exceeded");
                }
            }

            const gbwt::GBWT &index_;
            gbwt::size_type sequence_count_ = 0u;
            std::uint64_t logical_path_count_ = 0u;
            const LogicalPathForGbwtPath &logical_path_for_gbwt_path_;
            MemoDaProbeStats &stats_;
            std::unordered_map<MemoDaRangeKey, MemoDaMemoEntry, MemoDaRangeKeyHash> memo_;
            std::vector<MemoDaFrame> stack_;
            std::uint64_t active_child_bytes_ = 0u;
            std::uint64_t max_states_ = 0u;
            std::uint64_t max_bytes_ = 0u;
        };

        struct MemoDaProbeRoot
        {
            MemoDaRangeKey key;
            std::uint32_t endpoint_id = 0u;
        };

        template <class LogicalPathForGbwtPath>
        [[noreturn]] void
        run_memo_da_probe(const gbwt::GBWT &index, gbwt::size_type sequence_count,
                          std::uint64_t logical_path_count,
                          const LogicalPathForGbwtPath &logical_path_for_gbwt_path,
                          const std::vector<std::uint64_t> &target_words,
                          const std::vector<std::uint32_t> &rank_before_word,
                          const std::vector<std::uint32_t> &endpoint_by_rank,
                          handlegraph::nid_t min_node, std::size_t span, std::size_t endpoint_count,
                          std::uint64_t requested_roots, std::uint64_t max_states,
                          std::uint64_t max_bytes)
        {
            if (requested_roots == 0u || requested_roots > MEMO_DA_MAX_PROBE_ROOTS)
            {
                gbz_fail("haplobubble MemoDA probe root request must be in 1..100000");
            }
            if (index.samples() == 0u)
            {
                gbz_fail("haplobubble MemoDA probe requires DA samples in the loaded GBWT");
            }
            if (logical_path_count == 0u || logical_path_count > MEMO_DA_MAX_LOGICAL_PATHS)
            {
                gbz_fail("haplobubble MemoDA probe requires 1..512 logical paths");
            }
            if (target_words.size() + 1u != rank_before_word.size())
            {
                throw std::logic_error("haplobubble MemoDA target rank table size mismatch");
            }

            const auto total_started = std::chrono::steady_clock::now();
            const auto prepare_started = total_started;
            std::uint64_t eligible_roots = 0u;

            const auto for_each_eligible_root = [&](auto &&callback)
            {
                for (std::size_t word_index = 0u; word_index < target_words.size(); ++word_index)
                {
                    const std::uint64_t target_word = target_words[word_index];
                    std::uint64_t remaining_bits = target_word;
                    while (remaining_bits != 0u)
                    {
                        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(remaining_bits));
                        const std::size_t offset = (word_index << 6u) + bit;
                        if (offset >= span)
                        {
                            throw std::logic_error(
                                "haplobubble MemoDA target word exceeds node span");
                        }
                        const std::uint64_t lower_mask = (1ull << bit) - 1ull;
                        const std::size_t rank =
                            static_cast<std::size_t>(rank_before_word[word_index]) +
                            static_cast<std::size_t>(
                                __builtin_popcountll(target_word & lower_mask));
                        if (rank >= endpoint_by_rank.size())
                        {
                            throw std::logic_error("haplobubble MemoDA endpoint rank overflow");
                        }
                        const std::uint32_t endpoint_id = endpoint_by_rank[rank];
                        if (static_cast<std::size_t>(endpoint_id) >= endpoint_count)
                        {
                            throw std::logic_error(
                                "haplobubble MemoDA endpoint id exceeds endpoint table");
                        }
                        const handlegraph::nid_t node =
                            static_cast<handlegraph::nid_t>(static_cast<std::uint64_t>(min_node) +
                                                            static_cast<std::uint64_t>(offset));
                        const gbwt::node_type encoded =
                            gbwt::Node::encode(static_cast<gbwt::size_type>(node), false);
                        if (index.contains(encoded))
                        {
                            const gbwt::size_type node_size = index.nodeSize(encoded);
                            if (node_size != 0u)
                            {
                                callback(
                                    MemoDaProbeRoot{{encoded, 0u, node_size - 1u}, endpoint_id});
                            }
                        }
                        remaining_bits &= remaining_bits - 1u;
                    }
                }
            };

            for_each_eligible_root(
                [&](const MemoDaProbeRoot &) {
                    memo_da_increment(eligible_roots,
                                      "haplobubble MemoDA eligible root counter overflow");
                });
            if (eligible_roots == 0u)
            {
                gbz_fail("haplobubble MemoDA probe found no nonempty endpoint roots");
            }

            const std::uint64_t selected_count = std::min(requested_roots, eligible_roots);
            std::vector<std::uint64_t> selected_ordinals;
            selected_ordinals.reserve(static_cast<std::size_t>(selected_count));
            for (std::uint64_t i = 0u; i < selected_count; ++i)
            {
                // Pick the middle of each equal rank group, and 128 bit math avoids overflow
                const __uint128_t numerator = static_cast<__uint128_t>(2u * i + 1u) *
                                              static_cast<__uint128_t>(eligible_roots);
                const __uint128_t denominator =
                    static_cast<__uint128_t>(2u) * static_cast<__uint128_t>(selected_count);
                const std::uint64_t ordinal = static_cast<std::uint64_t>(numerator / denominator);
                if ((!selected_ordinals.empty() && ordinal <= selected_ordinals.back()) ||
                    ordinal >= eligible_roots)
                {
                    throw std::logic_error(
                        "haplobubble MemoDA stratified root selection is not strict");
                }
                selected_ordinals.push_back(ordinal);
            }

            std::vector<MemoDaProbeRoot> roots;
            roots.reserve(static_cast<std::size_t>(selected_count));
            std::uint64_t eligible_ordinal = 0u;
            std::size_t selected_index = 0u;
            for_each_eligible_root(
                [&](const MemoDaProbeRoot &root)
                {
                    if (selected_index < selected_ordinals.size() &&
                        eligible_ordinal == selected_ordinals[selected_index])
                    {
                        roots.push_back(root);
                        ++selected_index;
                    }
                    memo_da_increment(eligible_ordinal,
                                      "haplobubble MemoDA eligible ordinal counter overflow");
                });
            if (eligible_ordinal != eligible_roots || selected_index != selected_ordinals.size() ||
                roots.size() != static_cast<std::size_t>(selected_count))
            {
                throw std::logic_error(
                    "haplobubble MemoDA stratified root materialization mismatch");
            }
            const auto prepared_at = std::chrono::steady_clock::now();

            MemoDaProbeStats stats;
            MemoDaExactResolver<LogicalPathForGbwtPath> resolver(
                index, sequence_count, logical_path_count, logical_path_for_gbwt_path, stats,
                max_states, max_bytes);
            std::unordered_map<std::uint32_t, MemoDaDocMask> endpoint_masks;
            endpoint_masks.reserve(roots.size());
            std::uint64_t root_digest = 0xcbf29ce484222325ull;
            const auto digest_value = [&](std::uint64_t value)
            {
                root_digest ^= value;
                root_digest *= 0x100000001b3ull;
            };

            for (const MemoDaProbeRoot &root : roots)
            {
                const MemoDaDocMask mask = resolver.resolve(root.key);
                const std::uint64_t postings = memo_da_popcount(mask);
                if (postings == 0u)
                {
                    gbz_fail(
                        "haplobubble MemoDA probe completed an endpoint root with an empty mask");
                }
                memo_da_increment(stats.roots, "haplobubble MemoDA root counter overflow");
                memo_da_increment(stats.completed_root_masks,
                                  "haplobubble MemoDA completed root mask counter overflow");
                memo_da_add(stats.root_postings, postings,
                            "haplobubble MemoDA root posting counter overflow");
                memo_da_or(endpoint_masks[root.endpoint_id], mask);
                digest_value(static_cast<std::uint64_t>(root.key.node));
                digest_value(static_cast<std::uint64_t>(root.key.first));
                digest_value(static_cast<std::uint64_t>(root.key.last));
                digest_value(static_cast<std::uint64_t>(root.endpoint_id));
                for (const std::uint64_t word : mask)
                    digest_value(word);
            }
            stats.unique_states = resolver.unique_states();
            if (stats.roots != selected_count || stats.completed_root_masks != selected_count ||
                stats.completed_masks != stats.unique_states || !resolver.all_ready())
            {
                throw std::logic_error("haplobubble MemoDA exact completion invariant failed");
            }

            std::uint64_t sampled_endpoint_postings = 0u;
            for (const auto &endpoint : endpoint_masks)
            {
                memo_da_add(sampled_endpoint_postings, memo_da_popcount(endpoint.second),
                            "haplobubble MemoDA endpoint posting counter overflow");
            }
            // Hash masks in endpoint order so tests check each endpoint, not only the totals
            std::uint64_t endpoint_mask_digest = 0xcbf29ce484222325ull;
            const auto digest_endpoint_value = [&](std::uint64_t value)
            {
                endpoint_mask_digest ^= value;
                endpoint_mask_digest *= 0x100000001b3ull;
            };
            for (std::size_t endpoint_id = 0u; endpoint_id < endpoint_count; ++endpoint_id)
            {
                const auto found = endpoint_masks.find(static_cast<std::uint32_t>(endpoint_id));
                if (found == endpoint_masks.end())
                    continue;
                digest_endpoint_value(static_cast<std::uint64_t>(endpoint_id));
                for (const std::uint64_t word : found->second)
                {
                    digest_endpoint_value(word);
                }
            }
            const auto resolved_at = std::chrono::steady_clock::now();
            const auto wall_prepare_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(prepared_at - prepare_started)
                    .count();
            const auto wall_resolve_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(resolved_at - prepared_at)
                    .count();
            const auto wall_total_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(resolved_at - total_started)
                    .count();
            const double states_per_posting = stats.root_postings == 0u
                                                  ? 0.0
                                                  : static_cast<double>(stats.unique_states) /
                                                        static_cast<double>(stats.root_postings);

            // Debug probe that prints one line and exits before any real output is built
            std::cerr << "[HAPLOBUBBLE_MEMO_DA_PROBE]"
                      << " version=1"
                      << " key=node_first_last"
                      << " atoms=exact_samples_and_runs"
                      << " partial_overlap_tracking=0"
                      << " mask_words=" << MemoDaDocMask{}.size()
                      << " logical_paths=" << logical_path_count
                      << " requested_roots=" << requested_roots << " max_states=" << max_states
                      << " max_bytes=" << max_bytes << " eligible_roots=" << eligible_roots
                      << " roots=" << stats.roots
                      << " completed_root_masks=" << stats.completed_root_masks
                      << " completed_masks=" << stats.completed_masks
                      << " unique_states=" << stats.unique_states
                      << " memo_hits=" << stats.memo_hits
                      << " in_progress_cycle_hits=" << stats.in_progress_cycle_hits
                      << " partial_overlap_atoms=" << stats.partial_overlap_atoms
                      << " run_fragments=" << stats.run_fragments
                      << " sample_hits=" << stats.sample_hits
                      << " source_positions=" << stats.source_positions
                      << " sampled_positions=" << stats.sampled_positions
                      << " fragment_positions=" << stats.fragment_positions
                      << " state_postings=" << stats.state_postings
                      << " root_postings=" << stats.root_postings
                      << " sampled_endpoints=" << endpoint_masks.size()
                      << " sampled_endpoint_postings=" << sampled_endpoint_postings
                      << " states_per_posting=" << states_per_posting
                      << " peak_queue_frames=" << stats.peak_queue_frames
                      << " peak_queue_bytes=" << stats.peak_queue_bytes
                      << " peak_state_bytes=" << stats.peak_state_bytes
                      << " peak_estimated_bytes=" << stats.peak_estimated_bytes
                      << " endpoint_mask_digest=" << endpoint_mask_digest
                      << " root_digest=" << root_digest << " wall_prepare_ms=" << wall_prepare_ms
                      << " wall_resolve_ms=" << wall_resolve_ms
                      << " wall_total_ms=" << wall_total_ms << "\n"
                      << std::flush;
            std::exit(0);
        }

        gbwt::node_type canonicalize_full_record_lf_root(const gbwt::GBWT &index,
                                                         gbwt::node_type root,
                                                         std::uint64_t max_hops,
                                                         std::uint64_t &alias_hops)
        {
            gbwt::node_type current = root;
            for (std::uint64_t hop = 0u; hop < max_hops; ++hop)
            {
                if (!index.contains(current))
                    return current;
                const gbwt::size_type size = index.nodeSize(current);
                if (size == 0u)
                    return current;
                gbwt::CompressedRecord record = index.record(current);
                gbwt::size_type run_end = 0u;
                const gbwt::edge_type next = record.runLF(0u, run_end);
                if (next == gbwt::invalid_edge())
                    return current;
                if (next.first == gbwt::ENDMARKER || next.first == gbwt::invalid_node())
                    return current;
                if (run_end != size - 1u)
                    return current;
                if (next.second != 0u)
                    return current;
                if (!index.contains(next.first))
                    return current;
                if (index.nodeSize(next.first) != size)
                    return current;
                if (next.first == current)
                    return current;
                current = next.first;
                ++alias_hops;
            }
            return current;
        }

        std::uint64_t parse_env_u64(const char *name, std::uint64_t fallback)
        {
            const char *value = std::getenv(name);
            if (value == nullptr || value[0] == '\0')
                return fallback;
            char *end = nullptr;
            const unsigned long long parsed = std::strtoull(value, &end, 10);
            if (end == value || (end != nullptr && *end != '\0'))
            {
                gbz_fail(std::string("invalid integer in environment variable ") + name);
            }
            return static_cast<std::uint64_t>(parsed);
        }

        std::uint64_t parse_memo_da_env_u64(const char *name, std::uint64_t fallback)
        {
            return fallback;
        }

        template <class LogicalPathForGbwtPath>
        void locate_range_lf_presence_for_endpoint(
            const gbwt::GBWT &index, gbwt::node_type root, gbwt::size_type root_size,
            gbwt::size_type sequence_count,
            const LogicalPathForGbwtPath &logical_path_for_gbwt_path,
            LogicalPresenceBitsets &endpoint_haplotypes, std::uint32_t endpoint_id,
            std::vector<RangeLfTask> &pending, RangeLfPresenceStats &stats,
            std::uint64_t max_pending)
        {
            ++stats.roots;
            if (root_size == 0u)
                return;
            ++stats.nonempty_roots;
            pending.clear();
            pending.push_back({root, 0u, root_size - 1u});
            if (stats.max_pending < pending.size())
            {
                stats.max_pending = static_cast<std::uint64_t>(pending.size());
            }

            while (!pending.empty())
            {
                if (endpoint_haplotypes.saturated_known(endpoint_id))
                {
                    ++stats.saturated_roots;
                    pending.clear();
                    return;
                }
                RangeLfTask task = pending.back();
                pending.pop_back();
                if (task.first > task.last)
                    continue;
                if (task.node == gbwt::invalid_node())
                {
                    gbz_fail("GBZ range-LF presence encountered an invalid node");
                }
                if (!index.contains(task.node))
                {
                    gbz_fail("GBZ range-LF presence encountered a node absent from the index");
                }
                const gbwt::size_type task_size = index.nodeSize(task.node);
                if (task.last >= task_size)
                {
                    gbz_fail("GBZ range-LF presence range exceeds record size");
                }

                ++stats.range_states;
                gbwt::CompressedRecord record = index.record(task.node);
                const gbwt::size_type comp = index.toComp(task.node);
                gbwt::size_type cursor = task.first;
                while (cursor <= task.last)
                {
                    if (endpoint_haplotypes.saturated_known(endpoint_id))
                    {
                        ++stats.saturated_roots;
                        pending.clear();
                        return;
                    }

                    const gbwt::sample_type sample = index.da_samples.nextSample(comp, cursor);
                    if (sample != gbwt::invalid_sample() && sample.first == cursor)
                    {
                        ++stats.sampled_positions;
                        if (sample.second >= sequence_count)
                        {
                            ++stats.invalid_sequences;
                            gbz_fail(
                                "GBZ range-LF presence sample sequence id exceeds sequence count");
                        }
                        const gbwt::size_type path_id = gbwt::Path::id(sample.second);
                        const CompactPathId logical_id = logical_path_for_gbwt_path(path_id);
                        ++stats.sequence_hits;
                        if (endpoint_haplotypes.set(endpoint_id, logical_id))
                        {
                            ++stats.unique_postings;
                        }
                        else
                        {
                            ++stats.duplicate_postings;
                        }
                        if (cursor == std::numeric_limits<gbwt::size_type>::max())
                        {
                            gbz_fail("GBZ range-LF presence cursor overflow");
                        }
                        ++cursor;
                        continue;
                    }

                    gbwt::size_type gap_end = task.last;
                    if (sample != gbwt::invalid_sample() && sample.first > cursor &&
                        sample.first <= task.last)
                    {
                        gap_end = sample.first - 1u;
                    }

                    const gbwt::range_type source_range(cursor, gap_end);
                    bool pushed_child = false;
                    for (const gbwt::edge_type &outgoing : record.outgoing)
                    {
                        if (outgoing.first == gbwt::invalid_node())
                            continue;
                        const gbwt::range_type child_range =
                            record.LF(source_range, outgoing.first);
                        if (gbwt::Range::empty(child_range))
                            continue;
                        const RangeLfTask child{outgoing.first, child_range.first,
                                                child_range.second};
                        if (!index.contains(child.node))
                        {
                            gbz_fail("GBZ range-LF presence child node absent from the index");
                        }
                        if (child.last >= index.nodeSize(child.node))
                        {
                            gbz_fail("GBZ range-LF presence child range exceeds record size");
                        }
                        pending.push_back(child);
                        pushed_child = true;
                        ++stats.run_fragments;
                        if (max_pending != 0u &&
                            pending.size() > static_cast<std::size_t>(max_pending))
                        {
                            gbz_fail("GBZ range-LF presence pending range budget exceeded");
                        }
                        if (stats.max_pending < pending.size())
                        {
                            stats.max_pending = static_cast<std::uint64_t>(pending.size());
                        }
                    }
                    if (!pushed_child)
                    {
                        gbz_fail("GBZ range-LF presence could not advance an unsampled range");
                    }
                    if (gap_end == std::numeric_limits<gbwt::size_type>::max())
                    {
                        gbz_fail("GBZ range-LF presence range cursor overflow");
                    }
                    cursor = gap_end + 1u;
                }
            }
        }

        struct BatchDaPresenceTask
        {
            gbwt::node_type node = gbwt::invalid_node();
            gbwt::size_type first = 1u;
            gbwt::size_type last = 0u;
            std::uint32_t endpoint_id = 0u;
        };

        template <class LogicalPathForGbwtPath>
        void locate_batch_da_presence(const gbwt::GBWT &index,
                                      const std::vector<RangeLfRootRef> &root_refs,
                                      gbwt::size_type sequence_count,
                                      const LogicalPathForGbwtPath &logical_path_for_gbwt_path,
                                      LogicalPresenceBitsets &endpoint_haplotypes,
                                      RangeLfPresenceStats &stats, std::uint64_t max_active_states,
                                      bool debug_timing, std::uint64_t &unique_postings,
                                      std::uint64_t &duplicate_postings)
        {
            std::vector<BatchDaPresenceTask> current;
            current.reserve(root_refs.size());
            for (const RangeLfRootRef &root : root_refs)
            {
                if (root.root == gbwt::invalid_node())
                {
                    gbz_fail("GBZ batch-DA presence encountered an invalid root");
                }
                if (!index.contains(root.root))
                    continue;
                const gbwt::size_type root_size = index.nodeSize(root.root);
                ++stats.roots;
                if (root_size == 0u)
                    continue;
                ++stats.nonempty_roots;
                current.push_back({root.root, 0u, root_size - 1u, root.endpoint_id});
            }

            std::vector<BatchDaPresenceTask> merged;
            std::vector<BatchDaPresenceTask> next;
            std::uint64_t wave = 0u;
            auto task_less = [](const BatchDaPresenceTask &left, const BatchDaPresenceTask &right)
            {
                if (left.node != right.node)
                    return left.node < right.node;
                if (left.endpoint_id != right.endpoint_id)
                    return left.endpoint_id < right.endpoint_id;
                if (left.first != right.first)
                    return left.first < right.first;
                return left.last < right.last;
            };
            auto range_less = [](const BatchDaPresenceTask &left, const BatchDaPresenceTask &right)
            {
                if (left.node != right.node)
                    return left.node < right.node;
                if (left.first != right.first)
                    return left.first < right.first;
                if (left.last != right.last)
                    return left.last < right.last;
                return left.endpoint_id < right.endpoint_id;
            };
            auto update_peak = [&]()
            {
                const std::uint64_t active = static_cast<std::uint64_t>(current.size());
                if (stats.max_pending < active)
                    stats.max_pending = active;
                if (max_active_states != 0u && active > max_active_states)
                {
                    gbz_fail("GBZ batch-DA presence active range budget exceeded");
                }
            };

            while (!current.empty())
            {
                ++wave;
                update_peak();
                std::sort(current.begin(), current.end(), task_less);
                merged.clear();
                merged.reserve(current.size());
                for (const BatchDaPresenceTask &task : current)
                {
                    if (task.first > task.last)
                        continue;
                    if (!merged.empty())
                    {
                        BatchDaPresenceTask &back = merged.back();
                        const bool adjacent =
                            back.last != std::numeric_limits<gbwt::size_type>::max() &&
                            task.first == back.last + 1u;
                        if (back.node == task.node && back.endpoint_id == task.endpoint_id &&
                            (task.first <= back.last || adjacent))
                        {
                            if (back.last < task.last)
                                back.last = task.last;
                            continue;
                        }
                    }
                    merged.push_back(task);
                }
                current.swap(merged);
                update_peak();
                std::sort(current.begin(), current.end(), range_less);
                next.clear();

                for (std::size_t group_begin = 0u; group_begin < current.size();)
                {
                    const gbwt::node_type node = current[group_begin].node;
                    if (node == gbwt::invalid_node() || !index.contains(node))
                    {
                        gbz_fail("GBZ batch-DA presence encountered a node absent from the index");
                    }
                    const gbwt::size_type node_size = index.nodeSize(node);
                    const gbwt::size_type comp = index.toComp(node);
                    gbwt::CompressedRecord record = index.record(node);
                    std::size_t group_end = group_begin + 1u;
                    while (group_end < current.size() && current[group_end].node == node)
                    {
                        ++group_end;
                    }

                    for (std::size_t range_begin = group_begin; range_begin < group_end;)
                    {
                        const gbwt::size_type first = current[range_begin].first;
                        const gbwt::size_type last = current[range_begin].last;
                        std::size_t range_end = range_begin + 1u;
                        while (range_end < group_end && current[range_end].first == first &&
                               current[range_end].last == last)
                        {
                            ++range_end;
                        }
                        if (last >= node_size)
                        {
                            gbz_fail("GBZ batch-DA presence range exceeds record size");
                        }
                        const std::uint64_t endpoint_count =
                            static_cast<std::uint64_t>(range_end - range_begin);
                        stats.range_states += endpoint_count;

                        auto endpoint_active = [&](std::size_t idx) -> bool
                        { return !endpoint_haplotypes.saturated(current[idx].endpoint_id); };
                        auto any_active = [&]() -> bool
                        {
                            for (std::size_t j = range_begin; j < range_end; ++j)
                            {
                                if (endpoint_active(j))
                                    return true;
                            }
                            return false;
                        };
                        if (!any_active())
                        {
                            stats.saturated_roots += endpoint_count;
                            range_begin = range_end;
                            continue;
                        }

                        std::vector<std::pair<gbwt::node_type, gbwt::range_type>> child_ranges;
                        child_ranges.reserve(record.outdegree());
                        gbwt::size_type cursor = first;
                        while (cursor <= last)
                        {
                            if (!any_active())
                            {
                                stats.saturated_roots += endpoint_count;
                                break;
                            }
                            const gbwt::sample_type sample =
                                index.da_samples.nextSample(comp, cursor);
                            if (sample != gbwt::invalid_sample() && sample.first == cursor)
                            {
                                ++stats.sampled_positions;
                                if (sample.second >= sequence_count)
                                {
                                    ++stats.invalid_sequences;
                                    gbz_fail(
                                        "GBZ batch-DA presence sample sequence id exceeds sequence count");
                                }
                                const gbwt::size_type path_id = gbwt::Path::id(sample.second);
                                const CompactPathId logical_id =
                                    logical_path_for_gbwt_path(path_id);
                                for (std::size_t j = range_begin; j < range_end; ++j)
                                {
                                    if (!endpoint_active(j))
                                        continue;
                                    ++stats.sequence_hits;
                                    if (endpoint_haplotypes.set(current[j].endpoint_id, logical_id))
                                    {
                                        ++unique_postings;
                                    }
                                    else
                                    {
                                        ++duplicate_postings;
                                    }
                                }
                                if (cursor == std::numeric_limits<gbwt::size_type>::max())
                                {
                                    gbz_fail("GBZ batch-DA presence cursor overflow");
                                }
                                ++cursor;
                                continue;
                            }

                            gbwt::size_type gap_end = last;
                            if (sample != gbwt::invalid_sample() && sample.first > cursor &&
                                sample.first <= last)
                            {
                                gap_end = sample.first - 1u;
                            }

                            child_ranges.clear();
                            gbwt::size_type run_cursor = cursor;
                            while (run_cursor <= gap_end)
                            {
                                gbwt::size_type run_end = 0u;
                                const gbwt::edge_type edge = record.runLF(run_cursor, run_end);
                                if (edge == gbwt::invalid_edge() ||
                                    edge.first == gbwt::invalid_node() ||
                                    !index.contains(edge.first))
                                {
                                    gbz_fail(
                                        "GBZ batch-DA presence could not advance an unsampled range");
                                }
                                const gbwt::size_type take_end = std::min(run_end, gap_end);
                                const gbwt::size_type width = take_end - run_cursor;
                                if (edge.second >
                                    std::numeric_limits<gbwt::size_type>::max() - width)
                                {
                                    gbz_fail("GBZ batch-DA presence child range overflow");
                                }
                                const gbwt::range_type child(edge.second, edge.second + width);
                                bool merged_child = false;
                                for (auto &entry : child_ranges)
                                {
                                    if (entry.first != edge.first)
                                        continue;
                                    if (child.first < entry.second.first)
                                        entry.second.first = child.first;
                                    if (child.second > entry.second.second)
                                        entry.second.second = child.second;
                                    merged_child = true;
                                    break;
                                }
                                if (!merged_child)
                                {
                                    child_ranges.push_back({edge.first, child});
                                }
                                ++stats.run_fragments;
                                if (take_end == std::numeric_limits<gbwt::size_type>::max())
                                {
                                    gbz_fail("GBZ batch-DA presence range cursor overflow");
                                }
                                run_cursor = take_end + 1u;
                            }
                            for (const auto &child_entry : child_ranges)
                            {
                                const gbwt::node_type child_node = child_entry.first;
                                const gbwt::range_type child_range = child_entry.second;
                                for (std::size_t j = range_begin; j < range_end; ++j)
                                {
                                    if (!endpoint_active(j))
                                        continue;
                                    next.push_back({child_node, child_range.first,
                                                    child_range.second, current[j].endpoint_id});
                                }
                                if (stats.max_pending < static_cast<std::uint64_t>(next.size()))
                                {
                                    stats.max_pending = static_cast<std::uint64_t>(next.size());
                                }
                                if (max_active_states != 0u &&
                                    next.size() > static_cast<std::size_t>(max_active_states))
                                {
                                    gbz_fail("GBZ batch-DA presence next range budget exceeded");
                                }
                            }
                            if (child_ranges.empty())
                            {
                                gbz_fail(
                                    "GBZ batch-DA presence could not advance an unsampled range");
                            }
                            cursor = gap_end + 1u;
                        }
                        range_begin = range_end;
                    }
                    group_begin = group_end;
                }

                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_batch_da"
                              << " wave=" << wave << " current_ranges=" << current.size()
                              << " next_ranges=" << next.size() << " roots=" << stats.roots
                              << " nonempty_roots=" << stats.nonempty_roots
                              << " range_states=" << stats.range_states
                              << " run_fragments=" << stats.run_fragments
                              << " sampled_positions=" << stats.sampled_positions
                              << " sequence_hits=" << stats.sequence_hits
                              << " unique_postings=" << unique_postings
                              << " duplicate_postings=" << duplicate_postings
                              << " saturated_roots=" << stats.saturated_roots
                              << " max_active=" << stats.max_pending << "\n";
                }
                current.swap(next);
            }
            stats.root_classes = wave;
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

        void merge_targeted_explicit_pairs_by_endpoint(
            std::vector<CompactPairRecord> &pairs,
            const std::vector<CompactEndpointProfile> &endpoints, std::uint8_t enabled_topologies)
        {
            if (pairs.empty())
                return;
            const auto endpoint_key = [](const CompactPairRecord &pair)
            {
                std::uint64_t first = pair.first_side >> 1u;
                std::uint64_t second = pair.second_side >> 1u;
                if (second < first)
                    std::swap(first, second);
                return std::make_pair(first, second);
            };
            const auto side_display_less = [&](std::uint64_t left, std::uint64_t right)
            {
                const std::string &left_name = endpoints[static_cast<std::size_t>(left >> 1u)].name;
                const std::string &right_name =
                    endpoints[static_cast<std::size_t>(right >> 1u)].name;
                if (left_name != right_name)
                    return left_name < right_name;
                return (left & 1u) < (right & 1u);
            };
            const auto pair_display_less =
                [&](const CompactPairRecord &left, const CompactPairRecord &right)
            {
                if (side_display_less(left.first_side, right.first_side))
                    return true;
                if (side_display_less(right.first_side, left.first_side))
                    return false;
                return side_display_less(left.second_side, right.second_side);
            };
            for (CompactPairRecord &pair : pairs)
            {
                if (side_display_less(pair.second_side, pair.first_side))
                {
                    std::swap(pair.first_side, pair.second_side);
                }
            }
            std::sort(pairs.begin(), pairs.end(),
                      [&](const CompactPairRecord &left, const CompactPairRecord &right)
                      {
                          const auto left_key = endpoint_key(left);
                          const auto right_key = endpoint_key(right);
                          if (left_key != right_key)
                              return left_key < right_key;
                          if (pair_display_less(left, right))
                              return true;
                          if (pair_display_less(right, left))
                              return false;
                          if (left.topology_mask != right.topology_mask)
                          {
                              return left.topology_mask < right.topology_mask;
                          }
                          return left.nontrivial_topology_mask < right.nontrivial_topology_mask;
                      });
            std::size_t out = 0u;
            for (const CompactPairRecord &source : pairs)
            {
                if (out != 0u && endpoint_key(pairs[out - 1u]) == endpoint_key(source))
                {
                    CompactPairRecord &destination = pairs[out - 1u];
                    const bool destination_active =
                        (destination.topology_mask & enabled_topologies) != 0u;
                    const bool source_active = (source.topology_mask & enabled_topologies) != 0u;
                    if ((!destination_active && source_active) ||
                        (destination_active == source_active &&
                         pair_display_less(source, destination)))
                    {
                        destination.first_side = source.first_side;
                        destination.second_side = source.second_side;
                    }
                    destination.topology_mask =
                        static_cast<std::uint8_t>(destination.topology_mask | source.topology_mask);
                    destination.nontrivial_topology_mask = static_cast<std::uint8_t>(
                        destination.nontrivial_topology_mask | source.nontrivial_topology_mask);
                }
                else
                {
                    pairs[out++] = source;
                }
            }
            pairs.resize(out);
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

    std::uint64_t memo_da_probe_roots_from_environment()
    {
        // The debug probe is always off at run time
        return 0u;
    }

    CompactIndex build_gbz_compact_index_targeted(gbwtgraph::GBZ &gbz,
                                                  CompactIdCandidates candidates,
                                                  CompactSelection selection, bool include_trivial,
                                                  bool include_superbubbles,
                                                  bool include_ultrabubbles,
                                                  bool presence_only_for_tsv)
    {
        const gbwt::GBWT &index = gbz.index;
        auto &graph = gbz.graph;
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

        const bool use_logical_metadata =
            presence_only_for_tsv && index.hasMetadata() && index.metadata.hasPathNames();
        std::uint64_t logical_path_count = static_cast<std::uint64_t>(path_count_gbwt);
        std::vector<CompactPathId> gbwt_path_to_logical;
        if (presence_only_for_tsv)
        {
            if (use_logical_metadata)
            {
                auto grouping = spqr_partition_index::gbwt_logical_haplotypes::derive(
                    index, spqr_partition_index::gbwt_logical_haplotypes::RuleId::
                               ExplicitDerivedFromGbwtMetadataV1);
                logical_path_count = grouping.receipt().logical_groups;
                if (logical_path_count >
                    static_cast<std::uint64_t>(std::numeric_limits<CompactPathId>::max()))
                {
                    gbz_fail("GBZ logical haplotype count exceeds compact path-id range");
                }
                const auto &mapping = grouping.record_to_logical();
                gbwt_path_to_logical.resize(mapping.size());
                for (std::size_t path_id = 0; path_id != mapping.size(); ++path_id)
                {
                    if (mapping[path_id] >
                        static_cast<std::uint64_t>(std::numeric_limits<CompactPathId>::max()))
                    {
                        gbz_fail("GBZ logical haplotype id exceeds compact path-id range");
                    }
                    gbwt_path_to_logical[path_id] = static_cast<CompactPathId>(mapping[path_id]);
                }
            }
            else if (path_count_gbwt >
                     static_cast<gbwt::size_type>(std::numeric_limits<CompactPathId>::max()))
            {
                gbz_fail("GBZ path count exceeds the haplobubble compact in-memory path-id range");
            }
        }
        else if (path_count_gbwt >
                 static_cast<gbwt::size_type>(std::numeric_limits<CompactPathId>::max()))
        {
            gbz_fail("GBZ path count exceeds the haplobubble compact in-memory path-id range");
        }

        CompactIndex result;
        result.selection = selection;
        result.include_trivial = include_trivial;
        result.include_superbubbles = include_superbubbles;
        result.include_ultrabubbles = include_ultrabubbles;
        result.path_count = logical_path_count;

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
        const std::size_t explicit_pairs_before_merge = result.explicit_pairs.size();
        const std::uint8_t merge_enabled_topologies = static_cast<std::uint8_t>(
            TopologySnarl | TopologyTwoSep | (include_superbubbles ? TopologySuperbubble : 0u) |
            (include_ultrabubbles ? TopologyUltrabubble : 0u));
        merge_targeted_explicit_pairs_by_endpoint(result.explicit_pairs, result.endpoints,
                                                  merge_enabled_topologies);

        candidate_name_used.clear();
        candidate_name_used.shrink_to_fit();
        endpoint_name_ids.clear();
        endpoint_name_ids.shrink_to_fit();

        if (result.endpoints.empty())
            return result;
        const bool graph_has_nodes = graph.get_node_count() != 0u;
        const bool graph_has_segments = graph_has_nodes && graph.has_segment_names();
        const bool index_only_numeric_nodes = !graph_has_nodes && numeric_candidates;
        if (!graph_has_nodes && !index_only_numeric_nodes)
            return result;

        handlegraph::nid_t min_node = 0;
        handlegraph::nid_t max_node = 0;
        std::uint64_t span64 = 0u;
        if (graph_has_nodes)
        {
            min_node = graph.min_node_id();
            max_node = graph.max_node_id();
            span64 = gbz_parser_detail::node_span(min_node, max_node);
            const std::size_t entries =
                graph_has_segments ? graph.segments.size() : graph.get_node_count();
            if (span64 > std::numeric_limits<std::size_t>::max() ||
                gbz_parser_detail::sparse_node_map(span64, entries))
            {
                gbz_fail("GBZ strict bubble mode requires a dense 32-bit graph");
            }
        }
        else
        {
            std::uint64_t valid_min = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t valid_max = 0u;
            for (const std::uint64_t value : numeric_endpoint_values)
            {
                if (value >
                    static_cast<std::uint64_t>(std::numeric_limits<handlegraph::nid_t>::max()))
                {
                    continue;
                }
                valid_min = std::min(valid_min, value);
                valid_max = std::max(valid_max, value);
            }
            if (valid_min == std::numeric_limits<std::uint64_t>::max())
                return result;
            min_node = static_cast<handlegraph::nid_t>(valid_min);
            max_node = static_cast<handlegraph::nid_t>(valid_max);
            span64 = gbz_parser_detail::node_span(min_node, max_node);
            const std::uint64_t index_only_max_span =
                parse_env_u64("BF_HAPLOBUBBLE_GBZ_INDEX_ONLY_NUMERIC_MAX_SPAN", 1000000000ull);
            if (span64 > std::numeric_limits<std::size_t>::max() ||
                (index_only_max_span != 0u && span64 > index_only_max_span))
            {
                gbz_fail("GBZ index-only targeted endpoint span is too large");
            }
        }
        const std::size_t span = static_cast<std::size_t>(span64);
        const std::size_t lf_cache_node_budget = graph_has_nodes ? graph.get_node_count() : span;
        const auto node_offset = [&](handlegraph::nid_t node)
        { return gbz_parser_detail::node_offset(node, min_node, span); };
        const auto gbwt_node_present = [&](handlegraph::nid_t node) -> bool
        {
            if (node < min_node || node > max_node || node < 0)
                return false;
            const auto raw_node = static_cast<gbwt::size_type>(node);
            return index.contains(gbwt::Node::encode(raw_node, false)) ||
                   index.contains(gbwt::Node::encode(raw_node, true));
        };

        struct TargetNodeRange
        {
            handlegraph::nid_t first = 0;
            std::uint64_t count = 0u;
            std::uint32_t endpoint_id = no_endpoint32;
        };
        std::vector<std::uint32_t> node_to_endpoint;
        std::vector<TargetNodeRange> endpoint_node_ranges;
        if (presence_only_for_tsv)
        {
            endpoint_node_ranges.reserve(result.endpoints.size());
        }
        else
        {
            node_to_endpoint.assign(span, no_endpoint32);
        }
        const auto add_endpoint_node_range =
            [&](handlegraph::nid_t first, std::uint64_t count64, std::uint32_t endpoint_id)
        {
            if (count64 == 0u || endpoint_id == no_endpoint32)
                return;
            const std::size_t begin = node_offset(first);
            if (count64 > static_cast<std::uint64_t>(span - begin))
            {
                gbz_fail("GBZ has an invalid segment translation");
            }
            if (presence_only_for_tsv)
            {
                endpoint_node_ranges.push_back({first, count64, endpoint_id});
                return;
            }
            std::fill_n(node_to_endpoint.begin() + begin, static_cast<std::size_t>(count64),
                        endpoint_id);
        };
        const auto add_endpoint_node = [&](handlegraph::nid_t node, std::uint32_t endpoint_id)
        { add_endpoint_node_range(node, 1u, endpoint_id); };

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
            if (graph_has_segments)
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
                        if (endpoint_id != no_endpoint32 && gbwt_node_present(first))
                        {
                            const std::uint64_t count64 = static_cast<std::uint64_t>(limit) -
                                                          static_cast<std::uint64_t>(first);
                            add_endpoint_node_range(first, count64, endpoint_id);
                        }
                    }
                    boundary = next;
                }
            }
            else
            {
                std::uint64_t numeric_direct_filled = 0u;
                std::uint64_t numeric_out_of_range = 0u;
                for (std::size_t endpoint_id = 0u; endpoint_id < numeric_endpoint_values.size();
                     ++endpoint_id)
                {
                    const std::uint64_t value = numeric_endpoint_values[endpoint_id];
                    if (value >
                        static_cast<std::uint64_t>(std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        ++numeric_out_of_range;
                        continue;
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(value);
                    if (node < min_node || node > max_node)
                    {
                        ++numeric_out_of_range;
                        continue;
                    }
                    const gbwt::size_type raw_node = static_cast<gbwt::size_type>(node);
                    if (!index.contains(gbwt::Node::encode(raw_node, false)) &&
                        !index.contains(gbwt::Node::encode(raw_node, true)))
                    {
                        ++numeric_out_of_range;
                        continue;
                    }
                    add_endpoint_node(node, static_cast<std::uint32_t>(endpoint_id));
                    ++numeric_direct_filled;
                }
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
            if (graph_has_segments)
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
                    if (found != endpoint_by_name.end() && gbwt_node_present(first))
                    {
                        const std::uint64_t count64 =
                            static_cast<std::uint64_t>(limit) - static_cast<std::uint64_t>(first);
                        add_endpoint_node_range(first, count64, found->second);
                    }
                    boundary = next;
                }
            }
            else
            {
                for (gbwt::node_type encoded = index.firstNode(); encoded < index.sigma();
                     encoded += 2u)
                {
                    const gbwt::size_type raw_id = gbwt::Node::id(encoded);
                    if (raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        continue;
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                    if (!gbwt_node_present(node))
                        continue;
                    const auto found = endpoint_by_name.find(std::to_string(node));
                    if (found != endpoint_by_name.end())
                    {
                        add_endpoint_node(node, found->second);
                    }
                }
            }
        }

        candidate_numeric.clear();
        candidate_numeric.shrink_to_fit();
        numeric_endpoint_values.clear();
        numeric_endpoint_values.shrink_to_fit();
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
            const bool debug_timing = false || false;
            const char *presence_locate_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PRESENCE_LOCATE");
            const bool use_presence_locate =
                presence_locate_env != nullptr &&
                !(presence_locate_env[0] == '0' && presence_locate_env[1] == '\0');
            const char *fast_locate_ram_env = std::getenv("BF_HAPLOBUBBLE_GBZ_FAST_LOCATE_RAM");
            const bool use_fast_locate_ram =
                fast_locate_ram_env != nullptr &&
                !(fast_locate_ram_env[0] == '0' && fast_locate_ram_env[1] == '\0');
            const char *extract_scan_env = std::getenv("BF_HAPLOBUBBLE_GBZ_EXTRACT_SCAN");
            const bool use_extract_scan =
                extract_scan_env != nullptr &&
                !(extract_scan_env[0] == '0' && extract_scan_env[1] == '\0');
            const char *range_lf_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PRESENCE_RANGE_LF");
            const bool use_range_lf =
                range_lf_env != nullptr && !(range_lf_env[0] == '0' && range_lf_env[1] == '\0');
            const char *batch_da_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PRESENCE_BATCH_DA");
            const bool use_batch_da =
                batch_da_env != nullptr && !(batch_da_env[0] == '0' && batch_da_env[1] == '\0');
            const std::uint64_t memo_da_probe_roots = memo_da_probe_roots_from_environment();
            const bool use_memo_da_probe = memo_da_probe_roots != 0u;
            std::uint64_t memo_da_probe_max_states = MEMO_DA_DEFAULT_MAX_STATES;
            std::uint64_t memo_da_probe_max_bytes = MEMO_DA_DEFAULT_MAX_BYTES;
            if (use_memo_da_probe)
            {
                const char *pair_early_probe_env =
                    std::getenv("BF_HAPLOBUBBLE_GBZ_PAIR_EARLY_STOP");
                if (pair_early_probe_env != nullptr &&
                    !(pair_early_probe_env[0] == '0' && pair_early_probe_env[1] == '\0'))
                {
                    gbz_fail(
                        "haplobubble MemoDA probe and pair early-stop backend are mutually exclusive");
                }
                memo_da_probe_max_states = parse_memo_da_env_u64(
                    "BF_HAPLOBUBBLE_GBZ_MEMO_DA_PROBE_MAX_STATES", MEMO_DA_DEFAULT_MAX_STATES);
                memo_da_probe_max_bytes = parse_memo_da_env_u64(
                    "BF_HAPLOBUBBLE_GBZ_MEMO_DA_PROBE_MAX_BYTES", MEMO_DA_DEFAULT_MAX_BYTES);
                if (memo_da_probe_max_states == 0u || memo_da_probe_max_bytes == 0u)
                {
                    gbz_fail("haplobubble MemoDA probe budgets must be positive integers");
                }
            }
            if ((use_presence_locate ? 1 : 0) + (use_fast_locate_ram ? 1 : 0) +
                    (use_extract_scan ? 1 : 0) + (use_range_lf ? 1 : 0) + (use_batch_da ? 1 : 0) +
                    (use_memo_da_probe ? 1 : 0) >
                1)
            {
                gbz_fail("GBZ presence backends and the MemoDA probe are mutually exclusive");
            }

            std::sort(endpoint_node_ranges.begin(), endpoint_node_ranges.end(),
                      [](const TargetNodeRange &left, const TargetNodeRange &right)
                      {
                          if (left.first != right.first)
                              return left.first < right.first;
                          if (left.count != right.count)
                              return left.count < right.count;
                          return left.endpoint_id < right.endpoint_id;
                      });

            std::uint64_t target_node_count64 = 0u;
            for (const TargetNodeRange &range : endpoint_node_ranges)
            {
                if (range.endpoint_id == no_endpoint32 || range.count == 0u)
                    continue;
                if (range.count > std::numeric_limits<std::uint64_t>::max() - target_node_count64)
                {
                    gbz_fail("GBZ targeted endpoint node count overflow");
                }
                target_node_count64 += range.count;
            }
            if (target_node_count64 >
                static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                gbz_fail("GBZ targeted endpoint node count exceeds addressable memory");
            }

            const bool backend_scans_paths = !use_presence_locate && !use_fast_locate_ram &&
                                             !use_range_lf && !use_batch_da && !use_memo_da_probe;
            const std::uint64_t dense_lookup_max_span =
                parse_env_u64("BF_HAPLOBUBBLE_GBZ_DENSE_TARGET_LOOKUP_MAX_SPAN", 300000000ull);
            const bool use_dense_target_lookup =
                backend_scans_paths && span64 <= dense_lookup_max_span;
            std::vector<std::uint32_t> dense_target_endpoint;
            if (use_dense_target_lookup)
            {
                dense_target_endpoint.assign(span, no_endpoint32);
            }

            const std::size_t target_word_count = (span + 63u) / 64u;
            std::vector<std::uint64_t> target_words(target_word_count, 0u);
            std::vector<std::uint32_t> endpoint_by_rank;
            endpoint_by_rank.reserve(static_cast<std::size_t>(target_node_count64));

            for (const TargetNodeRange &range : endpoint_node_ranges)
            {
                if (range.endpoint_id == no_endpoint32 || range.count == 0u)
                    continue;
                const std::size_t begin = node_offset(range.first);
                if (range.count > static_cast<std::uint64_t>(span - begin))
                {
                    gbz_fail("GBZ has an invalid endpoint node range");
                }
                for (std::uint64_t delta = 0u; delta < range.count; ++delta)
                {
                    const std::size_t offset = begin + static_cast<std::size_t>(delta);
                    const std::size_t word_index = offset >> 6u;
                    const std::uint64_t mask = 1ull << (offset & 63u);
                    std::uint64_t &word = target_words[word_index];
                    if ((word & mask) != 0u)
                    {
                        gbz_fail("GBZ targeted endpoint node ranges overlap");
                    }
                    word |= mask;
                    if (!dense_target_endpoint.empty())
                    {
                        dense_target_endpoint[offset] = range.endpoint_id;
                    }
                    endpoint_by_rank.push_back(range.endpoint_id);
                }
            }
            std::vector<TargetNodeRange>().swap(endpoint_node_ranges);

            std::vector<std::uint32_t> rank_before_word(target_words.size() + 1u, 0u);
            std::uint64_t rank_prefix = 0u;
            for (std::size_t word_index = 0u; word_index < target_words.size(); ++word_index)
            {
                if (rank_prefix >
                    static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
                {
                    gbz_fail("GBZ targeted endpoint rank exceeds 32-bit range");
                }
                rank_before_word[word_index] = static_cast<std::uint32_t>(rank_prefix);
                rank_prefix +=
                    static_cast<std::uint64_t>(__builtin_popcountll(target_words[word_index]));
            }
            if (rank_prefix > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                gbz_fail("GBZ targeted endpoint rank exceeds 32-bit range");
            }
            rank_before_word[target_words.size()] = static_cast<std::uint32_t>(rank_prefix);
            if (rank_prefix != static_cast<std::uint64_t>(endpoint_by_rank.size()))
            {
                throw std::logic_error("haplobubble GBZ targeted endpoint rank table mismatch");
            }
            if (debug_timing)
            {
                std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_endpoint_lookup"
                          << " span=" << span64 << " target_nodes=" << target_node_count64
                          << " dense=" << (!dense_target_endpoint.empty() ? 1 : 0)
                          << " dense_max_span=" << dense_lookup_max_span << "\n";
            }
            const char *eventflow_env = nullptr;
            if (eventflow_env != nullptr && std::strcmp(eventflow_env, "0") != 0 &&
                std::strcmp(eventflow_env, "1") != 0 && std::strcmp(eventflow_env, "kahn") != 0)
            {
                gbz_fail("BF_HAPLOBUBBLE_GBZ_EVENTFLOW_PROBE must be 0, 1, or kahn");
            }
            const bool eventflow_probe =
                eventflow_env != nullptr && std::strcmp(eventflow_env, "0") != 0;
            const bool eventflow_kahn = eventflow_probe && std::strcmp(eventflow_env, "kahn") == 0;
            if (eventflow_probe && use_memo_da_probe)
            {
                gbz_fail("haplobubble Eventflow and MemoDA probes are mutually exclusive");
            }
            if (eventflow_probe)
            {
                const char *forward_sample_env = nullptr;
                std::uint64_t forward_sample_paths = 0u;
                bool forward_full = false;
                if (forward_sample_env != nullptr)
                {
                    if (forward_sample_env[0] == '\0')
                    {
                        gbz_fail("haplobubble eventflow forward sample path count is empty");
                    }
                    if (std::strcmp(forward_sample_env, "full") == 0)
                    {
                        forward_full = true;
                        forward_sample_paths = static_cast<std::uint64_t>(path_count_gbwt);
                    }
                    else
                    {
                        forward_sample_paths =
                            parse_env_u64("BF_HAPLOBUBBLE_GBZ_EVENTFLOW_FORWARD_SAMPLE_PATHS", 0u);
                        if (forward_sample_paths == 0u)
                        {
                            gbz_fail(
                                "haplobubble eventflow forward sample path count must be positive or full");
                        }
                        if (forward_sample_paths > static_cast<std::uint64_t>(path_count_gbwt))
                        {
                            gbz_fail(
                                "haplobubble eventflow forward sample path count exceeds forward paths");
                        }
                    }
                }
                std::vector<std::uint32_t> kahn_indegree;
                std::vector<std::uint64_t> kahn_nonempty_words;
                if (eventflow_kahn)
                {
                    const std::uint64_t sigma64 = static_cast<std::uint64_t>(index.sigma());
                    if (sigma64 >
                            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) ||
                        sigma64 >
                            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                    {
                        gbz_fail(
                            "haplobubble Kahn support graph alphabet exceeds compact node range");
                    }
                    const std::size_t sigma = static_cast<std::size_t>(sigma64);
                    kahn_indegree.assign(sigma, 0u);
                    kahn_nonempty_words.assign((sigma + 63u) / 64u, 0u);
                }
                const std::size_t branch_word_count =
                    (forward_sample_paths == 0u || eventflow_kahn)
                        ? 0u
                        : (static_cast<std::size_t>(index.sigma()) + 63u) / 64u;
                std::vector<std::uint64_t> branch_words(branch_word_count, 0u);
                const auto started = std::chrono::steady_clock::now();
                std::uint64_t records_scanned = 0u;
                std::uint64_t nonempty_records = 0u;
                std::uint64_t total_physical_runs = 0u;
                std::uint64_t total_logical_runs = 0u;
                std::uint64_t total_record_mass = 0u;
                std::uint64_t uniform_nodes = 0u;
                std::uint64_t uniform_physical_runs = 0u;
                std::uint64_t uniform_logical_runs = 0u;
                std::uint64_t uniform_mass = 0u;
                std::uint64_t uniform_to_endmarker_nodes = 0u;
                std::uint64_t uniform_to_endmarker_mass = 0u;
                std::uint64_t branch_nodes = 0u;
                std::uint64_t branch_physical_runs = 0u;
                std::uint64_t branch_logical_runs = 0u;
                std::uint64_t branch_mass = 0u;
                std::uint64_t max_record_mass = 0u;
                std::uint64_t max_record_physical_runs = 0u;
                std::uint64_t records_with_endmarker_successor = 0u;
                std::uint64_t kahn_support_edges = 0u;
                std::uint64_t kahn_expected_non_end_mass = 0u;
                for (gbwt::node_type node = 0u; node < index.sigma(); ++node)
                {
                    if (node == gbwt::ENDMARKER)
                        continue;
                    ++records_scanned;
                    if (!index.contains(node) || index.empty(node))
                        continue;
                    ++nonempty_records;
                    const gbwt::CompressedRecord record = index.record(node);
                    if (eventflow_kahn)
                    {
                        const std::size_t node_index = static_cast<std::size_t>(node);
                        kahn_nonempty_words[node_index >> 6u] |= 1ull << (node_index & 63u);
                        gbwt::node_type previous_successor = gbwt::invalid_node();
                        bool have_previous_successor = false;
                        for (gbwt::rank_type outrank = 0u; outrank < record.outdegree(); ++outrank)
                        {
                            const gbwt::node_type successor = record.successor(outrank);
                            if (have_previous_successor && successor <= previous_successor)
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph successors are not distinct and increasing");
                            }
                            previous_successor = successor;
                            have_previous_successor = true;
                            if (successor == gbwt::ENDMARKER)
                                continue;
                            if (successor >= index.sigma())
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph successor exceeds the alphabet");
                            }
                            std::uint32_t &degree =
                                kahn_indegree[static_cast<std::size_t>(successor)];
                            if (degree == std::numeric_limits<std::uint32_t>::max())
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph indegree exceeds uint32_t");
                            }
                            ++degree;
                            if (kahn_support_edges == std::numeric_limits<std::uint64_t>::max())
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph edge count overflows uint64_t");
                            }
                            ++kahn_support_edges;
                        }
                    }
                    std::uint64_t record_physical_runs = 0u;
                    std::uint64_t record_logical_runs = 0u;
                    std::uint64_t record_mass = 0u;
                    gbwt::node_type first_successor = gbwt::invalid_node();
                    bool have_first_successor = false;
                    bool branch = false;
                    bool only_successor_is_endmarker = true;
                    bool has_endmarker_successor = false;
                    for (gbwt::CompressedRecordIterator iter(record); !iter.end(); ++iter)
                    {
                        const gbwt::node_type successor = record.successor(iter->first);
                        const std::uint64_t run_len = static_cast<std::uint64_t>(iter->second);
                        ++record_physical_runs;
                        if (eventflow_kahn &&
                            record_mass > std::numeric_limits<std::uint64_t>::max() - run_len)
                        {
                            gbz_fail(
                                "haplobubble Kahn support graph record mass overflows uint64_t");
                        }
                        record_logical_runs += successor == gbwt::ENDMARKER ? run_len : 1u;
                        record_mass += run_len;
                        if (successor == gbwt::ENDMARKER)
                        {
                            has_endmarker_successor = true;
                        }
                        else
                        {
                            only_successor_is_endmarker = false;
                        }
                        if (!have_first_successor)
                        {
                            first_successor = successor;
                            have_first_successor = true;
                        }
                        else if (successor != first_successor)
                        {
                            branch = true;
                        }
                    }
                    if (eventflow_kahn &&
                        record_physical_runs < static_cast<std::uint64_t>(record.outdegree()))
                    {
                        gbz_fail(
                            "haplobubble Kahn support graph has an outgoing edge without a run");
                    }
                    total_physical_runs += record_physical_runs;
                    total_logical_runs += record_logical_runs;
                    if (eventflow_kahn &&
                        total_record_mass > std::numeric_limits<std::uint64_t>::max() - record_mass)
                    {
                        gbz_fail("haplobubble Kahn support graph total mass overflows uint64_t");
                    }
                    total_record_mass += record_mass;
                    max_record_mass = std::max(max_record_mass, record_mass);
                    max_record_physical_runs =
                        std::max(max_record_physical_runs, record_physical_runs);
                    if (has_endmarker_successor)
                        ++records_with_endmarker_successor;
                    if (branch)
                    {
                        if (!branch_words.empty())
                        {
                            const std::size_t branch_word = static_cast<std::size_t>(node) >> 6u;
                            branch_words[branch_word] |= 1ull
                                                         << (static_cast<unsigned>(node) & 63u);
                        }
                        ++branch_nodes;
                        branch_physical_runs += record_physical_runs;
                        branch_logical_runs += record_logical_runs;
                        branch_mass += record_mass;
                    }
                    else
                    {
                        ++uniform_nodes;
                        uniform_physical_runs += record_physical_runs;
                        uniform_logical_runs += record_logical_runs;
                        uniform_mass += record_mass;
                        if (only_successor_is_endmarker)
                        {
                            ++uniform_to_endmarker_nodes;
                            uniform_to_endmarker_mass += record_mass;
                        }
                    }
                }
                if (eventflow_kahn)
                {
                    const std::uint64_t index_size = static_cast<std::uint64_t>(index.size());
                    const std::uint64_t sequence_count =
                        static_cast<std::uint64_t>(index.sequences());
                    if (sequence_count > index_size)
                    {
                        gbz_fail(
                            "haplobubble Kahn support graph sequence count exceeds index size");
                    }
                    kahn_expected_non_end_mass = index_size - sequence_count;
                    if (total_record_mass != kahn_expected_non_end_mass)
                    {
                        throw std::logic_error(
                            "haplobubble Kahn support graph non-END mass invariant failed");
                    }
                }
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                            std::chrono::steady_clock::now() - started)
                                            .count();
                std::cerr << "[HAPLOBUBBLE_EVENTFLOW] phase=static_records"
                          << " sigma=" << static_cast<std::uint64_t>(index.sigma())
                          << " records_scanned=" << records_scanned
                          << " nonempty_records=" << nonempty_records
                          << " total_physical_runs=" << total_physical_runs
                          << " total_logical_runs=" << total_logical_runs
                          << " total_record_mass=" << total_record_mass
                          << " uniform_nodes=" << uniform_nodes
                          << " uniform_physical_runs=" << uniform_physical_runs
                          << " uniform_logical_runs=" << uniform_logical_runs
                          << " uniform_mass=" << uniform_mass
                          << " uniform_to_endmarker_nodes=" << uniform_to_endmarker_nodes
                          << " uniform_to_endmarker_mass=" << uniform_to_endmarker_mass
                          << " branch_nodes=" << branch_nodes
                          << " branch_physical_runs=" << branch_physical_runs
                          << " branch_logical_runs=" << branch_logical_runs
                          << " branch_mass=" << branch_mass << " records_with_endmarker_successor="
                          << records_with_endmarker_successor
                          << " max_record_mass=" << max_record_mass
                          << " max_record_physical_runs=" << max_record_physical_runs
                          << " endpoint_count=" << result.endpoints.size()
                          << " target_rank_entries=" << endpoint_by_rank.size()
                          << " explicit_pairs=" << result.explicit_pairs.size()
                          << " target_nodes=" << target_node_count64
                          << " paths=" << static_cast<std::uint64_t>(path_count_gbwt)
                          << " logical_paths=" << logical_path_count
                          << " note=static_bidirectional_upper_bound_not_forward_token_mass"
                          << " ms=" << elapsed_ms << "\n";
                std::cerr.flush();
                if (eventflow_kahn)
                {
                    const auto kahn_started = std::chrono::steady_clock::now();
                    constexpr std::uint32_t kKahnPopped = std::numeric_limits<std::uint32_t>::max();
                    std::uint64_t observed_nonempty = 0u;
                    std::uint64_t observed_indegree_sum = 0u;
                    for (std::size_t node = 0u; node < kahn_indegree.size(); ++node)
                    {
                        const bool nonempty =
                            (kahn_nonempty_words[node >> 6u] & (1ull << (node & 63u))) != 0u;
                        const std::uint32_t degree = kahn_indegree[node];
                        if (!nonempty && degree != 0u)
                        {
                            gbz_fail("haplobubble Kahn support graph edge targets an empty record");
                        }
                        if (!nonempty)
                            continue;
                        ++observed_nonempty;
                        if (observed_indegree_sum > std::numeric_limits<std::uint64_t>::max() -
                                                        static_cast<std::uint64_t>(degree))
                        {
                            gbz_fail(
                                "haplobubble Kahn support graph indegree sum overflows uint64_t");
                        }
                        observed_indegree_sum += static_cast<std::uint64_t>(degree);
                    }
                    if (observed_nonempty != nonempty_records ||
                        observed_indegree_sum != kahn_support_edges)
                    {
                        throw std::logic_error(
                            "haplobubble Kahn support graph construction invariant failed");
                    }
                    if (nonempty_records >
                        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                    {
                        gbz_fail("haplobubble Kahn support graph queue exceeds addressable memory");
                    }

                    std::vector<std::uint32_t> zero_queue;
                    zero_queue.reserve(static_cast<std::size_t>(nonempty_records));
                    for (std::size_t word_index = 0u; word_index < kahn_nonempty_words.size();
                         ++word_index)
                    {
                        std::uint64_t word = kahn_nonempty_words[word_index];
                        while (word != 0u)
                        {
                            const unsigned bit = static_cast<unsigned>(__builtin_ctzll(word));
                            const std::size_t node = (word_index << 6u) + bit;
                            if (node >= kahn_indegree.size())
                            {
                                throw std::logic_error(
                                    "haplobubble Kahn support graph nonempty bitmap overflow");
                            }
                            if (kahn_indegree[node] == 0u)
                            {
                                zero_queue.push_back(static_cast<std::uint32_t>(node));
                            }
                            word &= word - 1u;
                        }
                    }
                    const std::uint64_t initial_zero_nodes =
                        static_cast<std::uint64_t>(zero_queue.size());
                    std::size_t queue_head = 0u;
                    std::uint64_t peeled_nodes = 0u;
                    std::uint64_t peeled_mass = 0u;
                    std::uint64_t peeled_edges = 0u;
                    while (queue_head < zero_queue.size())
                    {
                        const std::uint32_t source32 = zero_queue[queue_head++];
                        const std::size_t source = static_cast<std::size_t>(source32);
                        if (source == static_cast<std::size_t>(gbwt::ENDMARKER) ||
                            source >= kahn_indegree.size() ||
                            (kahn_nonempty_words[source >> 6u] & (1ull << (source & 63u))) == 0u ||
                            kahn_indegree[source] != 0u)
                        {
                            throw std::logic_error(
                                "haplobubble Kahn support graph queue contains an invalid record");
                        }
                        kahn_indegree[source] = kKahnPopped;
                        const gbwt::CompressedRecord record =
                            index.record(static_cast<gbwt::node_type>(source));
                        std::uint64_t record_mass = 0u;
                        for (gbwt::CompressedRecordIterator iter(record); !iter.end(); ++iter)
                        {
                            const std::uint64_t run_len = static_cast<std::uint64_t>(iter->second);
                            if (record_mass > std::numeric_limits<std::uint64_t>::max() - run_len)
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph record mass overflows uint64_t");
                            }
                            record_mass += run_len;
                        }
                        if (record_mass == 0u ||
                            peeled_mass > std::numeric_limits<std::uint64_t>::max() - record_mass)
                        {
                            gbz_fail("haplobubble Kahn support graph peeled mass is invalid");
                        }
                        peeled_mass += record_mass;
                        if (peeled_nodes == std::numeric_limits<std::uint64_t>::max())
                        {
                            gbz_fail("haplobubble Kahn support graph peeled node count overflows");
                        }
                        ++peeled_nodes;

                        std::uint64_t source_edges = 0u;
                        gbwt::node_type previous_successor = gbwt::invalid_node();
                        bool have_previous_successor = false;
                        for (gbwt::rank_type outrank = 0u; outrank < record.outdegree(); ++outrank)
                        {
                            const gbwt::node_type successor = record.successor(outrank);
                            if (have_previous_successor && successor <= previous_successor)
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph successors changed during peel");
                            }
                            previous_successor = successor;
                            have_previous_successor = true;
                            if (successor == gbwt::ENDMARKER)
                                continue;
                            if (successor >= index.sigma())
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph successor changed during peel");
                            }
                            const std::size_t destination = static_cast<std::size_t>(successor);
                            if ((kahn_nonempty_words[destination >> 6u] &
                                 (1ull << (destination & 63u))) == 0u)
                            {
                                gbz_fail(
                                    "haplobubble Kahn support graph peel targets an empty record");
                            }
                            std::uint32_t &degree = kahn_indegree[destination];
                            if (degree == kKahnPopped)
                            {
                                throw std::logic_error(
                                    "haplobubble Kahn support graph edge targets a popped record");
                            }
                            if (degree == 0u)
                            {
                                throw std::logic_error(
                                    "haplobubble Kahn support graph indegree underflow");
                            }
                            --degree;
                            if (degree == 0u)
                            {
                                if (zero_queue.size() >= static_cast<std::size_t>(nonempty_records))
                                {
                                    throw std::logic_error(
                                        "haplobubble Kahn support graph queue exceeds node count");
                                }
                                zero_queue.push_back(static_cast<std::uint32_t>(destination));
                            }
                            ++source_edges;
                        }
                        if (peeled_edges > std::numeric_limits<std::uint64_t>::max() - source_edges)
                        {
                            gbz_fail("haplobubble Kahn support graph peeled edge count overflows");
                        }
                        peeled_edges += source_edges;
                    }
                    if (queue_head != zero_queue.size() ||
                        peeled_nodes != static_cast<std::uint64_t>(zero_queue.size()) ||
                        peeled_nodes > nonempty_records || peeled_mass > total_record_mass ||
                        peeled_edges > kahn_support_edges)
                    {
                        throw std::logic_error(
                            "haplobubble Kahn support graph peel accounting invariant failed");
                    }

                    const std::uint64_t residual_nodes = nonempty_records - peeled_nodes;
                    const std::uint64_t residual_mass = total_record_mass - peeled_mass;
                    const std::uint64_t residual_edges = kahn_support_edges - peeled_edges;
                    std::uint64_t observed_peeled_nodes = 0u;
                    std::uint64_t observed_residual_nodes = 0u;
                    std::uint64_t residual_indegree_sum = 0u;
                    for (std::size_t node = 0u; node < kahn_indegree.size(); ++node)
                    {
                        if ((kahn_nonempty_words[node >> 6u] & (1ull << (node & 63u))) == 0u)
                        {
                            if (kahn_indegree[node] != 0u)
                            {
                                throw std::logic_error(
                                    "haplobubble Kahn support graph empty record retained indegree");
                            }
                            continue;
                        }
                        const std::uint32_t degree = kahn_indegree[node];
                        if (degree == kKahnPopped)
                        {
                            ++observed_peeled_nodes;
                        }
                        else if (degree == 0u)
                        {
                            throw std::logic_error(
                                "haplobubble Kahn support graph left an unprocessed zero record");
                        }
                        else
                        {
                            ++observed_residual_nodes;
                            if (residual_indegree_sum > std::numeric_limits<std::uint64_t>::max() -
                                                            static_cast<std::uint64_t>(degree))
                            {
                                gbz_fail(
                                    "haplobubble Kahn residual indegree sum overflows uint64_t");
                            }
                            residual_indegree_sum += static_cast<std::uint64_t>(degree);
                        }
                    }
                    if (observed_peeled_nodes != peeled_nodes ||
                        observed_residual_nodes != residual_nodes ||
                        residual_indegree_sum != residual_edges ||
                        peeled_edges >
                            std::numeric_limits<std::uint64_t>::max() - residual_indegree_sum ||
                        peeled_edges + residual_indegree_sum != kahn_support_edges ||
                        peeled_nodes + residual_nodes != nonempty_records ||
                        peeled_mass + residual_mass != total_record_mass ||
                        peeled_edges + residual_edges != kahn_support_edges)
                    {
                        throw std::logic_error(
                            "haplobubble Kahn support graph residual invariant failed");
                    }
                    const std::uint64_t body_decode_passes = nonempty_records + peeled_nodes;
                    const auto kahn_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                             std::chrono::steady_clock::now() - kahn_started)
                                             .count();
                    std::cerr << "[HAPLOBUBBLE_EVENTFLOW] phase=kahn_support_graph"
                              << " mode=kahn"
                              << " exact_scope=all_nonempty_records"
                              << " arc_domain=distinct_non_end_successors"
                              << " indegree_bits=32"
                              << " support_nodes=" << nonempty_records
                              << " support_mass=" << total_record_mass
                              << " expected_non_end_mass=" << kahn_expected_non_end_mass
                              << " support_edges=" << kahn_support_edges
                              << " initial_zero_nodes=" << initial_zero_nodes
                              << " peeled_nodes=" << peeled_nodes << " peeled_mass=" << peeled_mass
                              << " peeled_edges=" << peeled_edges
                              << " residual_nodes=" << residual_nodes
                              << " residual_mass=" << residual_mass
                              << " residual_edges=" << residual_edges
                              << " residual_indegree_sum=" << residual_indegree_sum
                              << " static_body_decodes=" << nonempty_records
                              << " peeled_extra_body_decodes=" << peeled_nodes
                              << " peeled_body_decodes_per_record=2"
                              << " residual_body_decodes_per_record=1"
                              << " body_decode_passes=" << body_decode_passes << " status=pass"
                              << " ms=" << kahn_ms << "\n";
                    std::cerr.flush();
                    std::exit(0);
                }
                if (forward_sample_paths == 0u)
                {
                    std::exit(0);
                }
                if ((total_record_mass & 1u) != 0u || path_count_gbwt == 0u)
                {
                    gbz_fail("haplobubble eventflow cannot derive forward-mass gate");
                }
                const std::uint64_t full_forward_mass = total_record_mass / 2u;
                const std::uint64_t forward_cap =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_EVENTFLOW_FORWARD_MAX_PROJECTED_STEPS", 0u);
                if (forward_cap == 0u)
                {
                    std::cerr << "[HAPLOBUBBLE_EVENTFLOW] phase=forward_mass_gate status=blocked"
                              << " reason=missing_nonzero_step_cap\n";
                    std::exit(2);
                }
                const unsigned __int128 projected_product =
                    static_cast<unsigned __int128>(full_forward_mass) *
                    static_cast<unsigned __int128>(forward_sample_paths);
                const unsigned __int128 projected_wide =
                    (projected_product + static_cast<unsigned __int128>(path_count_gbwt) - 1u) /
                    static_cast<unsigned __int128>(path_count_gbwt);
                if (projected_wide >
                    static_cast<unsigned __int128>(std::numeric_limits<std::uint64_t>::max()))
                {
                    gbz_fail("haplobubble eventflow projected forward mass overflows uint64_t");
                }
                const std::uint64_t projected_steps = static_cast<std::uint64_t>(projected_wide);
                if (projected_steps > forward_cap)
                {
                    std::cerr << "[HAPLOBUBBLE_EVENTFLOW] phase=forward_mass_gate status=blocked"
                              << " sample_paths=" << forward_sample_paths
                              << " forward_paths=" << static_cast<std::uint64_t>(path_count_gbwt)
                              << " projected_steps=" << projected_steps
                              << " step_cap=" << forward_cap << "\n";
                    std::exit(2);
                }
                std::cerr << "[HAPLOBUBBLE_EVENTFLOW] phase=forward_mass_gate status=pass"
                          << " sample_paths=" << forward_sample_paths
                          << " forward_paths=" << static_cast<std::uint64_t>(path_count_gbwt)
                          << " projected_steps=" << projected_steps << " step_cap=" << forward_cap
                          << "\n";
                std::cerr.flush();

                const auto forward_started = std::chrono::steady_clock::now();
                std::uint64_t sampled_paths = 0u;
                std::uint64_t forward_steps = 0u;
                std::uint64_t forward_branch_steps = 0u;
                std::uint64_t forward_uniform_steps = 0u;
                std::uint64_t forward_uniform_target_steps = 0u;
                std::uint64_t corridor_count = 0u;
                std::uint64_t corridor_mass = 0u;
                std::uint64_t corridor_ge2_count = 0u;
                std::uint64_t corridor_ge2_mass = 0u;
                std::uint64_t corridor_ge16_count = 0u;
                std::uint64_t corridor_ge16_mass = 0u;
                std::uint64_t terminal_corridor_count = 0u;
                std::uint64_t max_corridor_length = 0u;
                gbwt::size_type previous_path = gbwt::invalid_sequence();
                for (std::uint64_t sample_index = 0u; sample_index < forward_sample_paths;
                     ++sample_index)
                {
                    gbwt::size_type path_id = 0u;
                    if (forward_sample_paths == 1u)
                    {
                        path_id = path_count_gbwt / 2u;
                    }
                    else
                    {
                        const unsigned __int128 ordinal =
                            static_cast<unsigned __int128>(sample_index) *
                            static_cast<unsigned __int128>(path_count_gbwt - 1u) /
                            static_cast<unsigned __int128>(forward_sample_paths - 1u);
                        path_id = static_cast<gbwt::size_type>(ordinal);
                    }
                    if (path_id >= path_count_gbwt ||
                        (sampled_paths != 0u && path_id <= previous_path))
                    {
                        gbz_fail(
                            "haplobubble eventflow sampled path ids are not unique and increasing");
                    }
                    previous_path = path_id;
                    gbwt::edge_type position = index.start(gbwt::Path::encode(path_id, false));
                    if (position == gbwt::invalid_edge() || position.first == gbwt::ENDMARKER)
                    {
                        gbz_fail("haplobubble eventflow sampled an empty or invalid forward path");
                    }
                    std::uint64_t current_corridor = 0u;
                    const auto flush_corridor = [&](bool terminal)
                    {
                        if (current_corridor == 0u)
                            return;
                        ++corridor_count;
                        corridor_mass += current_corridor;
                        max_corridor_length = std::max(max_corridor_length, current_corridor);
                        if (current_corridor >= 2u)
                        {
                            ++corridor_ge2_count;
                            corridor_ge2_mass += current_corridor;
                        }
                        if (current_corridor >= 16u)
                        {
                            ++corridor_ge16_count;
                            corridor_ge16_mass += current_corridor;
                        }
                        if (terminal)
                            ++terminal_corridor_count;
                        current_corridor = 0u;
                    };
                    while (position.first != gbwt::ENDMARKER)
                    {
                        if (forward_steps >= forward_cap)
                        {
                            gbz_fail(
                                "haplobubble eventflow forward sample exceeded its hard step cap");
                        }
                        if (position.first >= index.sigma())
                        {
                            gbz_fail("haplobubble eventflow forward path contains an invalid node");
                        }
                        const std::size_t branch_word =
                            static_cast<std::size_t>(position.first) >> 6u;
                        const bool branch =
                            (branch_words[branch_word] &
                             (1ull << (static_cast<unsigned>(position.first) & 63u))) != 0u;
                        const gbwt::size_type raw_id = gbwt::Node::id(position.first);
                        bool target = false;
                        if (raw_id >= static_cast<gbwt::size_type>(min_node) &&
                            raw_id <= static_cast<gbwt::size_type>(max_node))
                        {
                            const std::size_t raw_offset = static_cast<std::size_t>(
                                raw_id - static_cast<gbwt::size_type>(min_node));
                            target = (target_words[raw_offset >> 6u] &
                                      (1ull << (raw_offset & 63u))) != 0u;
                        }
                        ++forward_steps;
                        if (branch)
                        {
                            ++forward_branch_steps;
                            flush_corridor(false);
                        }
                        else
                        {
                            ++forward_uniform_steps;
                            if (target)
                            {
                                ++forward_uniform_target_steps;
                                flush_corridor(false);
                            }
                            else
                            {
                                ++current_corridor;
                            }
                        }
                        position = index.LF(position);
                        if (position == gbwt::invalid_edge())
                        {
                            gbz_fail("haplobubble eventflow forward LF returned an invalid edge");
                        }
                    }
                    flush_corridor(true);
                    ++sampled_paths;
                }
                if (forward_steps != forward_branch_steps + forward_uniform_steps ||
                    forward_uniform_steps != forward_uniform_target_steps + corridor_mass ||
                    sampled_paths != forward_sample_paths)
                {
                    throw std::logic_error("haplobubble eventflow forward mass invariant failed");
                }
                if (forward_full && forward_steps != full_forward_mass)
                {
                    throw std::logic_error("haplobubble eventflow full forward mass mismatch");
                }
                const std::uint64_t branch_ppm =
                    forward_steps == 0u
                        ? 0u
                        : static_cast<std::uint64_t>(
                              static_cast<unsigned __int128>(forward_branch_steps) * 1000000u /
                              static_cast<unsigned __int128>(forward_steps));
                const std::uint64_t corridor_ge2_ppm =
                    forward_steps == 0u
                        ? 0u
                        : static_cast<std::uint64_t>(
                              static_cast<unsigned __int128>(corridor_ge2_mass) * 1000000u /
                              static_cast<unsigned __int128>(forward_steps));
                const auto forward_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                            std::chrono::steady_clock::now() - forward_started)
                                            .count();
                std::cerr << "[HAPLOBUBBLE_EVENTFLOW] phase=forward_mass"
                          << " mode=" << (forward_full ? "full" : "sample")
                          << " exact_scope=" << (forward_full ? "all" : "subset")
                          << " sample_scheme=ordinal_endpoints_v1"
                          << " sampled_paths=" << sampled_paths
                          << " forward_paths=" << static_cast<std::uint64_t>(path_count_gbwt)
                          << " forward_steps=" << forward_steps
                          << " branch_steps=" << forward_branch_steps
                          << " branch_ppm=" << branch_ppm
                          << " uniform_steps=" << forward_uniform_steps
                          << " uniform_target_steps=" << forward_uniform_target_steps
                          << " corridor_count=" << corridor_count
                          << " corridor_mass=" << corridor_mass
                          << " corridor_ge2_count=" << corridor_ge2_count
                          << " corridor_ge2_mass=" << corridor_ge2_mass
                          << " corridor_ge2_ppm=" << corridor_ge2_ppm
                          << " corridor_ge16_count=" << corridor_ge16_count
                          << " corridor_ge16_mass=" << corridor_ge16_mass
                          << " terminal_corridor_count=" << terminal_corridor_count
                          << " max_corridor_length=" << max_corridor_length << " ms=" << forward_ms
                          << "\n";
                std::exit(0);
            }

            const auto lookup_endpoint_for_node = [&](handlegraph::nid_t node) -> std::uint32_t
            {
                if (node < min_node || node > max_node)
                    return no_endpoint32;
                const std::size_t offset = node_offset(node);
                if (!dense_target_endpoint.empty())
                {
                    return dense_target_endpoint[offset];
                }
                const std::size_t word_index = offset >> 6u;
                const std::uint64_t mask = 1ull << (offset & 63u);
                const std::uint64_t word = target_words[word_index];
                if ((word & mask) == 0u)
                    return no_endpoint32;
                const std::uint64_t lower_mask = mask - 1ull;
                const std::size_t rank =
                    static_cast<std::size_t>(rank_before_word[word_index]) +
                    static_cast<std::size_t>(__builtin_popcountll(word & lower_mask));
                if (rank >= endpoint_by_rank.size())
                {
                    throw std::logic_error(
                        "haplobubble GBZ targeted endpoint rank lookup overflow");
                }
                return endpoint_by_rank[rank];
            };

            const auto logical_path_for_gbwt_path = [&](gbwt::size_type path_id) -> CompactPathId
            {
                if (path_id >= path_count_gbwt)
                {
                    gbz_fail("GBZ scan returned an out-of-range path id");
                }
                if (!use_logical_metadata)
                {
                    return static_cast<CompactPathId>(path_id);
                }
                return gbwt_path_to_logical[static_cast<std::size_t>(path_id)];
            };

            if (use_memo_da_probe)
            {
                // Free the graph now, because the probe never returns and std::exit skips destructors
                {
                    gbwtgraph::GBWTGraph retired_graph;
                    graph.swap(retired_graph);
                }
                run_memo_da_probe(index, sequence_count, logical_path_count,
                                  logical_path_for_gbwt_path, target_words, rank_before_word,
                                  endpoint_by_rank, min_node, span, result.endpoints.size(),
                                  memo_da_probe_roots, memo_da_probe_max_states,
                                  memo_da_probe_max_bytes);
            }

            if (path_count_gbwt >
                static_cast<gbwt::size_type>(std::numeric_limits<std::size_t>::max()))
            {
                gbz_fail("GBZ path count exceeds addressable memory");
            }
            std::vector<gbwt::size_type> path_order;
            if (!use_presence_locate && !use_fast_locate_ram && !use_range_lf && !use_batch_da &&
                !use_memo_da_probe)
            {
                path_order.reserve(static_cast<std::size_t>(path_count_gbwt));
                for (gbwt::size_type path_id = 0u; path_id < path_count_gbwt; ++path_id)
                {
                    path_order.push_back(path_id);
                }
                if (!use_extract_scan && use_logical_metadata)
                {
                    std::sort(path_order.begin(), path_order.end(),
                              [&](gbwt::size_type left, gbwt::size_type right)
                              {
                                  const gbwt::PathName &a = index.metadata.path(left);
                                  const gbwt::PathName &b = index.metadata.path(right);
                                  if (a.contig != b.contig)
                                      return a.contig < b.contig;
                                  if (a.count != b.count)
                                      return a.count < b.count;
                                  if (a.sample != b.sample)
                                      return a.sample < b.sample;
                                  if (a.phase != b.phase)
                                      return a.phase < b.phase;
                                  return left < right;
                              });
                }
            }

            if (use_presence_locate || use_fast_locate_ram || use_extract_scan || use_range_lf ||
                use_batch_da || use_memo_da_probe)
            {
                // Only the GBWT and endpoint tables are needed now, so free the GBZ graph (148M nodes)
                gbwtgraph::GBWTGraph empty_graph;
                graph.swap(empty_graph);
            }
            const char *pair_early_env = std::getenv("BF_HAPLOBUBBLE_GBZ_PAIR_EARLY_STOP");
            const bool use_pair_early_stop =
                pair_early_env != nullptr &&
                !(pair_early_env[0] == '0' && pair_early_env[1] == '\0');
            if (use_pair_early_stop && !use_presence_locate && !use_fast_locate_ram &&
                !use_extract_scan && !use_range_lf && !use_batch_da && !use_memo_da_probe &&
                result.snarls.empty() && !result.explicit_pairs.empty())
            {
                const std::size_t gbz_graph_node_count_for_lf = lf_cache_node_budget;
                gbwtgraph::GBWTGraph empty_graph;
                graph.swap(empty_graph);
                std::uint64_t scanned_paths = 0u;
                std::uint64_t scanned_steps = 0u;
                std::uint64_t endpoint_hits = 0u;
                std::uint64_t unique_postings = 0u;
                std::uint64_t duplicate_postings = 0u;
                std::uint64_t progress_next_steps = 100000000ull;
                TargetedLFCache lf_cache(index, gbz_graph_node_count_for_lf);
                TargetedJumpCache jump_cache(gbz_graph_node_count_for_lf);

                const char *pair_run_lf_index_env =
                    std::getenv("BF_HAPLOBUBBLE_GBZ_PAIR_RUN_LF_INDEX");
                const bool use_pair_run_lf_index =
                    pair_run_lf_index_env != nullptr &&
                    !(pair_run_lf_index_env[0] == '0' && pair_run_lf_index_env[1] == '\0');
                std::vector<std::uint32_t> pair_run_lf_record_first;
                std::vector<std::uint32_t> pair_run_lf_source_end;
                std::vector<gbwt::node_type> pair_run_lf_dest_node;
                std::vector<std::uint32_t> pair_run_lf_dest_begin;
                std::uint64_t pair_run_lf_index_runs = 0u;
                std::uint64_t pair_run_lf_index_queries = 0u;
                const auto build_pair_run_lf_index = [&]()
                {
                    const auto started = std::chrono::steady_clock::now();
                    const std::uint64_t sigma64 = static_cast<std::uint64_t>(index.sigma());
                    if (sigma64 + 1u >
                            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
                        sigma64 >=
                            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
                    {
                        gbz_fail("haplobubble GBZ pair run LF index sigma exceeds compact range");
                    }
                    const std::size_t sigma = static_cast<std::size_t>(sigma64);
                    pair_run_lf_record_first.assign(sigma + 1u, 0u);
                    std::uint64_t total_runs = 0u;
                    std::uint64_t nonempty_records = 0u;
                    for (gbwt::node_type node = 0u; node < index.sigma(); ++node)
                    {
                        if (total_runs >
                            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
                        {
                            gbz_fail(
                                "haplobubble GBZ pair run LF index run count exceeds compact range");
                        }
                        pair_run_lf_record_first[static_cast<std::size_t>(node)] =
                            static_cast<std::uint32_t>(total_runs);
                        if (node == gbwt::ENDMARKER || !index.contains(node) || index.empty(node))
                        {
                            continue;
                        }
                        ++nonempty_records;
                        const gbwt::CompressedRecord record = index.record(node);
                        for (gbwt::CompressedRecordIterator iter(record); !iter.end(); ++iter)
                        {
                            const gbwt::node_type successor = record.successor(iter->first);
                            const std::uint64_t logical_runs =
                                successor == gbwt::ENDMARKER
                                    ? static_cast<std::uint64_t>(iter->second)
                                    : 1u;
                            if (logical_runs > static_cast<std::uint64_t>(
                                                   std::numeric_limits<std::uint32_t>::max()) -
                                                   total_runs)
                            {
                                gbz_fail(
                                    "haplobubble GBZ pair run LF index run count exceeds compact range");
                            }
                            total_runs += logical_runs;
                        }
                    }
                    pair_run_lf_record_first[sigma] = static_cast<std::uint32_t>(total_runs);
                    pair_run_lf_source_end.reserve(static_cast<std::size_t>(total_runs));
                    pair_run_lf_dest_node.reserve(static_cast<std::size_t>(total_runs));
                    pair_run_lf_dest_begin.reserve(static_cast<std::size_t>(total_runs));
                    for (gbwt::node_type node = 0u; node < index.sigma(); ++node)
                    {
                        if (node == gbwt::ENDMARKER || !index.contains(node) || index.empty(node))
                        {
                            continue;
                        }
                        const gbwt::CompressedRecord record = index.record(node);
                        gbwt::size_type source_begin = 0u;
                        for (gbwt::CompressedRecordFullIterator iter(record); !iter.end(); ++iter)
                        {
                            const gbwt::size_type run_end = iter.offset() - 1u;
                            const gbwt::size_type run_len = iter->second;
                            const gbwt::edge_type edge_after = iter.edge();
                            const gbwt::node_type successor = edge_after.first;
                            if (run_end > static_cast<gbwt::size_type>(
                                              std::numeric_limits<std::uint32_t>::max()))
                            {
                                gbz_fail(
                                    "haplobubble GBZ pair run LF index source offset exceeds compact range");
                            }
                            if (successor == gbwt::ENDMARKER)
                            {
                                for (gbwt::size_type source = source_begin; source <= run_end;
                                     ++source)
                                {
                                    const gbwt::size_type tail = iter.offset() - source;
                                    if (edge_after.second < tail)
                                    {
                                        gbz_fail(
                                            "haplobubble GBZ pair run LF index invalid endmarker rank");
                                    }
                                    const gbwt::size_type dest = edge_after.second - tail;
                                    if (dest > static_cast<gbwt::size_type>(
                                                   std::numeric_limits<std::uint32_t>::max()))
                                    {
                                        gbz_fail(
                                            "haplobubble GBZ pair run LF index destination offset exceeds compact range");
                                    }
                                    pair_run_lf_source_end.push_back(
                                        static_cast<std::uint32_t>(source));
                                    pair_run_lf_dest_node.push_back(gbwt::ENDMARKER);
                                    pair_run_lf_dest_begin.push_back(
                                        static_cast<std::uint32_t>(dest));
                                }
                            }
                            else
                            {
                                if (edge_after.second < run_len)
                                {
                                    gbz_fail("haplobubble GBZ pair run LF index invalid rank");
                                }
                                const gbwt::size_type dest_begin = edge_after.second - run_len;
                                if (dest_begin > static_cast<gbwt::size_type>(
                                                     std::numeric_limits<std::uint32_t>::max()))
                                {
                                    gbz_fail(
                                        "haplobubble GBZ pair run LF index destination offset exceeds compact range");
                                }
                                pair_run_lf_source_end.push_back(
                                    static_cast<std::uint32_t>(run_end));
                                pair_run_lf_dest_node.push_back(successor);
                                pair_run_lf_dest_begin.push_back(
                                    static_cast<std::uint32_t>(dest_begin));
                            }
                            if (run_end == std::numeric_limits<gbwt::size_type>::max())
                            {
                                gbz_fail(
                                    "haplobubble GBZ pair run LF index source offset overflow");
                            }
                            source_begin = run_end + 1u;
                        }
                    }
                    pair_run_lf_index_runs = pair_run_lf_source_end.size();
                    if (pair_run_lf_index_runs != total_runs ||
                        pair_run_lf_dest_node.size() != pair_run_lf_source_end.size() ||
                        pair_run_lf_dest_begin.size() != pair_run_lf_source_end.size())
                    {
                        throw std::logic_error("haplobubble GBZ pair run LF index size mismatch");
                    }
                    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                             std::chrono::steady_clock::now() - started)
                                             .count();
                    std::cerr << "[HAPLOBUBBLE_DETAIL] pair_run_lf_index_build"
                              << " records=" << nonempty_records
                              << " runs=" << pair_run_lf_index_runs << " sigma=" << sigma64
                              << " ms=" << elapsed << "\n";
                };
                const auto pair_run_lf_index_advance = [&](gbwt::edge_type position,
                                                           gbwt::edge_type &advanced,
                                                           gbwt::range_type &run) -> bool
                {
                    if (!use_pair_run_lf_index || position.first == gbwt::invalid_node() ||
                        static_cast<std::uint64_t>(position.first) + 1u >
                            static_cast<std::uint64_t>(pair_run_lf_record_first.size()))
                    {
                        return false;
                    }
                    const std::size_t node = static_cast<std::size_t>(position.first);
                    if (node + 1u >= pair_run_lf_record_first.size())
                        return false;
                    const std::uint32_t begin = pair_run_lf_record_first[node];
                    const std::uint32_t end = pair_run_lf_record_first[node + 1u];
                    if (begin == end)
                        return false;
                    if (position.second >
                        static_cast<gbwt::size_type>(std::numeric_limits<std::uint32_t>::max()))
                    {
                        return false;
                    }
                    const std::uint32_t offset = static_cast<std::uint32_t>(position.second);
                    auto first = pair_run_lf_source_end.begin() + begin;
                    auto last = pair_run_lf_source_end.begin() + end;
                    auto it = std::lower_bound(first, last, offset);
                    if (it == last)
                        return false;
                    const std::size_t idx =
                        static_cast<std::size_t>(it - pair_run_lf_source_end.begin());
                    const std::uint32_t source_end = pair_run_lf_source_end[idx];
                    const std::uint32_t source_begin = idx == static_cast<std::size_t>(begin)
                                                           ? 0u
                                                           : pair_run_lf_source_end[idx - 1u] + 1u;
                    if (offset < source_begin || offset > source_end)
                        return false;
                    const std::uint32_t delta = offset - source_begin;
                    const std::uint32_t dest_begin = pair_run_lf_dest_begin[idx];
                    if (delta > std::numeric_limits<std::uint32_t>::max() - dest_begin)
                    {
                        return false;
                    }
                    advanced = gbwt::edge_type(pair_run_lf_dest_node[idx],
                                               static_cast<gbwt::size_type>(dest_begin + delta));
                    run = gbwt::range_type(source_begin, source_end);
                    ++pair_run_lf_index_queries;
                    return true;
                };
                if (use_pair_run_lf_index)
                {
                    std::cerr << "[HAPLOBUBBLE_TIMING] start pair_run_lf_index_build\n";
                    build_pair_run_lf_index();
                    std::cerr << "[HAPLOBUBBLE_TIMING] end pair_run_lf_index_build\n";
                }

                std::vector<std::uint8_t> endpoint_has_target(result.endpoints.size(), 0u);
                for (const std::uint32_t endpoint_id : endpoint_by_rank)
                {
                    if (endpoint_id >= endpoint_has_target.size())
                    {
                        throw std::logic_error("haplobubble GBZ endpoint rank table is invalid");
                    }
                    endpoint_has_target[endpoint_id] = 1u;
                }

                constexpr std::uint8_t PairSeenFirst = 1u << 0;
                constexpr std::uint8_t PairSeenSecond = 1u << 1;
                constexpr std::uint8_t PairDifferent = 1u << 2;
                constexpr std::uint8_t PairActive = 1u << 3;
                constexpr std::uint8_t PairConsidered = 1u << 4;
                const std::uint8_t enabled_topologies =
                    static_cast<std::uint8_t>(TopologySnarl | TopologyTwoSep |
                                              (include_superbubbles ? TopologySuperbubble : 0u) |
                                              (include_ultrabubbles ? TopologyUltrabubble : 0u));
                const std::size_t pair_count = result.explicit_pairs.size();
                if (pair_count >
                    static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
                {
                    gbz_fail("haplobubble pair early-stop pair count exceeds 32-bit range");
                }
                if (result.endpoints.size() >
                    static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
                {
                    gbz_fail("haplobubble pair early-stop endpoint count exceeds 32-bit range");
                }
                std::vector<std::uint32_t> pair_first(pair_count, no_endpoint32);
                std::vector<std::uint32_t> pair_second(pair_count, no_endpoint32);
                std::vector<std::uint8_t> pair_flags(pair_count, 0u);
                result.explicit_pair_strengths.assign(pair_count, StrengthClass::Unknown);
                std::vector<std::uint32_t> active_degree(result.endpoints.size(), 0u);
                std::uint64_t considered_pairs = 0u;
                std::uint64_t active_pair_count = 0u;
                std::uint64_t no_target_unknown_pairs = 0u;

                for (std::size_t pair_index = 0u; pair_index < pair_count; ++pair_index)
                {
                    const CompactPairRecord &pair = result.explicit_pairs[pair_index];
                    const std::uint8_t topology_source =
                        include_trivial ? pair.topology_mask : pair.nontrivial_topology_mask;
                    const std::uint8_t topology =
                        static_cast<std::uint8_t>(topology_source & enabled_topologies);
                    if (topology == 0u)
                        continue;
                    const std::uint32_t first = static_cast<std::uint32_t>(pair.first_side >> 1u);
                    const std::uint32_t second = static_cast<std::uint32_t>(pair.second_side >> 1u);
                    if (first >= result.endpoints.size() || second >= result.endpoints.size() ||
                        first == second)
                    {
                        throw std::runtime_error("haplobubble compact explicit pair is invalid");
                    }
                    pair_first[pair_index] = first;
                    pair_second[pair_index] = second;
                    pair_flags[pair_index] = PairConsidered;
                    ++considered_pairs;
                    if (endpoint_has_target[first] == 0u || endpoint_has_target[second] == 0u)
                    {
                        ++no_target_unknown_pairs;
                        continue;
                    }
                    pair_flags[pair_index] |= PairActive;
                    ++active_pair_count;
                    if (active_degree[first] == std::numeric_limits<std::uint32_t>::max() ||
                        active_degree[second] == std::numeric_limits<std::uint32_t>::max())
                    {
                        gbz_fail(
                            "haplobubble pair early-stop endpoint degree exceeds 32-bit range");
                    }
                    ++active_degree[first];
                    ++active_degree[second];
                }

                std::vector<std::uint64_t> incidence_offsets(result.endpoints.size() + 1u, 0u);
                for (std::size_t endpoint_id = 0u; endpoint_id < active_degree.size();
                     ++endpoint_id)
                {
                    incidence_offsets[endpoint_id + 1u] =
                        incidence_offsets[endpoint_id] + active_degree[endpoint_id];
                }
                if (incidence_offsets.back() != active_pair_count * 2u)
                {
                    throw std::logic_error("haplobubble pair early-stop incidence size mismatch");
                }
                if (incidence_offsets.back() >
                    static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                {
                    gbz_fail(
                        "haplobubble pair early-stop incidence table exceeds addressable memory");
                }
                std::vector<std::uint64_t> incidence_cursor = incidence_offsets;
                std::vector<std::uint32_t> incident_pairs(
                    static_cast<std::size_t>(incidence_offsets.back()), 0u);
                for (std::size_t pair_index = 0u; pair_index < pair_count; ++pair_index)
                {
                    if ((pair_flags[pair_index] & PairActive) == 0u)
                        continue;
                    const std::uint32_t first = pair_first[pair_index];
                    const std::uint32_t second = pair_second[pair_index];
                    incident_pairs[static_cast<std::size_t>(incidence_cursor[first]++)] =
                        static_cast<std::uint32_t>(pair_index);
                    incident_pairs[static_cast<std::size_t>(incidence_cursor[second]++)] =
                        static_cast<std::uint32_t>(pair_index);
                }
                std::vector<std::uint64_t>().swap(incidence_cursor);

                const std::uint64_t pair_logical_block_max_raw =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_PAIR_LOGICAL_BLOCK_MAX", 64ull);
                const std::size_t pair_logical_block_max =
                    static_cast<std::size_t>(std::max<std::uint64_t>(
                        1ull, std::min<std::uint64_t>(pair_logical_block_max_raw, 4096ull)));
                const std::size_t endpoint_block_stride_words =
                    (pair_logical_block_max + 63u) >> 6u;
                if (endpoint_block_stride_words == 0u ||
                    result.endpoints.size() >
                        std::numeric_limits<std::size_t>::max() / endpoint_block_stride_words)
                {
                    gbz_fail(
                        "haplobubble pair early-stop endpoint block mask exceeds addressable memory");
                }
                std::vector<std::uint64_t> endpoint_block_mask(
                    result.endpoints.size() * endpoint_block_stride_words, 0u);
                const bool single_word_logical_blocks = endpoint_block_stride_words == 1u;
                std::vector<std::uint32_t> endpoint_block_stamp;
                if (!single_word_logical_blocks)
                {
                    endpoint_block_stamp.assign(result.endpoints.size(), 0u);
                }
                std::vector<std::uint32_t> unit_touched;
                unit_touched.reserve(1u << 20u);
                std::vector<std::uint32_t> pair_visit_stamp(pair_count, 0u);
                std::vector<std::uint32_t> touched_pairs;
                touched_pairs.reserve(std::min<std::size_t>(pair_count, 1u << 20u));
                std::uint32_t current_pair_visit_stamp = 0u;
                std::uint32_t current_endpoint_block_stamp = 0u;
                std::size_t current_logical_block_words = 1u;
                const unsigned pair_round_robin_quantum =
                    static_cast<unsigned>(std::max<std::uint64_t>(
                        1u, std::min<std::uint64_t>(
                                read_env_u64_relaxed("BF_HAPLOBUBBLE_GBZ_PAIR_ROUND_ROBIN_QUANTUM",
                                                     16u),
                                static_cast<std::uint64_t>(std::numeric_limits<unsigned>::max()))));
                const char *pair_cohort_ranges_env =
                    std::getenv("BF_HAPLOBUBBLE_GBZ_PAIR_COHORT_RANGES");
                const bool use_pair_cohort_ranges =
                    pair_cohort_ranges_env != nullptr &&
                    !(pair_cohort_ranges_env[0] == '0' && pair_cohort_ranges_env[1] == '\0');
                std::uint64_t logical_units_scanned = 0u;
                std::uint64_t allo_terminal_pairs = 0u;
                std::uint64_t iso_final_pairs = 0u;
                std::uint64_t unknown_final_pairs = 0u;
                constexpr std::uint32_t kNoPairUnaryTerminal =
                    std::numeric_limits<std::uint32_t>::max();
                const std::uint64_t pair_unary_lf_max_sigma =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_PAIR_UNARY_LF_MAX_SIGMA", 0ull);
                const gbwt::size_type pair_unary_lf_sigma = index.sigma();
                const bool pair_unary_lf_enabled =
                    pair_unary_lf_max_sigma != 0u &&
                    static_cast<std::uint64_t>(pair_unary_lf_sigma) <= pair_unary_lf_max_sigma &&
                    static_cast<std::uint64_t>(pair_unary_lf_sigma) <
                        static_cast<std::uint64_t>(kNoPairUnaryTerminal);
                std::vector<std::uint32_t> pair_unary_lf_terminal;
                std::vector<std::uint32_t> pair_unary_lf_distance;
                std::vector<std::int64_t> pair_unary_lf_delta;
                std::vector<std::uint8_t> pair_unary_lf_state;
                if (pair_unary_lf_enabled)
                {
                    const std::size_t table_size = static_cast<std::size_t>(pair_unary_lf_sigma);
                    pair_unary_lf_terminal.assign(table_size, kNoPairUnaryTerminal);
                    pair_unary_lf_distance.assign(table_size, 0u);
                    pair_unary_lf_delta.assign(table_size, 0);
                    pair_unary_lf_state.assign(table_size, 0u);
                }
                std::vector<std::uint32_t> pair_unary_lf_chain;
                std::vector<std::int64_t> pair_unary_lf_chain_delta;
                pair_unary_lf_chain.reserve(1024u);
                pair_unary_lf_chain_delta.reserve(1024u);
                std::uint64_t pair_unary_lf_hits = 0u;
                std::uint64_t pair_unary_lf_hops = 0u;
                std::uint64_t pair_unary_lf_built = 0u;
                std::uint64_t pair_unary_lf_disabled = 0u;

                std::uint64_t pair_cohort_logical_positions = 0u;
                std::uint64_t pair_cohort_run_fragments = 0u;
                std::uint64_t pair_cohort_record_decodes = 0u;
                std::uint64_t pair_cohort_merges = 0u;
                std::uint64_t pair_cohort_peak_ranges = 0u;

                const auto report_pair_progress = [&]()
                {
                    std::cerr << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_pair_early_stop"
                              << " logical_units=" << logical_units_scanned
                              << " logical_block_words=" << current_logical_block_words
                              << " logical_block_max=" << pair_logical_block_max
                              << " scanned_paths=" << scanned_paths
                              << " scanned_steps=" << scanned_steps
                              << " endpoint_hits=" << endpoint_hits
                              << " unique_unit_endpoints=" << unique_postings
                              << " duplicate_endpoint_hits=" << duplicate_postings
                              << " active_pairs=" << active_pair_count
                              << " allo_terminal_pairs=" << allo_terminal_pairs
                              << " unknown_no_target_pairs=" << no_target_unknown_pairs
                              << " target_jump_hits=" << jump_cache.hits()
                              << " target_jump_builds=" << jump_cache.builds()
                              << " target_jump_hops_reused=" << jump_cache.hops_reused()
                              << " target_jump_singletons=" << jump_cache.singletons()
                              << " pair_unary_lf_enabled=" << (pair_unary_lf_enabled ? 1 : 0)
                              << " pair_unary_lf_sigma="
                              << static_cast<std::uint64_t>(pair_unary_lf_sigma)
                              << " pair_unary_lf_hits=" << pair_unary_lf_hits
                              << " pair_unary_lf_hops=" << pair_unary_lf_hops
                              << " pair_unary_lf_built=" << pair_unary_lf_built
                              << " pair_unary_lf_disabled=" << pair_unary_lf_disabled
                              << " pair_run_lf_index=" << (use_pair_run_lf_index ? 1 : 0)
                              << " pair_run_lf_index_runs=" << pair_run_lf_index_runs
                              << " pair_run_lf_index_queries=" << pair_run_lf_index_queries
                              << " pair_cohort_ranges=" << (use_pair_cohort_ranges ? 1 : 0)
                              << " pair_cohort_logical_positions=" << pair_cohort_logical_positions
                              << " pair_cohort_run_fragments=" << pair_cohort_run_fragments
                              << " pair_cohort_record_decodes=" << pair_cohort_record_decodes
                              << " pair_cohort_merges=" << pair_cohort_merges
                              << " pair_cohort_peak_ranges=" << pair_cohort_peak_ranges << "\n";
                };

                struct ActivePairPath
                {
                    gbwt::size_type path_id = 0u;
                    gbwt::edge_type position = gbwt::invalid_edge();
                    std::uint32_t endpoint_id = std::numeric_limits<std::uint32_t>::max();
                    gbwt::edge_type jump_origin = gbwt::invalid_edge();
                    gbwt::size_type jump_begin = 1u;
                    gbwt::size_type jump_end = 0u;
                    std::uint64_t jump_distance = 0u;
                    std::size_t logical_word = 0u;
                    std::uint64_t logical_bit = 0u;
                    bool active = false;
                    bool jump_building = false;
                };
                const auto reset_pair_jump_builder = [](ActivePairPath &state)
                {
                    state.jump_origin = gbwt::invalid_edge();
                    state.jump_begin = 1u;
                    state.jump_end = 0u;
                    state.jump_distance = 0u;
                    state.jump_building = false;
                };
                const auto endpoint_id_for_pair_position =
                    [&](gbwt::edge_type position, gbwt::size_type path_id)
                {
                    if (position == gbwt::invalid_edge())
                    {
                        gbz_fail("GBZ path contains an invalid LF position in " +
                                 path_label(path_id));
                    }
                    if (position.first == gbwt::ENDMARKER)
                        return no_endpoint32;
                    const gbwt::size_type raw_id = gbwt::Node::id(position.first);
                    if (raw_id == 0u ||
                        raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        gbz_fail("GBZ path contains an invalid node id in " + path_label(path_id));
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                    const std::uint32_t endpoint_id = lookup_endpoint_for_node(node);
                    if (endpoint_id != no_endpoint32 && active_degree[endpoint_id] != 0u)
                    {
                        return endpoint_id;
                    }
                    return no_endpoint32;
                };
                const auto pair_unary_lf_static_target = [&](gbwt::node_type encoded) -> bool
                {
                    if (encoded == gbwt::ENDMARKER || encoded == gbwt::invalid_node())
                    {
                        return false;
                    }
                    const gbwt::size_type raw_id = gbwt::Node::id(encoded);
                    if (raw_id == 0u ||
                        raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        return false;
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                    const std::uint32_t endpoint_id = lookup_endpoint_for_node(node);
                    return endpoint_id != no_endpoint32 && active_degree[endpoint_id] != 0u;
                };
                struct PairUnaryLFSuccessor
                {
                    gbwt::node_type node = gbwt::invalid_node();
                    std::int64_t delta = 0;
                    bool valid = false;
                };
                const auto pair_unary_lf_apply_delta =
                    [](gbwt::size_type offset, std::int64_t delta, gbwt::size_type &out) -> bool
                {
                    if (delta >= 0)
                    {
                        const auto plus = static_cast<std::uint64_t>(delta);
                        if (plus > static_cast<std::uint64_t>(
                                       std::numeric_limits<gbwt::size_type>::max()) ||
                            offset > std::numeric_limits<gbwt::size_type>::max() -
                                         static_cast<gbwt::size_type>(plus))
                        {
                            return false;
                        }
                        out = offset + static_cast<gbwt::size_type>(plus);
                        return true;
                    }
                    const auto minus = static_cast<std::uint64_t>(-(delta + 1)) + 1u;
                    if (minus > static_cast<std::uint64_t>(offset))
                        return false;
                    out = offset - static_cast<gbwt::size_type>(minus);
                    return true;
                };
                const auto pair_unary_lf_successor =
                    [&](gbwt::node_type encoded) -> PairUnaryLFSuccessor
                {
                    if (encoded == gbwt::ENDMARKER || encoded == gbwt::invalid_node() ||
                        !index.contains(encoded))
                    {
                        return {};
                    }
                    const gbwt::size_type size = index.nodeSize(encoded);
                    if (size == 0u)
                        return {};
                    gbwt::CompressedRecord record = index.record(encoded);
                    gbwt::size_type run_end = 0u;
                    const gbwt::edge_type next = record.runLF(0u, run_end);
                    if (next == gbwt::invalid_edge() || next.first == gbwt::ENDMARKER ||
                        next.first == gbwt::invalid_node() || !index.contains(next.first))
                    {
                        return {};
                    }
                    if (run_end != size - 1u || next.first == encoded ||
                        static_cast<std::uint64_t>(next.first) >=
                            static_cast<std::uint64_t>(kNoPairUnaryTerminal) ||
                        static_cast<std::uint64_t>(next.second) >
                            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                    {
                        return {};
                    }
                    gbwt::size_type last_dest = 0u;
                    if (!pair_unary_lf_apply_delta(
                            size - 1u, static_cast<std::int64_t>(next.second), last_dest))
                    {
                        return {};
                    }
                    if (last_dest >= index.nodeSize(next.first))
                    {
                        return {};
                    }
                    return {next.first, static_cast<std::int64_t>(next.second), true};
                };
                const auto pair_unary_lf_store_dead = [&](std::uint32_t node)
                {
                    pair_unary_lf_terminal[node] = kNoPairUnaryTerminal;
                    pair_unary_lf_distance[node] = 0u;
                    pair_unary_lf_delta[node] = 0;
                    pair_unary_lf_state[node] = 2u;
                };
                const auto try_pair_unary_lf_jump =
                    [&](gbwt::edge_type position) -> TargetedJumpResult
                {
                    if (!pair_unary_lf_enabled || position.first == gbwt::ENDMARKER ||
                        position.first == gbwt::invalid_node())
                    {
                        return {};
                    }
                    if (static_cast<std::uint64_t>(position.first) >= pair_unary_lf_state.size())
                    {
                        return {};
                    }
                    const std::uint32_t start = static_cast<std::uint32_t>(position.first);
                    if (pair_unary_lf_state[start] == 2u)
                    {
                        const std::uint32_t distance = pair_unary_lf_distance[start];
                        const std::uint32_t terminal = pair_unary_lf_terminal[start];
                        if (distance == 0u || terminal == kNoPairUnaryTerminal)
                        {
                            return {};
                        }
                        gbwt::size_type terminal_offset = 0u;
                        if (!pair_unary_lf_apply_delta(position.second, pair_unary_lf_delta[start],
                                                       terminal_offset))
                        {
                            return {};
                        }
                        ++pair_unary_lf_hits;
                        pair_unary_lf_hops += distance;
                        return {gbwt::edge_type(static_cast<gbwt::node_type>(terminal),
                                                terminal_offset),
                                distance, true};
                    }

                    pair_unary_lf_chain.clear();
                    pair_unary_lf_chain_delta.clear();
                    gbwt::node_type current = position.first;
                    gbwt::node_type terminal = gbwt::invalid_node();
                    std::uint64_t terminal_distance = 0u;
                    std::int64_t terminal_delta = 0;
                    bool ok = true;
                    while (true)
                    {
                        if (current == gbwt::ENDMARKER || current == gbwt::invalid_node() ||
                            static_cast<std::uint64_t>(current) >= pair_unary_lf_state.size())
                        {
                            ok = false;
                            break;
                        }
                        const std::uint32_t current_index = static_cast<std::uint32_t>(current);
                        if (pair_unary_lf_state[current_index] == 2u)
                        {
                            if (pair_unary_lf_distance[current_index] != 0u &&
                                pair_unary_lf_terminal[current_index] != kNoPairUnaryTerminal)
                            {
                                terminal = static_cast<gbwt::node_type>(
                                    pair_unary_lf_terminal[current_index]);
                                terminal_distance = pair_unary_lf_distance[current_index];
                                terminal_delta = pair_unary_lf_delta[current_index];
                            }
                            else
                            {
                                terminal = current;
                                terminal_distance = 0u;
                                terminal_delta = 0;
                            }
                            break;
                        }
                        if (pair_unary_lf_state[current_index] == 1u)
                        {
                            ok = false;
                            break;
                        }
                        if (pair_unary_lf_static_target(current))
                        {
                            terminal = current;
                            terminal_distance = 0u;
                            terminal_delta = 0;
                            pair_unary_lf_store_dead(current_index);
                            break;
                        }
                        const PairUnaryLFSuccessor next = pair_unary_lf_successor(current);
                        if (!next.valid)
                        {
                            terminal = current;
                            terminal_distance = 0u;
                            terminal_delta = 0;
                            pair_unary_lf_store_dead(current_index);
                            break;
                        }
                        pair_unary_lf_state[current_index] = 1u;
                        pair_unary_lf_chain.push_back(current_index);
                        pair_unary_lf_chain_delta.push_back(next.delta);
                        current = next.node;
                        if (pair_unary_lf_chain.size() > 1000000u)
                        {
                            ok = false;
                            break;
                        }
                    }

                    if (!ok || terminal == gbwt::invalid_node() ||
                        static_cast<std::uint64_t>(terminal) >=
                            static_cast<std::uint64_t>(kNoPairUnaryTerminal))
                    {
                        for (const std::uint32_t node : pair_unary_lf_chain)
                        {
                            pair_unary_lf_store_dead(node);
                        }
                        ++pair_unary_lf_disabled;
                        return {};
                    }

                    std::uint64_t distance = terminal_distance;
                    std::int64_t delta = terminal_delta;
                    for (std::size_t i = pair_unary_lf_chain.size(); i > 0u; --i)
                    {
                        if (distance + 1u >= static_cast<std::uint64_t>(kNoPairUnaryTerminal))
                        {
                            ok = false;
                            break;
                        }
                        const std::int64_t step_delta = pair_unary_lf_chain_delta[i - 1u];
                        if ((step_delta > 0 &&
                             delta > std::numeric_limits<std::int64_t>::max() - step_delta) ||
                            (step_delta < 0 &&
                             delta < std::numeric_limits<std::int64_t>::min() - step_delta))
                        {
                            ok = false;
                            break;
                        }
                        delta += step_delta;
                        ++distance;
                        const std::uint32_t node = pair_unary_lf_chain[i - 1u];
                        pair_unary_lf_terminal[node] = static_cast<std::uint32_t>(terminal);
                        pair_unary_lf_distance[node] = static_cast<std::uint32_t>(distance);
                        pair_unary_lf_delta[node] = delta;
                        pair_unary_lf_state[node] = 2u;
                        ++pair_unary_lf_built;
                    }
                    if (!ok)
                    {
                        for (const std::uint32_t node : pair_unary_lf_chain)
                        {
                            pair_unary_lf_store_dead(node);
                        }
                        ++pair_unary_lf_disabled;
                        return {};
                    }
                    const std::uint32_t cached_distance = pair_unary_lf_distance[start];
                    const std::uint32_t terminal32 = pair_unary_lf_terminal[start];
                    if (cached_distance == 0u || terminal32 == kNoPairUnaryTerminal)
                    {
                        return {};
                    }
                    gbwt::size_type terminal_offset = 0u;
                    if (!pair_unary_lf_apply_delta(position.second, pair_unary_lf_delta[start],
                                                   terminal_offset))
                    {
                        return {};
                    }
                    ++pair_unary_lf_hits;
                    pair_unary_lf_hops += cached_distance;
                    return {
                        gbwt::edge_type(static_cast<gbwt::node_type>(terminal32), terminal_offset),
                        cached_distance, true};
                };
                const auto note_pair_steps = [&](std::uint64_t count)
                {
                    if (count > std::numeric_limits<std::uint64_t>::max() - scanned_steps)
                    {
                        throw std::overflow_error(
                            "haplobubble GBZ pair early-stop step counter overflow");
                    }
                    scanned_steps += count;
                    if (debug_timing)
                    {
                        while (scanned_steps >= progress_next_steps)
                        {
                            report_pair_progress();
                            progress_next_steps += 100000000ull;
                        }
                    }
                };
                const auto finish_pair_path = [&](ActivePairPath &state)
                {
                    state.active = false;
                    reset_pair_jump_builder(state);
                    ++scanned_paths;
                };
                const auto update_pair_jump_builder =
                    [&](ActivePairPath &state, gbwt::edge_type current, const TargetedLFStep &step,
                        std::uint32_t next_endpoint_id)
                {
                    if (step.result == gbwt::invalid_edge())
                    {
                        gbz_fail("GBZ LF returned an invalid edge in " + path_label(state.path_id));
                    }
                    if (step.run.first > current.second || current.second > step.run.second)
                    {
                        reset_pair_jump_builder(state);
                        return;
                    }
                    if (!state.jump_building)
                    {
                        state.jump_origin = current;
                        state.jump_begin = step.run.first;
                        state.jump_end = step.run.second;
                        state.jump_distance = 1u;
                        state.jump_building = true;
                    }
                    else
                    {
                        const gbwt::size_type origin_offset = state.jump_origin.second;
                        const gbwt::size_type left_margin = current.second - step.run.first;
                        const gbwt::size_type right_margin = step.run.second - current.second;
                        const gbwt::size_type allowed_begin =
                            (left_margin > origin_offset ? 0u : origin_offset - left_margin);
                        const gbwt::size_type max_offset =
                            std::numeric_limits<gbwt::size_type>::max();
                        const gbwt::size_type allowed_end =
                            (origin_offset > max_offset - right_margin
                                 ? max_offset
                                 : origin_offset + right_margin);
                        state.jump_begin = std::max(state.jump_begin, allowed_begin);
                        state.jump_end = std::min(state.jump_end, allowed_end);
                        if (state.jump_begin > state.jump_end)
                        {
                            reset_pair_jump_builder(state);
                            return;
                        }
                        if (state.jump_distance == std::numeric_limits<std::uint64_t>::max())
                        {
                            throw std::overflow_error(
                                "haplobubble GBZ target-jump distance overflow");
                        }
                        ++state.jump_distance;
                    }
                    if (step.result.first == gbwt::ENDMARKER || next_endpoint_id != no_endpoint32)
                    {
                        if (state.jump_begin <= state.jump_origin.second &&
                            state.jump_origin.second <= state.jump_end)
                        {
                            gbwt::edge_type terminal_at_begin = step.result;
                            if (terminal_at_begin.first != gbwt::ENDMARKER)
                            {
                                const gbwt::size_type delta =
                                    state.jump_origin.second - state.jump_begin;
                                if (delta <= terminal_at_begin.second)
                                {
                                    terminal_at_begin.second -=
                                        static_cast<decltype(terminal_at_begin.second)>(delta);
                                    jump_cache.maybe_install_target_jump(
                                        state.jump_origin, state.jump_begin, state.jump_end,
                                        terminal_at_begin, state.jump_distance);
                                }
                            }
                            else
                            {
                                terminal_at_begin.second = 0u;
                                jump_cache.maybe_install_target_jump(
                                    state.jump_origin, state.jump_begin, state.jump_end,
                                    terminal_at_begin, state.jump_distance);
                            }
                        }
                        reset_pair_jump_builder(state);
                    }
                };
                struct PairCohortRange
                {
                    // Labels keep GBWT offset order. Several fragments can share one haplotype label
                    gbwt::node_type node = gbwt::invalid_node();
                    gbwt::size_type first = 0u;
                    gbwt::size_type last = 0u;
                    std::size_t logical_word = 0u;
                    std::uint64_t logical_mask = 0u;
                    std::uint8_t width = 0u;
                    std::array<std::uint8_t, 64> labels{};
                };

                struct PairBatchLFEntry
                {
                    std::size_t state_index = 0u;
                    gbwt::node_type node = gbwt::invalid_node();
                    gbwt::size_type offset = 0u;
                };
                struct PairCohortLFEntry
                {
                    std::size_t state_index = 0u;
                    std::uint8_t label_offset = 0u;
                    gbwt::size_type offset = 0u;
                };
                std::vector<PairBatchLFEntry> pair_batch_entries;
                std::vector<gbwt::size_type> pair_batch_offsets;
                std::vector<gbwt::edge_type> pair_batch_results;
                std::vector<gbwt::range_type> pair_batch_runs;
                std::vector<PairCohortLFEntry> pair_cohort_lf_entries;
                std::vector<gbwt::size_type> pair_cohort_lf_offsets;
                std::vector<gbwt::edge_type> pair_cohort_lf_results;
                std::vector<gbwt::range_type> pair_cohort_lf_runs;
                constexpr std::size_t kPairBatchInitialReserve = 64u;
                pair_batch_entries.reserve(kPairBatchInitialReserve);
                pair_batch_offsets.reserve(kPairBatchInitialReserve);
                pair_batch_results.reserve(kPairBatchInitialReserve);
                pair_batch_runs.reserve(kPairBatchInitialReserve);
                pair_cohort_lf_entries.reserve(kPairBatchInitialReserve);
                pair_cohort_lf_offsets.reserve(kPairBatchInitialReserve);
                pair_cohort_lf_results.reserve(kPairBatchInitialReserve);
                pair_cohort_lf_runs.reserve(kPairBatchInitialReserve);

                const auto note_pair_endpoint_visit = [&](ActivePairPath &state)
                {
                    const std::uint32_t endpoint_id = state.endpoint_id;
                    if (endpoint_id == no_endpoint32)
                        return;
                    ++endpoint_hits;
                    std::uint64_t &mask =
                        endpoint_block_mask[static_cast<std::size_t>(endpoint_id) *
                                                endpoint_block_stride_words +
                                            state.logical_word];
                    if (single_word_logical_blocks)
                    {
                        if (mask == 0u)
                        {
                            unit_touched.push_back(endpoint_id);
                        }
                    }
                    else if (endpoint_block_stamp[endpoint_id] != current_endpoint_block_stamp)
                    {
                        endpoint_block_stamp[endpoint_id] = current_endpoint_block_stamp;
                        unit_touched.push_back(endpoint_id);
                    }
                    if ((mask & state.logical_bit) == 0u)
                    {
                        mask |= state.logical_bit;
                        ++unique_postings;
                    }
                    else
                    {
                        ++duplicate_postings;
                    }
                };

                const auto apply_pair_lf_step = [&](ActivePairPath &state,
                                                    const gbwt::edge_type current,
                                                    const TargetedLFStep &step)
                {
                    const std::uint32_t next_endpoint_id =
                        endpoint_id_for_pair_position(step.result, state.path_id);
                    update_pair_jump_builder(state, current, step, next_endpoint_id);
                    note_pair_steps(1u);
                    state.position = step.result;
                    state.endpoint_id = next_endpoint_id;
                    if (state.position.first == gbwt::ENDMARKER)
                    {
                        finish_pair_path(state);
                    }
                };

                const auto scan_pair_wavefront_step =
                    [&](std::vector<ActivePairPath> &active_paths, std::size_t &active_count)
                {
                    pair_batch_entries.clear();
                    for (std::size_t state_index = 0u; state_index < active_paths.size();
                         ++state_index)
                    {
                        ActivePairPath &state = active_paths[state_index];
                        if (!state.active)
                            continue;
                        note_pair_endpoint_visit(state);
                        if (state.endpoint_id == no_endpoint32)
                        {
                            const TargetedJumpResult unary_jump =
                                try_pair_unary_lf_jump(state.position);
                            if (unary_jump.hit)
                            {
                                reset_pair_jump_builder(state);
                                note_pair_steps(unary_jump.distance);
                                state.position = unary_jump.terminal;
                                state.endpoint_id =
                                    endpoint_id_for_pair_position(state.position, state.path_id);
                                continue;
                            }
                        }
                        const TargetedJumpResult jump = jump_cache.try_target_jump(state.position);
                        if (jump.hit)
                        {
                            reset_pair_jump_builder(state);
                            note_pair_steps(jump.distance);
                            state.position = jump.terminal;
                            if (state.position.first == gbwt::ENDMARKER)
                            {
                                finish_pair_path(state);
                                --active_count;
                            }
                            else
                            {
                                state.endpoint_id =
                                    endpoint_id_for_pair_position(state.position, state.path_id);
                            }
                            continue;
                        }
                        if (state.position.first == gbwt::ENDMARKER)
                        {
                            finish_pair_path(state);
                            --active_count;
                            continue;
                        }
                        pair_batch_entries.push_back(PairBatchLFEntry{
                            state_index, state.position.first, state.position.second});
                    }
                    if (pair_batch_entries.empty())
                        return;
                    std::sort(pair_batch_entries.begin(), pair_batch_entries.end(),
                              [](const PairBatchLFEntry &left, const PairBatchLFEntry &right)
                              {
                                  if (left.node != right.node)
                                      return left.node < right.node;
                                  if (left.offset != right.offset)
                                      return left.offset < right.offset;
                                  return left.state_index < right.state_index;
                              });
                    std::size_t begin = 0u;
                    while (begin < pair_batch_entries.size())
                    {
                        std::size_t end = begin + 1u;
                        const gbwt::node_type node = pair_batch_entries[begin].node;
                        while (end < pair_batch_entries.size() &&
                               pair_batch_entries[end].node == node)
                        {
                            ++end;
                        }
                        if (end - begin == 1u)
                        {
                            ActivePairPath &state =
                                active_paths[pair_batch_entries[begin].state_index];
                            if (state.active)
                            {
                                const gbwt::edge_type current = state.position;
                                const TargetedLFStep step = lf_cache.advance_with_run(current);
                                apply_pair_lf_step(state, current, step);
                                if (!state.active)
                                    --active_count;
                            }
                        }
                        else
                        {
                            pair_batch_offsets.clear();
                            pair_batch_offsets.reserve(end - begin);
                            for (std::size_t i = begin; i < end; ++i)
                            {
                                pair_batch_offsets.push_back(pair_batch_entries[i].offset);
                            }
                            gbwt::CompressedRecord decoded = index.record(node);
                            lf_sorted(decoded, pair_batch_offsets, pair_batch_results,
                                      pair_batch_runs);
                            for (std::size_t i = begin; i < end; ++i)
                            {
                                const std::size_t local = i - begin;
                                ActivePairPath &state =
                                    active_paths[pair_batch_entries[i].state_index];
                                if (!state.active)
                                    continue;
                                const gbwt::edge_type current = state.position;
                                TargetedLFStep step;
                                step.result = pair_batch_results[local];
                                step.run = pair_batch_runs[local];
                                step.derived_from_window = false;
                                apply_pair_lf_step(state, current, step);
                                if (!state.active)
                                    --active_count;
                            }
                        }
                        begin = end;
                    }
                };
                const auto initialize_pair_path = [&](gbwt::size_type path_id,
                                                      std::size_t logical_word,
                                                      std::uint64_t logical_bit)
                {
                    const gbwt::size_type forward = gbwt::Path::encode(path_id, false);
                    gbwt::edge_type position = index.start(forward);
                    if (position == gbwt::invalid_edge() || !index.contains(position) ||
                        position.first == gbwt::ENDMARKER)
                    {
                        gbz_fail("GBZ contains an empty forward path " + path_label(path_id));
                    }
                    ActivePairPath state;
                    state.path_id = path_id;
                    state.logical_word = logical_word;
                    state.logical_bit = logical_bit;
                    state.position = position;
                    state.endpoint_id = endpoint_id_for_pair_position(position, path_id);
                    state.active = true;
                    return state;
                };

                const auto initialize_pair_cohort_path =
                    [&](gbwt::size_type path_id, std::size_t logical_offset)
                {
                    const gbwt::size_type forward = gbwt::Path::encode(path_id, false);
                    const gbwt::edge_type position = index.start(forward);
                    if (position == gbwt::invalid_edge() || !index.contains(position) ||
                        position.first == gbwt::ENDMARKER)
                    {
                        gbz_fail("GBZ contains an empty forward path " + path_label(path_id));
                    }
                    PairCohortRange state;
                    state.node = position.first;
                    state.first = position.second;
                    state.last = position.second;
                    state.logical_word = logical_offset >> 6u;
                    if (state.logical_word >= current_logical_block_words)
                    {
                        throw std::logic_error(
                            "haplobubble pair cohort logical word exceeds block width");
                    }
                    state.width = 1u;
                    const std::uint8_t logical_bit_index =
                        static_cast<std::uint8_t>(logical_offset & 63u);
                    state.labels[0] = logical_bit_index;
                    state.logical_mask = 1ull << static_cast<unsigned>(logical_bit_index);
                    return state;
                };

                const auto append_pair_cohort_range =
                    [&](std::vector<PairCohortRange> &ranges, gbwt::node_type node,
                        gbwt::size_type first, gbwt::size_type last, std::size_t logical_word,
                        const std::array<std::uint8_t, 64> &labels, std::size_t label_begin)
                {
                    if (last < first)
                        return;
                    const std::uint64_t len64 = static_cast<std::uint64_t>(last - first) + 1u;
                    if (len64 == 0u || len64 > 64u || label_begin + len64 > 64u)
                    {
                        throw std::logic_error("haplobubble pair cohort range has invalid width");
                    }
                    if (logical_word >= current_logical_block_words)
                    {
                        throw std::logic_error(
                            "haplobubble pair cohort range logical word exceeds block width");
                    }
                    PairCohortRange out;
                    out.node = node;
                    out.first = first;
                    out.last = last;
                    out.logical_word = logical_word;
                    out.width = static_cast<std::uint8_t>(len64);
                    for (std::size_t i = 0u; i < static_cast<std::size_t>(out.width); ++i)
                    {
                        const std::uint8_t label = labels[label_begin + i];
                        if (label >= 64u)
                        {
                            throw std::logic_error(
                                "haplobubble pair cohort label exceeds one word");
                        }
                        const std::uint64_t bit = 1ull << label;
                        out.labels[i] = label;
                        out.logical_mask |= bit;
                    }
                    ranges.push_back(out);
                };

                const auto append_pair_cohort_single =
                    [&](std::vector<PairCohortRange> &ranges, gbwt::node_type node,
                        gbwt::size_type offset, std::size_t logical_word, std::uint8_t label)
                {
                    if (logical_word >= current_logical_block_words)
                    {
                        throw std::logic_error(
                            "haplobubble pair cohort single logical word exceeds block width");
                    }
                    if (label >= 64u)
                    {
                        throw std::logic_error(
                            "haplobubble pair cohort single label exceeds one word");
                    }
                    PairCohortRange out;
                    out.node = node;
                    out.first = offset;
                    out.last = offset;
                    out.logical_word = logical_word;
                    out.width = 1u;
                    out.labels[0] = label;
                    out.logical_mask = 1ull << label;
                    ranges.push_back(out);
                };

                const auto note_pair_cohort_endpoint_visit = [&](const PairCohortRange &state)
                {
                    if (state.node == gbwt::ENDMARKER || state.node == gbwt::invalid_node() ||
                        state.width == 0u)
                    {
                        return;
                    }
                    const gbwt::size_type raw_id = gbwt::Node::id(state.node);
                    if (raw_id == 0u ||
                        raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        gbz_fail("GBZ cohort path contains an invalid node id");
                    }
                    const std::uint32_t endpoint_id =
                        lookup_endpoint_for_node(static_cast<handlegraph::nid_t>(raw_id));
                    if (endpoint_id == no_endpoint32 || active_degree[endpoint_id] == 0u)
                    {
                        return;
                    }
                    endpoint_hits += state.width;
                    if (state.logical_word >= current_logical_block_words)
                    {
                        throw std::logic_error(
                            "haplobubble pair cohort endpoint logical word exceeds block width");
                    }
                    std::uint64_t &mask =
                        endpoint_block_mask[static_cast<std::size_t>(endpoint_id) *
                                                endpoint_block_stride_words +
                                            state.logical_word];
                    if (single_word_logical_blocks)
                    {
                        if (mask == 0u)
                        {
                            unit_touched.push_back(endpoint_id);
                        }
                    }
                    else if (endpoint_block_stamp[endpoint_id] != current_endpoint_block_stamp)
                    {
                        endpoint_block_stamp[endpoint_id] = current_endpoint_block_stamp;
                        unit_touched.push_back(endpoint_id);
                    }
                    const std::uint64_t added = state.logical_mask & ~mask;
                    unique_postings += static_cast<std::uint64_t>(__builtin_popcountll(added));
                    duplicate_postings += static_cast<std::uint64_t>(state.width) -
                                          static_cast<std::uint64_t>(__builtin_popcountll(added));
                    mask |= state.logical_mask;
                };

                const auto merge_pair_cohort_ranges = [&](std::vector<PairCohortRange> &ranges)
                {
                    if (ranges.size() < 2u)
                        return;
                    std::sort(ranges.begin(), ranges.end(),
                              [](const PairCohortRange &left, const PairCohortRange &right)
                              {
                                  if (left.node != right.node)
                                      return left.node < right.node;
                                  if (left.first != right.first)
                                      return left.first < right.first;
                                  if (left.last != right.last)
                                      return left.last < right.last;
                                  return left.logical_word < right.logical_word;
                              });
                    std::size_t out = 0u;
                    for (std::size_t i = 0u; i < ranges.size(); ++i)
                    {
                        if (ranges[i].width == 0u)
                            continue;
                        if (out != 0u)
                        {
                            PairCohortRange &prev = ranges[out - 1u];
                            const bool adjacent =
                                prev.node == ranges[i].node &&
                                prev.logical_word == ranges[i].logical_word &&
                                prev.last != std::numeric_limits<gbwt::size_type>::max() &&
                                prev.last + 1u == ranges[i].first;
                            const std::uint16_t merged_width =
                                static_cast<std::uint16_t>(prev.width) +
                                static_cast<std::uint16_t>(ranges[i].width);
                            if (adjacent && merged_width <= 64u)
                            {
                                for (std::size_t j = 0u; j < ranges[i].width; ++j)
                                {
                                    prev.labels[static_cast<std::size_t>(prev.width) + j] =
                                        ranges[i].labels[j];
                                }
                                prev.width = static_cast<std::uint8_t>(merged_width);
                                prev.last = ranges[i].last;
                                prev.logical_mask |= ranges[i].logical_mask;
                                ++pair_cohort_merges;
                                continue;
                            }
                        }
                        if (out != i)
                            ranges[out] = ranges[i];
                        ++out;
                    }
                    ranges.resize(out);
                };

                const auto scan_pair_cohort_group = [&](std::vector<PairCohortRange> &current)
                {
                    if (current.empty())
                        return;
                    std::vector<PairCohortRange> next;
                    next.reserve(current.size());
                    merge_pair_cohort_ranges(current);
                    while (!current.empty())
                    {
                        pair_cohort_peak_ranges = std::max<std::uint64_t>(
                            pair_cohort_peak_ranges, static_cast<std::uint64_t>(current.size()));
                        next.clear();
                        std::size_t begin = 0u;
                        while (begin < current.size())
                        {
                            const gbwt::node_type node = current[begin].node;
                            std::size_t end = begin + 1u;
                            while (end < current.size() && current[end].node == node)
                            {
                                ++end;
                            }
                            if (node == gbwt::ENDMARKER)
                            {
                                for (std::size_t i = begin; i < end; ++i)
                                {
                                    scanned_paths += current[i].width;
                                }
                                begin = end;
                                continue;
                            }
                            if (node == gbwt::invalid_node() || !index.contains(node))
                            {
                                gbz_fail("GBZ cohort path contains an invalid LF node");
                            }
                            if (end == begin + 1u && current[begin].width == 1u)
                            {
                                const PairCohortRange &state = current[begin];
                                if (state.last != state.first)
                                {
                                    throw std::logic_error(
                                        "haplobubble pair cohort singleton has non-singleton range");
                                }
                                note_pair_cohort_endpoint_visit(state);
                                const TargetedLFStep step =
                                    lf_cache.advance_with_run(gbwt::edge_type(node, state.first));
                                const gbwt::edge_type dest = step.result;
                                if (dest == gbwt::invalid_edge())
                                {
                                    gbz_fail("GBZ cohort LF returned an invalid edge");
                                }
                                note_pair_steps(1u);
                                ++pair_cohort_logical_positions;
                                ++pair_cohort_run_fragments;
                                if (dest.first == gbwt::ENDMARKER)
                                {
                                    ++scanned_paths;
                                }
                                else
                                {
                                    append_pair_cohort_single(next, dest.first, dest.second,
                                                              state.logical_word, state.labels[0]);
                                }
                                begin = end;
                                continue;
                            }
                            gbwt::CompressedRecord record;
                            if (!use_pair_run_lf_index)
                            {
                                record = index.record(node);
                                ++pair_cohort_record_decodes;
                            }
                            for (std::size_t i = begin; i < end; ++i)
                            {
                                const PairCohortRange &state = current[i];
                                if (state.width == 0u || state.last < state.first)
                                {
                                    throw std::logic_error(
                                        "haplobubble pair cohort invalid active range");
                                }
                                note_pair_cohort_endpoint_visit(state);
                                gbwt::size_type segment_first = state.first;
                                std::size_t label_begin = 0u;
                                while (segment_first <= state.last)
                                {
                                    gbwt::edge_type dest = gbwt::invalid_edge();
                                    gbwt::range_type source_run(0u, 0u);
                                    if (use_pair_run_lf_index)
                                    {
                                        if (!pair_run_lf_index_advance(
                                                gbwt::edge_type(node, segment_first), dest,
                                                source_run))
                                        {
                                            gbz_fail("haplobubble pair run LF index lookup failed");
                                        }
                                    }
                                    else
                                    {
                                        gbwt::size_type source_run_end = 0u;
                                        dest = record.runLF(segment_first, source_run_end);
                                        source_run =
                                            gbwt::range_type(segment_first, source_run_end);
                                    }
                                    if (dest == gbwt::invalid_edge())
                                    {
                                        gbz_fail("GBZ cohort LF returned an invalid edge");
                                    }
                                    if (source_run.first > source_run.second ||
                                        segment_first < source_run.first ||
                                        segment_first > source_run.second)
                                    {
                                        throw std::logic_error(
                                            "haplobubble pair cohort LF run misses state range");
                                    }
                                    const gbwt::size_type segment_last =
                                        std::min(state.last, source_run.second);
                                    if (segment_first > segment_last)
                                    {
                                        throw std::logic_error(
                                            "haplobubble pair cohort LF run is empty");
                                    }
                                    if (label_begin >= static_cast<std::size_t>(state.width))
                                    {
                                        throw std::logic_error(
                                            "haplobubble pair cohort LF label cursor overflow");
                                    }
                                    const std::uint64_t len64 =
                                        static_cast<std::uint64_t>(segment_last - segment_first) +
                                        1u;
                                    const std::size_t len = static_cast<std::size_t>(len64);
                                    if (len64 == 0u || len64 > 64u ||
                                        len > static_cast<std::size_t>(state.width) - label_begin)
                                    {
                                        throw std::logic_error(
                                            "haplobubble pair cohort LF run fragment has invalid width");
                                    }
                                    note_pair_steps(len64);
                                    if (len64 > std::numeric_limits<std::uint64_t>::max() -
                                                    pair_cohort_logical_positions)
                                    {
                                        throw std::overflow_error(
                                            "haplobubble pair cohort logical position counter overflow");
                                    }
                                    pair_cohort_logical_positions += len64;
                                    ++pair_cohort_run_fragments;
                                    if (dest.first == gbwt::ENDMARKER)
                                    {
                                        if (len64 > std::numeric_limits<std::uint64_t>::max() -
                                                        scanned_paths)
                                        {
                                            throw std::overflow_error(
                                                "haplobubble pair cohort scanned path counter overflow");
                                        }
                                        scanned_paths += len64;
                                    }
                                    else
                                    {
                                        const gbwt::size_type dest_delta =
                                            static_cast<gbwt::size_type>(len - 1u);
                                        if (dest.second >
                                            std::numeric_limits<gbwt::size_type>::max() -
                                                dest_delta)
                                        {
                                            throw std::overflow_error(
                                                "haplobubble pair cohort LF destination range overflow");
                                        }
                                        const gbwt::size_type dest_last = dest.second + dest_delta;
                                        if (len == 1u)
                                        {
                                            append_pair_cohort_single(next, dest.first, dest.second,
                                                                      state.logical_word,
                                                                      state.labels[label_begin]);
                                        }
                                        else
                                        {
                                            append_pair_cohort_range(next, dest.first, dest.second,
                                                                     dest_last, state.logical_word,
                                                                     state.labels, label_begin);
                                        }
                                    }
                                    if (segment_last == state.last)
                                        break;
                                    if (segment_last == std::numeric_limits<gbwt::size_type>::max())
                                    {
                                        throw std::overflow_error(
                                            "haplobubble pair cohort LF source range overflow");
                                    }
                                    segment_first = segment_last + 1u;
                                    label_begin += len;
                                }
                            }
                            begin = end;
                        }
                        current.swap(next);
                        merge_pair_cohort_ranges(current);
                    }
                };

                const auto pair_needs_first_endpoint = [](std::uint8_t flags) -> bool
                {
                    if ((flags & PairActive) == 0u)
                        return false;
                    if ((flags & PairDifferent) == 0u)
                        return true;
                    return (flags & PairSeenFirst) == 0u;
                };
                const auto pair_needs_second_endpoint = [](std::uint8_t flags) -> bool
                {
                    if ((flags & PairActive) == 0u)
                        return false;
                    if ((flags & PairDifferent) == 0u)
                        return true;
                    return (flags & PairSeenSecond) == 0u;
                };
                const auto decrement_endpoint_need = [&](std::uint32_t endpoint_id)
                {
                    if (endpoint_id >= active_degree.size() || active_degree[endpoint_id] == 0u)
                    {
                        throw std::logic_error(
                            "haplobubble pair early-stop endpoint need underflow");
                    }
                    --active_degree[endpoint_id];
                };
                const auto apply_pair_need_transition =
                    [&](std::size_t pair_index, std::uint8_t before_flags, std::uint8_t after_flags)
                {
                    const bool before_first = pair_needs_first_endpoint(before_flags);
                    const bool after_first = pair_needs_first_endpoint(after_flags);
                    const bool before_second = pair_needs_second_endpoint(before_flags);
                    const bool after_second = pair_needs_second_endpoint(after_flags);
                    if (!before_first && after_first)
                    {
                        throw std::logic_error(
                            "haplobubble pair early-stop first endpoint need is non-monotone");
                    }
                    if (!before_second && after_second)
                    {
                        throw std::logic_error(
                            "haplobubble pair early-stop second endpoint need is non-monotone");
                    }
                    if (before_first && !after_first)
                    {
                        decrement_endpoint_need(pair_first[pair_index]);
                    }
                    if (before_second && !after_second)
                    {
                        decrement_endpoint_need(pair_second[pair_index]);
                    }
                };
                const auto mark_allo_pair = [&](std::size_t pair_index, std::uint8_t before_flags,
                                                std::uint8_t updated_flags)
                {
                    if ((before_flags & PairActive) == 0u)
                        return;
                    const std::uint8_t final_flags = static_cast<std::uint8_t>(
                        (updated_flags & ~PairActive) | PairDifferent | PairConsidered);
                    pair_flags[pair_index] = final_flags;
                    result.explicit_pair_strengths[pair_index] = StrengthClass::Allo;
                    --active_pair_count;
                    ++allo_terminal_pairs;
                    apply_pair_need_transition(pair_index, before_flags, final_flags);
                };
                const auto commit_logical_block = [&]()
                {
                    if (unit_touched.empty())
                        return;
                    if (++current_pair_visit_stamp == 0u)
                    {
                        std::fill(pair_visit_stamp.begin(), pair_visit_stamp.end(), 0u);
                        current_pair_visit_stamp = 1u;
                    }
                    touched_pairs.clear();
                    for (const std::uint32_t endpoint_id : unit_touched)
                    {
                        const std::uint64_t begin = incidence_offsets[endpoint_id];
                        const std::uint64_t end = incidence_offsets[endpoint_id + 1u];
                        for (std::uint64_t offset = begin; offset < end; ++offset)
                        {
                            const std::uint32_t pair_index =
                                incident_pairs[static_cast<std::size_t>(offset)];
                            if (pair_visit_stamp[pair_index] == current_pair_visit_stamp)
                                continue;
                            pair_visit_stamp[pair_index] = current_pair_visit_stamp;
                            touched_pairs.push_back(pair_index);
                        }
                    }
                    for (const std::uint32_t pair_index32 : touched_pairs)
                    {
                        const std::size_t pair_index = pair_index32;
                        const std::uint8_t before_flags = pair_flags[pair_index];
                        if ((before_flags & PairActive) == 0u)
                            continue;
                        std::uint8_t flags = before_flags;
                        const std::uint32_t first = pair_first[pair_index];
                        const std::uint32_t second = pair_second[pair_index];
                        const std::size_t first_base =
                            static_cast<std::size_t>(first) * endpoint_block_stride_words;
                        const std::size_t second_base =
                            static_cast<std::size_t>(second) * endpoint_block_stride_words;
                        bool first_seen = false;
                        bool second_seen = false;
                        bool different = false;
                        if (current_logical_block_words == 1u)
                        {
                            const std::uint64_t first_mask = endpoint_block_mask[first_base];
                            const std::uint64_t second_mask = endpoint_block_mask[second_base];
                            first_seen = first_mask != 0u;
                            second_seen = second_mask != 0u;
                            different = (first_mask ^ second_mask) != 0u;
                        }
                        else
                        {
                            for (std::size_t word = 0u; word < current_logical_block_words; ++word)
                            {
                                const std::uint64_t first_mask =
                                    endpoint_block_mask[first_base + word];
                                const std::uint64_t second_mask =
                                    endpoint_block_mask[second_base + word];
                                first_seen = first_seen || first_mask != 0u;
                                second_seen = second_seen || second_mask != 0u;
                                different = different || ((first_mask ^ second_mask) != 0u);
                            }
                        }
                        if (first_seen)
                        {
                            flags = static_cast<std::uint8_t>(flags | PairSeenFirst);
                        }
                        if (second_seen)
                        {
                            flags = static_cast<std::uint8_t>(flags | PairSeenSecond);
                        }
                        if (different)
                        {
                            flags = static_cast<std::uint8_t>(flags | PairDifferent);
                        }
                        if ((flags & PairDifferent) != 0u &&
                            (flags & (PairSeenFirst | PairSeenSecond)) ==
                                (PairSeenFirst | PairSeenSecond))
                        {
                            mark_allo_pair(pair_index, before_flags, flags);
                        }
                        else
                        {
                            pair_flags[pair_index] = flags;
                            apply_pair_need_transition(pair_index, before_flags, flags);
                        }
                    }
                    for (const std::uint32_t endpoint_id : unit_touched)
                    {
                        const std::size_t base =
                            static_cast<std::size_t>(endpoint_id) * endpoint_block_stride_words;
                        std::fill(endpoint_block_mask.begin() + base,
                                  endpoint_block_mask.begin() + base + current_logical_block_words,
                                  0u);
                    }
                    unit_touched.clear();
                    touched_pairs.clear();
                };

                if (logical_path_count >
                    static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                {
                    gbz_fail("haplobubble logical haplotype count exceeds addressable memory");
                }
                const std::size_t logical_count_size = static_cast<std::size_t>(logical_path_count);
                const char *pair_logical_block_schedule_env =
                    std::getenv("BF_HAPLOBUBBLE_GBZ_PAIR_LOGICAL_BLOCK_SCHEDULE");
                const bool pair_logical_full_schedule =
                    pair_logical_block_schedule_env != nullptr &&
                    std::strcmp(pair_logical_block_schedule_env, "full") == 0;
                std::size_t logical_block_begin = 0u;
                std::size_t logical_block_size =
                    pair_logical_full_schedule
                        ? std::min<std::size_t>(logical_count_size, pair_logical_block_max)
                        : 1u;
                while (logical_block_begin < logical_count_size && active_pair_count != 0u)
                {
                    const std::size_t logical_block_end =
                        std::min(logical_count_size, logical_block_begin + logical_block_size);
                    const std::size_t block_width = logical_block_end - logical_block_begin;
                    if (block_width == 0u || block_width > pair_logical_block_max)
                    {
                        throw std::logic_error(
                            "haplobubble pair early-stop invalid logical block width");
                    }
                    current_logical_block_words = (block_width + 63u) >> 6u;
                    if (++current_endpoint_block_stamp == 0u)
                    {
                        std::fill(endpoint_block_stamp.begin(), endpoint_block_stamp.end(), 0u);
                        current_endpoint_block_stamp = 1u;
                    }
                    std::vector<ActivePairPath> active_paths;
                    active_paths.reserve(std::min<std::size_t>(block_width, 1024u));
                    std::size_t group_begin = 0u;
                    while (group_begin < path_order.size())
                    {
                        std::size_t group_end = group_begin + 1u;
                        if (use_logical_metadata)
                        {
                            const gbwt::PathName &g0 = index.metadata.path(path_order[group_begin]);
                            while (group_end < path_order.size())
                            {
                                const gbwt::PathName &g1 =
                                    index.metadata.path(path_order[group_end]);
                                if (g1.contig != g0.contig ||
                                    (!use_pair_cohort_ranges && g1.count != g0.count))
                                {
                                    break;
                                }
                                ++group_end;
                            }
                        }

                        active_paths.clear();
                        std::vector<PairCohortRange> cohort_paths;
                        if (use_pair_cohort_ranges)
                        {
                            cohort_paths.reserve(
                                std::min<std::size_t>(block_width, group_end - group_begin));
                        }
                        for (std::size_t i = group_begin; i < group_end; ++i)
                        {
                            const gbwt::size_type path_id = path_order[i];
                            const CompactPathId logical_id = logical_path_for_gbwt_path(path_id);
                            const std::size_t logical_index = static_cast<std::size_t>(logical_id);
                            if (logical_index < logical_block_begin ||
                                logical_index >= logical_block_end)
                            {
                                continue;
                            }
                            const std::size_t logical_offset = logical_index - logical_block_begin;
                            if (use_pair_cohort_ranges)
                            {
                                cohort_paths.push_back(
                                    initialize_pair_cohort_path(path_id, logical_offset));
                            }
                            else
                            {
                                const std::size_t logical_word = logical_offset >> 6u;
                                const std::uint64_t logical_bit =
                                    1ull << static_cast<unsigned>(logical_offset & 63u);
                                active_paths.push_back(
                                    initialize_pair_path(path_id, logical_word, logical_bit));
                            }
                        }

                        if (use_pair_cohort_ranges)
                        {
                            scan_pair_cohort_group(cohort_paths);
                        }
                        else
                        {
                            std::size_t active_count = active_paths.size();
                            while (active_count != 0u)
                            {
                                for (unsigned q = 0u;
                                     q < pair_round_robin_quantum && active_count != 0u; ++q)
                                {
                                    scan_pair_wavefront_step(active_paths, active_count);
                                }
                            }
                        }
                        group_begin = group_end;
                    }
                    logical_units_scanned += static_cast<std::uint64_t>(block_width);
                    commit_logical_block();
                    if (debug_timing &&
                        (((logical_units_scanned % 16u) == 0u) || active_pair_count == 0u ||
                         logical_block_size < pair_logical_block_max))
                    {
                        report_pair_progress();
                    }
                    logical_block_begin = logical_block_end;
                    if (logical_block_begin < logical_count_size)
                    {
                        const std::size_t remaining = logical_count_size - logical_block_begin;
                        std::size_t next_size = logical_block_size;
                        if (pair_logical_full_schedule)
                        {
                            next_size = pair_logical_block_max;
                        }
                        else if (next_size <= pair_logical_block_max / 2u)
                        {
                            next_size *= 2u;
                        }
                        else
                        {
                            next_size = pair_logical_block_max;
                        }
                        next_size = std::max<std::size_t>(
                            1u, std::min<std::size_t>(next_size, pair_logical_block_max));
                        logical_block_size = std::min<std::size_t>(remaining, next_size);
                    }
                }

                if (use_logical_metadata)
                {
                    std::vector<CompactPathId>().swap(gbwt_path_to_logical);
                }
                std::vector<gbwt::size_type>().swap(path_order);

                for (std::size_t pair_index = 0u; pair_index < pair_count; ++pair_index)
                {
                    if ((pair_flags[pair_index] & PairConsidered) == 0u)
                        continue;
                    if ((pair_flags[pair_index] & PairActive) == 0u)
                    {
                        if (result.explicit_pair_strengths[pair_index] == StrengthClass::Allo)
                        {
                            continue;
                        }
                        ++unknown_final_pairs;
                        continue;
                    }
                    const std::uint8_t flags = pair_flags[pair_index];
                    pair_flags[pair_index] = static_cast<std::uint8_t>(flags & ~PairActive);
                    if ((flags & PairDifferent) == 0u &&
                        (flags & (PairSeenFirst | PairSeenSecond)) ==
                            (PairSeenFirst | PairSeenSecond))
                    {
                        result.explicit_pair_strengths[pair_index] = StrengthClass::Iso;
                        ++iso_final_pairs;
                    }
                    else
                    {
                        result.explicit_pair_strengths[pair_index] = StrengthClass::Unknown;
                        ++unknown_final_pairs;
                    }
                }

                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);
                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_pair_early_stop_done"
                              << " considered_pairs=" << considered_pairs
                              << " allobubble=" << allo_terminal_pairs
                              << " isobubble=" << iso_final_pairs
                              << " unknown=" << unknown_final_pairs
                              << " logical_units=" << logical_units_scanned
                              << " logical_block_words=" << current_logical_block_words
                              << " logical_block_max=" << pair_logical_block_max
                              << " scanned_paths=" << scanned_paths
                              << " scanned_steps=" << scanned_steps
                              << " endpoint_hits=" << endpoint_hits
                              << " unique_unit_endpoints=" << unique_postings
                              << " duplicate_endpoint_hits=" << duplicate_postings
                              << " target_jump_hits=" << jump_cache.hits()
                              << " target_jump_builds=" << jump_cache.builds()
                              << " target_jump_hops_reused=" << jump_cache.hops_reused()
                              << " target_jump_singletons=" << jump_cache.singletons()
                              << " pair_unary_lf_enabled=" << (pair_unary_lf_enabled ? 1 : 0)
                              << " pair_unary_lf_sigma="
                              << static_cast<std::uint64_t>(pair_unary_lf_sigma)
                              << " pair_unary_lf_hits=" << pair_unary_lf_hits
                              << " pair_unary_lf_hops=" << pair_unary_lf_hops
                              << " pair_unary_lf_built=" << pair_unary_lf_built
                              << " pair_unary_lf_disabled=" << pair_unary_lf_disabled
                              << " pair_cohort_ranges=" << (use_pair_cohort_ranges ? 1 : 0)
                              << " pair_cohort_logical_positions=" << pair_cohort_logical_positions
                              << " pair_cohort_run_fragments=" << pair_cohort_run_fragments
                              << " pair_cohort_record_decodes=" << pair_cohort_record_decodes
                              << " pair_cohort_merges=" << pair_cohort_merges
                              << " pair_cohort_peak_ranges=" << pair_cohort_peak_ranges << "\n";
                }
                return result;
            }

            LogicalPresenceBitsets endpoint_haplotypes(result.endpoints.size(), logical_path_count);
            std::uint64_t scanned_paths = 0u;
            std::uint64_t scanned_steps = 0u;
            std::uint64_t endpoint_hits = 0u;
            std::uint64_t unique_postings = 0u;
            std::uint64_t duplicate_postings = 0u;
            std::uint64_t progress_next_steps = 100000000ull;

            if (use_batch_da)
            {
                if (index.samples() == 0u)
                {
                    gbz_fail("GBZ batch-DA presence requires DA samples in the loaded GBWT");
                }
                const std::uint64_t max_active =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_BATCH_DA_MAX_ACTIVE", 120000000ull);
                RangeLfPresenceStats batch_stats;
                std::vector<RangeLfRootRef> root_refs;
                root_refs.reserve(static_cast<std::size_t>(target_node_count64));
                std::uint64_t candidate_nodes = 0u;
                std::uint64_t nonempty_nodes = 0u;
                gbwt::size_type max_node_size = 0u;
                const std::uint64_t unique_postings_before = unique_postings;
                const std::uint64_t duplicate_postings_before = duplicate_postings;

                for (std::size_t word_index = 0u; word_index < target_words.size(); ++word_index)
                {
                    const std::uint64_t target_word = target_words[word_index];
                    std::uint64_t remaining_bits = target_word;
                    while (remaining_bits != 0u)
                    {
                        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(remaining_bits));
                        const std::size_t offset = (word_index << 6u) + bit;
                        if (offset >= span)
                        {
                            throw std::logic_error("haplobubble GBZ target word exceeds node span");
                        }
                        const std::uint64_t lower_mask = (1ull << bit) - 1ull;
                        const std::size_t rank =
                            static_cast<std::size_t>(rank_before_word[word_index]) +
                            static_cast<std::size_t>(
                                __builtin_popcountll(target_word & lower_mask));
                        if (rank >= endpoint_by_rank.size())
                        {
                            throw std::logic_error(
                                "haplobubble GBZ batch-DA endpoint rank overflow");
                        }
                        const std::uint32_t endpoint_id = endpoint_by_rank[rank];
                        const handlegraph::nid_t node =
                            static_cast<handlegraph::nid_t>(static_cast<std::uint64_t>(min_node) +
                                                            static_cast<std::uint64_t>(offset));
                        ++candidate_nodes;
                        const gbwt::size_type raw_node = static_cast<gbwt::size_type>(node);
                        const bool single_orientation = index.bidirectional();
                        const int orientation_count = single_orientation ? 1 : 2;
                        for (int orientation_i = 0; orientation_i < orientation_count;
                             ++orientation_i)
                        {
                            const bool reverse = (orientation_i != 0);
                            const gbwt::node_type encoded = gbwt::Node::encode(raw_node, reverse);
                            if (!index.contains(encoded))
                                continue;
                            const gbwt::size_type node_size = index.nodeSize(encoded);
                            if (node_size > max_node_size)
                                max_node_size = node_size;
                            if (node_size != 0u)
                            {
                                ++nonempty_nodes;
                                root_refs.push_back({encoded, endpoint_id});
                            }
                        }
                        if (debug_timing && (candidate_nodes % 1000000u) == 0u)
                        {
                            std::cerr
                                << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_batch_da_prepare"
                                << " candidate_nodes=" << candidate_nodes
                                << " nonempty_roots=" << nonempty_nodes
                                << " pending_roots=" << root_refs.size()
                                << " max_node_size=" << static_cast<std::uint64_t>(max_node_size)
                                << "\n";
                        }
                        remaining_bits &= (remaining_bits - 1u);
                    }
                }
                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);

                locate_batch_da_presence(index, root_refs, sequence_count,
                                         logical_path_for_gbwt_path, endpoint_haplotypes,
                                         batch_stats, max_active, debug_timing, unique_postings,
                                         duplicate_postings);
                std::vector<RangeLfRootRef>().swap(root_refs);

                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_batch_da"
                              << " candidate_nodes=" << candidate_nodes
                              << " nonempty_roots=" << nonempty_nodes
                              << " roots=" << batch_stats.roots
                              << " nonempty_roots_processed=" << batch_stats.nonempty_roots
                              << " waves=" << batch_stats.root_classes
                              << " range_states=" << batch_stats.range_states
                              << " run_fragments=" << batch_stats.run_fragments
                              << " sampled_positions=" << batch_stats.sampled_positions
                              << " sequence_hits=" << batch_stats.sequence_hits
                              << " invalid_sequences=" << batch_stats.invalid_sequences
                              << " unique_postings=" << unique_postings << " new_unique_postings="
                              << (unique_postings - unique_postings_before)
                              << " duplicate_postings=" << duplicate_postings
                              << " new_duplicate_postings="
                              << (duplicate_postings - duplicate_postings_before)
                              << " saturated_roots=" << batch_stats.saturated_roots
                              << " max_active=" << batch_stats.max_pending
                              << " max_node_size=" << static_cast<std::uint64_t>(max_node_size)
                              << "\n";
                }
            }
            else if (use_range_lf)
            {
                if (index.samples() == 0u)
                {
                    gbz_fail("GBZ range-LF presence requires DA samples in the loaded GBWT");
                }
                const std::uint64_t max_pending =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_RANGE_LF_MAX_PENDING", 20000000ull);
                const std::uint64_t max_alias_hops =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_RANGE_LF_ALIAS_HOPS", 4096ull);
                RangeLfPresenceStats range_stats;
                std::vector<RangeLfTask> pending;
                pending.reserve(1024u);
                std::vector<RangeLfRootRef> root_refs;
                root_refs.reserve(static_cast<std::size_t>(target_node_count64));
                std::uint64_t candidate_nodes = 0u;
                std::uint64_t nonempty_nodes = 0u;
                gbwt::size_type max_node_size = 0u;
                const std::uint64_t unique_postings_before = unique_postings;
                const std::uint64_t duplicate_postings_before = duplicate_postings;

                for (std::size_t word_index = 0u; word_index < target_words.size(); ++word_index)
                {
                    const std::uint64_t target_word = target_words[word_index];
                    std::uint64_t remaining_bits = target_word;
                    while (remaining_bits != 0u)
                    {
                        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(remaining_bits));
                        const std::size_t offset = (word_index << 6u) + bit;
                        if (offset >= span)
                        {
                            throw std::logic_error("haplobubble GBZ target word exceeds node span");
                        }
                        const std::uint64_t lower_mask = (1ull << bit) - 1ull;
                        const std::size_t rank =
                            static_cast<std::size_t>(rank_before_word[word_index]) +
                            static_cast<std::size_t>(
                                __builtin_popcountll(target_word & lower_mask));
                        if (rank >= endpoint_by_rank.size())
                        {
                            throw std::logic_error(
                                "haplobubble GBZ range-LF endpoint rank overflow");
                        }
                        const std::uint32_t endpoint_id = endpoint_by_rank[rank];
                        const handlegraph::nid_t node =
                            static_cast<handlegraph::nid_t>(static_cast<std::uint64_t>(min_node) +
                                                            static_cast<std::uint64_t>(offset));
                        ++candidate_nodes;

                        const gbwt::size_type raw_node = static_cast<gbwt::size_type>(node);
                        const gbwt::node_type encoded = gbwt::Node::encode(raw_node, false);
                        if (index.contains(encoded))
                        {
                            const gbwt::size_type node_size = index.nodeSize(encoded);
                            if (node_size > max_node_size)
                                max_node_size = node_size;
                            if (node_size != 0u)
                            {
                                ++nonempty_nodes;
                                std::uint64_t hops = 0u;
                                const gbwt::node_type canonical = canonicalize_full_record_lf_root(
                                    index, encoded, max_alias_hops, hops);
                                range_stats.full_record_alias_hops += hops;
                                root_refs.push_back({canonical, endpoint_id});
                            }
                        }

                        if (debug_timing && (candidate_nodes % 1000000u) == 0u)
                        {
                            std::cerr
                                << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_range_lf_prepare"
                                << " candidate_nodes=" << candidate_nodes
                                << " nonempty_nodes=" << nonempty_nodes
                                << " full_record_alias_hops=" << range_stats.full_record_alias_hops
                                << " pending_roots=" << root_refs.size()
                                << " max_node_size=" << static_cast<std::uint64_t>(max_node_size)
                                << "\n";
                        }
                        remaining_bits &= (remaining_bits - 1u);
                    }
                }
                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);

                std::sort(root_refs.begin(), root_refs.end(),
                          [](const RangeLfRootRef &left, const RangeLfRootRef &right)
                          {
                              if (left.root != right.root)
                                  return left.root < right.root;
                              return left.endpoint_id < right.endpoint_id;
                          });

                for (std::size_t group_begin = 0u; group_begin < root_refs.size();)
                {
                    std::size_t group_end = group_begin + 1u;
                    while (group_end < root_refs.size() &&
                           root_refs[group_end].root == root_refs[group_begin].root)
                    {
                        ++group_end;
                    }
                    const gbwt::node_type canonical = root_refs[group_begin].root;
                    if (!index.contains(canonical))
                    {
                        gbz_fail("GBZ range-LF canonical root is absent from the index");
                    }
                    const gbwt::size_type node_size = index.nodeSize(canonical);
                    LogicalPresenceBitsets root_haplotypes(1u, logical_path_count);
                    locate_range_lf_presence_for_endpoint(
                        index, canonical, node_size, sequence_count, logical_path_for_gbwt_path,
                        root_haplotypes, 0u, pending, range_stats, max_pending);
                    ++range_stats.root_classes;

                    const std::uint64_t root_count = root_haplotypes.count(0u);
                    const std::uint64_t *root_words = root_haplotypes.words(0u);
                    for (std::size_t index_in_group = group_begin; index_in_group < group_end;
                         ++index_in_group)
                    {
                        const std::uint32_t endpoint_id = root_refs[index_in_group].endpoint_id;
                        const std::uint64_t added = endpoint_haplotypes.or_words(
                            endpoint_id, root_words, root_haplotypes.word_count());
                        unique_postings += added;
                        duplicate_postings += root_count - added;
                    }

                    if (debug_timing && (range_stats.root_classes % 1000u) == 0u)
                    {
                        std::cerr << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_range_lf_scan"
                                  << " candidate_nodes=" << candidate_nodes
                                  << " nonempty_nodes=" << nonempty_nodes
                                  << " root_classes=" << range_stats.root_classes
                                  << " range_states=" << range_stats.range_states
                                  << " run_fragments=" << range_stats.run_fragments
                                  << " sampled_positions=" << range_stats.sampled_positions
                                  << " sequence_hits=" << range_stats.sequence_hits
                                  << " unique_postings=" << unique_postings
                                  << " duplicate_postings=" << duplicate_postings
                                  << " saturated_roots=" << range_stats.saturated_roots
                                  << " max_pending=" << range_stats.max_pending
                                  << " full_record_alias_hops="
                                  << range_stats.full_record_alias_hops
                                  << " current_group_size=" << (group_end - group_begin) << "\n";
                    }
                    group_begin = group_end;
                }

                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_range_lf_scan"
                              << " candidate_nodes=" << candidate_nodes
                              << " nonempty_nodes=" << nonempty_nodes
                              << " roots=" << range_stats.roots
                              << " nonempty_roots=" << range_stats.nonempty_roots
                              << " root_classes=" << range_stats.root_classes
                              << " range_states=" << range_stats.range_states
                              << " run_fragments=" << range_stats.run_fragments
                              << " sampled_positions=" << range_stats.sampled_positions
                              << " sequence_hits=" << range_stats.sequence_hits
                              << " invalid_sequences=" << range_stats.invalid_sequences
                              << " unique_postings=" << unique_postings << " new_unique_postings="
                              << (unique_postings - unique_postings_before)
                              << " duplicate_postings=" << duplicate_postings
                              << " new_duplicate_postings="
                              << (duplicate_postings - duplicate_postings_before)
                              << " saturated_roots=" << range_stats.saturated_roots
                              << " max_pending=" << range_stats.max_pending
                              << " full_record_alias_hops=" << range_stats.full_record_alias_hops
                              << " max_node_size=" << static_cast<std::uint64_t>(max_node_size)
                              << "\n";
                }
                std::vector<RangeLfRootRef>().swap(root_refs);
            }
            else if (use_extract_scan)
            {
                const auto lookup_extract_scan_endpoint = [&](std::size_t offset) -> std::uint32_t
                {
                    if (offset >= span)
                        return no_endpoint32;
                    if (!dense_target_endpoint.empty())
                    {
                        return dense_target_endpoint[offset];
                    }
                    const std::size_t word_index = offset >> 6u;
                    const unsigned bit = static_cast<unsigned>(offset & 63u);
                    if (word_index >= target_words.size())
                        return no_endpoint32;
                    const std::uint64_t target_word = target_words[word_index];
                    const std::uint64_t mask = 1ull << bit;
                    if ((target_word & mask) == 0u)
                        return no_endpoint32;
                    const std::uint64_t lower_mask = mask - 1ull;
                    const std::size_t rank =
                        static_cast<std::size_t>(rank_before_word[word_index]) +
                        static_cast<std::size_t>(__builtin_popcountll(target_word & lower_mask));
                    if (rank >= endpoint_by_rank.size())
                    {
                        throw std::logic_error(
                            "haplobubble GBZ extract-scan endpoint rank overflow");
                    }
                    return endpoint_by_rank[rank];
                };

                std::uint64_t extracted_nodes = 0u;
                std::uint64_t target_steps = 0u;
                std::uint64_t saturated_skips = 0u;
                std::uint64_t next_path_report = 512u;
                std::uint64_t unique_postings_before = unique_postings;
                for (const gbwt::size_type path_id : path_order)
                {
                    const CompactPathId logical_id = logical_path_for_gbwt_path(path_id);
                    gbwt::edge_type position = index.start(gbwt::Path::encode(path_id, false));
                    if (position == gbwt::invalid_edge() || !index.contains(position))
                    {
                        gbz_fail("GBZ contains an empty or invalid forward path " +
                                 path_label(path_id));
                    }
                    ++scanned_paths;
                    while (position.first != gbwt::ENDMARKER)
                    {
                        ++scanned_steps;
                        ++extracted_nodes;
                        const gbwt::node_type encoded_node = position.first;
                        const gbwt::size_type raw_id = gbwt::Node::id(encoded_node);
                        if (raw_id != 0u &&
                            raw_id <= static_cast<gbwt::size_type>(
                                          std::numeric_limits<handlegraph::nid_t>::max()))
                        {
                            const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                            if (node >= min_node && node <= max_node)
                            {
                                const std::size_t offset = node_offset(node);
                                const std::uint32_t endpoint_id =
                                    lookup_extract_scan_endpoint(offset);
                                if (endpoint_id != no_endpoint32)
                                {
                                    ++endpoint_hits;
                                    ++target_steps;
                                    if (endpoint_haplotypes.saturated_known(endpoint_id))
                                    {
                                        ++saturated_skips;
                                    }
                                    else if (endpoint_haplotypes.set(endpoint_id, logical_id))
                                    {
                                        ++unique_postings;
                                    }
                                    else
                                    {
                                        ++duplicate_postings;
                                    }
                                }
                            }
                        }
                        position = index.LF(position);
                        if (position == gbwt::invalid_edge())
                        {
                            gbz_fail("GBZ streaming extract encountered an invalid LF edge");
                        }
                    }
                    if (debug_timing)
                    {
                        while (scanned_steps >= progress_next_steps)
                        {
                            std::cerr << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_extract_scan"
                                      << " scanned_paths=" << scanned_paths
                                      << " scanned_steps=" << scanned_steps
                                      << " extracted_nodes=" << extracted_nodes
                                      << " endpoint_hits=" << endpoint_hits
                                      << " target_steps=" << target_steps
                                      << " unique_postings=" << unique_postings
                                      << " duplicate_postings=" << duplicate_postings
                                      << " saturated_skips=" << saturated_skips << "\n";
                            progress_next_steps += 100000000ull;
                        }
                        if (scanned_paths >= next_path_report)
                        {
                            std::cerr << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_extract_scan"
                                      << " scanned_paths=" << scanned_paths
                                      << " scanned_steps=" << scanned_steps
                                      << " extracted_nodes=" << extracted_nodes
                                      << " endpoint_hits=" << endpoint_hits
                                      << " target_steps=" << target_steps
                                      << " unique_postings=" << unique_postings
                                      << " duplicate_postings=" << duplicate_postings
                                      << " saturated_skips=" << saturated_skips << "\n";
                            next_path_report += 512u;
                        }
                    }
                }
                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_extract_scan"
                              << " scanned_paths=" << scanned_paths
                              << " scanned_steps=" << scanned_steps
                              << " extracted_nodes=" << extracted_nodes
                              << " endpoint_hits=" << endpoint_hits
                              << " target_steps=" << target_steps
                              << " unique_postings=" << unique_postings << " new_unique_postings="
                              << (unique_postings - unique_postings_before)
                              << " duplicate_postings=" << duplicate_postings
                              << " saturated_skips=" << saturated_skips << "\n";
                }
                std::vector<gbwt::size_type>().swap(path_order);
                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);
            }
            else if (use_fast_locate_ram)
            {
                const auto build_start = std::chrono::steady_clock::now();
                gbwt::FastLocate fast_locate;
                gbwt::FastLocate built(index);
                fast_locate.swap(built);
                const char *fast_locate_status = "built_in_memory";
                const auto build_end = std::chrono::steady_clock::now();

                if (sequence_count >
                    static_cast<gbwt::size_type>(std::numeric_limits<std::size_t>::max()))
                {
                    gbz_fail("GBZ sequence count exceeds addressable memory");
                }
                std::vector<CompactPathId> sequence_to_logical(
                    static_cast<std::size_t>(sequence_count), 0u);
                for (gbwt::size_type sequence = 0u; sequence < sequence_count; ++sequence)
                {
                    const gbwt::size_type path_id = gbwt::Path::id(sequence);
                    sequence_to_logical[static_cast<std::size_t>(sequence)] =
                        logical_path_for_gbwt_path(path_id);
                }

                std::uint64_t candidate_nodes = 0u;
                std::uint64_t locate_queries = 0u;
                std::uint64_t located_sequences = 0u;
                std::uint64_t skipped_reverse_or_invalid = 0u;
                std::uint64_t saturated_nodes = 0u;
                std::uint64_t profile_unique_bits = 0u;
                std::uint64_t unique_postings_before = unique_postings;
                gbwt::size_type max_node_size = 0u;
                const std::size_t profile_word_count = endpoint_haplotypes.word_count();
#ifdef _OPENMP
                const int fastlocate_threads = std::max(1, omp_get_max_threads());
#else
                const int fastlocate_threads = 1;
#endif
                std::atomic<bool> fastlocate_parallel_error_seen(false);
                std::string fastlocate_parallel_error;
                std::atomic<std::uint64_t> haplobubble_fastlocate_progress_done(0u);
                std::atomic<std::uint64_t> haplobubble_fastlocate_progress_next(100000u);

#ifdef _OPENMP
#pragma omp parallel reduction(+ : candidate_nodes, locate_queries, located_sequences,             \
                                   skipped_reverse_or_invalid, saturated_nodes,                    \
                                   profile_unique_bits, duplicate_postings)                        \
    reduction(max : max_node_size)
#endif
                {
                    std::vector<std::uint64_t> local_profile(profile_word_count, 0u);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
                    for (std::size_t word_index = 0u; word_index < target_words.size();
                         ++word_index)
                    {
                        if (fastlocate_parallel_error_seen.load(std::memory_order_relaxed))
                        {
                            continue;
                        }
                        const std::uint64_t target_word = target_words[word_index];
                        std::uint64_t remaining_bits = target_word;
                        std::uint64_t word_candidates = 0u;
                        while (remaining_bits != 0u)
                        {
                            const unsigned bit =
                                static_cast<unsigned>(__builtin_ctzll(remaining_bits));
                            const std::size_t offset = (word_index << 6u) + bit;
                            if (offset >= span)
                            {
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_parallel_error)
#endif
                                {
                                    if (fastlocate_parallel_error.empty())
                                    {
                                        fastlocate_parallel_error =
                                            "haplobubble GBZ target word exceeds node span";
                                    }
                                }
                                fastlocate_parallel_error_seen.store(true,
                                                                     std::memory_order_relaxed);
                                break;
                            }
                            const std::uint64_t lower_mask = (1ull << bit) - 1ull;
                            const std::size_t rank =
                                static_cast<std::size_t>(rank_before_word[word_index]) +
                                static_cast<std::size_t>(
                                    __builtin_popcountll(target_word & lower_mask));
                            if (rank >= endpoint_by_rank.size())
                            {
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_parallel_error)
#endif
                                {
                                    if (fastlocate_parallel_error.empty())
                                    {
                                        fastlocate_parallel_error =
                                            "haplobubble GBZ fast-locate endpoint rank overflow";
                                    }
                                }
                                fastlocate_parallel_error_seen.store(true,
                                                                     std::memory_order_relaxed);
                                break;
                            }
                            const std::uint32_t endpoint_id = endpoint_by_rank[rank];
                            const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(
                                static_cast<std::uint64_t>(min_node) +
                                static_cast<std::uint64_t>(offset));
                            ++candidate_nodes;
                            ++word_candidates;

                            bool already_saturated = false;
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_profile_store)
#endif
                            {
                                already_saturated =
                                    endpoint_haplotypes.saturated_known(endpoint_id);
                            }
                            if (already_saturated)
                            {
                                ++saturated_nodes;
                                remaining_bits &= (remaining_bits - 1ull);
                                continue;
                            }

                            const gbwt::size_type raw_node = static_cast<gbwt::size_type>(node);
                            const gbwt::node_type encoded = gbwt::Node::encode(raw_node, false);
                            if (index.contains(encoded))
                            {
                                const gbwt::size_type node_size = index.nodeSize(encoded);
                                if (node_size > max_node_size)
                                    max_node_size = node_size;
                                if (node_size != 0u)
                                {
                                    ++locate_queries;
                                    std::fill(local_profile.begin(), local_profile.end(), 0u);
                                    std::uint64_t local_unique = 0u;
                                    std::uint64_t local_valid = 0u;
                                    gbwt::size_type packed_position =
                                        fast_locate.locateFirst(encoded);
                                    for (gbwt::size_type occurrence = 0u; occurrence < node_size;
                                         ++occurrence)
                                    {
                                        if (occurrence != 0u)
                                        {
                                            packed_position =
                                                fast_locate.locateNext(packed_position);
                                        }
                                        const gbwt::size_type sequence =
                                            fast_locate.seqId(packed_position);
                                        ++located_sequences;
                                        if (sequence == gbwt::invalid_sequence() ||
                                            sequence >= sequence_count)
                                        {
                                            ++skipped_reverse_or_invalid;
                                            continue;
                                        }
                                        const CompactPathId logical_id =
                                            sequence_to_logical[static_cast<std::size_t>(sequence)];
                                        const std::size_t profile_word =
                                            static_cast<std::size_t>(logical_id >> 6u);
                                        if (profile_word >= local_profile.size())
                                        {
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_parallel_error)
#endif
                                            {
                                                if (fastlocate_parallel_error.empty())
                                                {
                                                    fastlocate_parallel_error =
                                                        "GBZ fast-locate logical haplotype id exceeds profile width";
                                                }
                                            }
                                            fastlocate_parallel_error_seen.store(
                                                true, std::memory_order_relaxed);
                                            break;
                                        }
                                        const std::uint64_t profile_bit =
                                            1ull << static_cast<unsigned>(logical_id & 63u);
                                        ++local_valid;
                                        if ((local_profile[profile_word] & profile_bit) == 0u)
                                        {
                                            local_profile[profile_word] |= profile_bit;
                                            ++local_unique;
                                            if (local_unique >= logical_path_count)
                                            {
                                                break;
                                            }
                                        }
                                    }
                                    if (fastlocate_parallel_error_seen.load(
                                            std::memory_order_relaxed))
                                    {
                                        break;
                                    }
                                    profile_unique_bits += local_unique;
                                    std::uint64_t added = 0u;
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_profile_store)
#endif
                                    {
                                        added = endpoint_haplotypes.or_words(endpoint_id,
                                                                             local_profile.data(),
                                                                             local_profile.size());
                                        unique_postings += added;
                                    }
                                    if (local_valid >= added)
                                    {
                                        duplicate_postings += (local_valid - added);
                                    }
                                    else
                                    {
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_parallel_error)
#endif
                                        {
                                            if (fastlocate_parallel_error.empty())
                                            {
                                                fastlocate_parallel_error =
                                                    "haplobubble GBZ fast-locate local profile accounting underflow";
                                            }
                                        }
                                        fastlocate_parallel_error_seen.store(
                                            true, std::memory_order_relaxed);
                                        break;
                                    }
                                }
                            }

                            remaining_bits &= (remaining_bits - 1ull);
                        }
                        if (debug_timing && word_candidates != 0u)
                        {
                            const std::uint64_t done =
                                haplobubble_fastlocate_progress_done.fetch_add(
                                    word_candidates, std::memory_order_relaxed) +
                                word_candidates;
                            std::uint64_t threshold = haplobubble_fastlocate_progress_next.load(
                                std::memory_order_relaxed);
                            while (done >= threshold)
                            {
                                if (haplobubble_fastlocate_progress_next.compare_exchange_weak(
                                        threshold, threshold + 100000u, std::memory_order_relaxed,
                                        std::memory_order_relaxed))
                                {
#ifdef _OPENMP
#pragma omp critical(haplobubble_fastlocate_progress_log)
#endif
                                    {
                                        std::cerr
                                            << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_fastlocate_profile_scan"
                                            << " candidate_nodes_done=" << done
                                            << " threads=" << fastlocate_threads << "\n";
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                if (fastlocate_parallel_error_seen.load(std::memory_order_relaxed))
                {
                    gbz_fail(fastlocate_parallel_error.empty()
                                 ? std::string("GBZ fast-locate parallel profile scan failed")
                                 : fastlocate_parallel_error);
                }
                if (debug_timing)
                {
                    const auto build_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                              build_end - build_start)
                                              .count();
                    std::cerr
                        << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_fastlocate_profile_scan"
                        << " build_ms=" << build_ms << " build=" << fast_locate_status
                        << " candidate_nodes=" << candidate_nodes
                        << " locate_queries=" << locate_queries
                        << " located_occurrences=" << located_sequences
                        << " skipped_reverse_or_invalid=" << skipped_reverse_or_invalid
                        << " profile_unique_bits=" << profile_unique_bits
                        << " unique_postings=" << unique_postings
                        << " new_unique_postings=" << (unique_postings - unique_postings_before)
                        << " duplicate_postings=" << duplicate_postings
                        << " saturated_nodes=" << saturated_nodes
                        << " max_node_size=" << static_cast<std::uint64_t>(max_node_size) << "\n";
                }
                std::vector<gbwt::size_type>().swap(path_order);
                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);
            }
            else if (use_presence_locate)
            {
                if (sequence_count >
                    static_cast<gbwt::size_type>(std::numeric_limits<std::size_t>::max()))
                {
                    gbz_fail("GBZ sequence count exceeds addressable memory");
                }
                std::vector<CompactPathId> sequence_to_logical(
                    static_cast<std::size_t>(sequence_count), 0u);
                for (gbwt::size_type sequence = 0u; sequence < sequence_count; ++sequence)
                {
                    const gbwt::size_type path_id = gbwt::Path::id(sequence);
                    sequence_to_logical[static_cast<std::size_t>(sequence)] =
                        logical_path_for_gbwt_path(path_id);
                }

                std::uint64_t candidate_nodes = 0u;
                std::uint64_t locate_queries = 0u;
                std::uint64_t locate_chunks = 0u;
                std::uint64_t located_sequences = 0u;
                std::uint64_t skipped_reverse_or_invalid = 0u;
                std::uint64_t saturated_nodes = 0u;
                std::uint64_t profile_unique_bits = 0u;
                std::uint64_t unique_postings_before = unique_postings;
                gbwt::size_type max_node_size = 0u;
                constexpr gbwt::size_type kLocateChunkSize = 65536u;
                const std::size_t profile_word_count = endpoint_haplotypes.word_count();
                std::vector<std::uint64_t> local_profile(profile_word_count, 0u);

                for (std::size_t word_index = 0u; word_index < target_words.size(); ++word_index)
                {
                    const std::uint64_t target_word = target_words[word_index];
                    std::uint64_t remaining_bits = target_word;
                    while (remaining_bits != 0u)
                    {
                        const unsigned bit = static_cast<unsigned>(__builtin_ctzll(remaining_bits));
                        const std::size_t offset = (word_index << 6u) + bit;
                        if (offset >= span)
                        {
                            throw std::logic_error("haplobubble GBZ target word exceeds node span");
                        }
                        const std::uint64_t lower_mask = (1ull << bit) - 1ull;
                        const std::size_t rank =
                            static_cast<std::size_t>(rank_before_word[word_index]) +
                            static_cast<std::size_t>(
                                __builtin_popcountll(target_word & lower_mask));
                        if (rank >= endpoint_by_rank.size())
                        {
                            throw std::logic_error("haplobubble GBZ locate endpoint rank overflow");
                        }
                        const std::uint32_t endpoint_id = endpoint_by_rank[rank];
                        const handlegraph::nid_t node =
                            static_cast<handlegraph::nid_t>(static_cast<std::uint64_t>(min_node) +
                                                            static_cast<std::uint64_t>(offset));
                        ++candidate_nodes;

                        if (endpoint_haplotypes.saturated_known(endpoint_id))
                        {
                            ++saturated_nodes;
                            remaining_bits &= (remaining_bits - 1ull);
                            continue;
                        }

                        const gbwt::size_type raw_node = static_cast<gbwt::size_type>(node);
                        const gbwt::node_type encoded = gbwt::Node::encode(raw_node, false);
                        if (index.contains(encoded))
                        {
                            const gbwt::size_type node_size = index.nodeSize(encoded);
                            if (node_size > max_node_size)
                                max_node_size = node_size;
                            if (node_size != 0u)
                            {
                                ++locate_queries;
                                std::fill(local_profile.begin(), local_profile.end(), 0u);
                                std::uint64_t local_unique = 0u;
                                std::uint64_t local_valid = 0u;
                                for (gbwt::size_type begin = 0u; begin < node_size;
                                     begin += kLocateChunkSize)
                                {
                                    const gbwt::size_type remaining = node_size - begin;
                                    const gbwt::size_type chunk =
                                        remaining < kLocateChunkSize ? remaining : kLocateChunkSize;
                                    const gbwt::size_type end = begin + chunk - 1u;
                                    ++locate_chunks;
                                    std::vector<gbwt::size_type> sequences =
                                        index.locate(encoded, gbwt::range_type(begin, end));
                                    located_sequences +=
                                        static_cast<std::uint64_t>(sequences.size());
                                    for (const gbwt::size_type sequence : sequences)
                                    {
                                        if (sequence == gbwt::invalid_sequence() ||
                                            sequence >= sequence_count)
                                        {
                                            ++skipped_reverse_or_invalid;
                                            continue;
                                        }
                                        const CompactPathId logical_id =
                                            sequence_to_logical[static_cast<std::size_t>(sequence)];
                                        const std::size_t profile_word =
                                            static_cast<std::size_t>(logical_id >> 6u);
                                        if (profile_word >= local_profile.size())
                                        {
                                            gbz_fail(
                                                "GBZ locate logical haplotype id exceeds profile width");
                                        }
                                        const std::uint64_t profile_bit =
                                            1ull << static_cast<unsigned>(logical_id & 63u);
                                        ++local_valid;
                                        if ((local_profile[profile_word] & profile_bit) == 0u)
                                        {
                                            local_profile[profile_word] |= profile_bit;
                                            ++local_unique;
                                            if (local_unique >= logical_path_count)
                                            {
                                                break;
                                            }
                                        }
                                    }
                                    if (local_unique >= logical_path_count)
                                    {
                                        break;
                                    }
                                }
                                profile_unique_bits += local_unique;
                                const std::uint64_t added = endpoint_haplotypes.or_words(
                                    endpoint_id, local_profile.data(), local_profile.size());
                                unique_postings += added;
                                if (local_valid >= added)
                                {
                                    duplicate_postings += (local_valid - added);
                                }
                                else
                                {
                                    throw std::logic_error(
                                        "haplobubble GBZ locate local profile accounting underflow");
                                }
                            }
                        }

                        if (debug_timing && (candidate_nodes % 100000u) == 0u)
                        {
                            std::cerr
                                << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_locate_profile_scan"
                                << " candidate_nodes=" << candidate_nodes
                                << " locate_queries=" << locate_queries
                                << " locate_chunks=" << locate_chunks
                                << " located_occurrences=" << located_sequences
                                << " profile_unique_bits=" << profile_unique_bits
                                << " unique_postings=" << unique_postings
                                << " duplicate_postings=" << duplicate_postings
                                << " saturated_nodes=" << saturated_nodes
                                << " max_node_size=" << static_cast<std::uint64_t>(max_node_size)
                                << "\n";
                        }
                        remaining_bits &= (remaining_bits - 1ull);
                    }
                }
                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_locate_profile_scan"
                              << " candidate_nodes=" << candidate_nodes
                              << " locate_queries=" << locate_queries
                              << " locate_chunks=" << locate_chunks
                              << " located_occurrences=" << located_sequences
                              << " skipped_reverse_or_invalid=" << skipped_reverse_or_invalid
                              << " profile_unique_bits=" << profile_unique_bits
                              << " unique_postings=" << unique_postings << " new_unique_postings="
                              << (unique_postings - unique_postings_before)
                              << " duplicate_postings=" << duplicate_postings
                              << " saturated_nodes=" << saturated_nodes
                              << " max_node_size=" << static_cast<std::uint64_t>(max_node_size)
                              << "\n";
                }
                std::vector<gbwt::size_type>().swap(path_order);
                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);
            }
            else
            {
                const std::size_t gbz_graph_node_count_for_lf = lf_cache_node_budget;
                // The LF scan only needs the GBWT and target tables, so free the GBZ graph first
                gbwtgraph::GBWTGraph empty_graph;
                graph.swap(empty_graph);
                TargetedLFCache lf_cache(index, gbz_graph_node_count_for_lf);
                TargetedJumpCache jump_cache(gbz_graph_node_count_for_lf);
                constexpr std::uint32_t kNoUnaryTerminal =
                    std::numeric_limits<std::uint32_t>::max();
                const std::uint64_t unary_lf_max_sigma =
                    parse_env_u64("BF_HAPLOBUBBLE_GBZ_UNARY_LF_MAX_SIGMA", 400000000ull);
                const gbwt::size_type unary_lf_sigma = index.sigma();
                const bool unary_lf_enabled =
                    unary_lf_max_sigma != 0u &&
                    static_cast<std::uint64_t>(unary_lf_sigma) <= unary_lf_max_sigma &&
                    static_cast<std::uint64_t>(unary_lf_sigma) <
                        static_cast<std::uint64_t>(kNoUnaryTerminal);
                std::vector<std::uint32_t> unary_lf_terminal;
                std::vector<std::uint32_t> unary_lf_distance;
                std::vector<std::uint8_t> unary_lf_state;
                if (unary_lf_enabled)
                {
                    const std::size_t table_size = static_cast<std::size_t>(unary_lf_sigma);
                    unary_lf_terminal.assign(table_size, kNoUnaryTerminal);
                    unary_lf_distance.assign(table_size, 0u);
                    unary_lf_state.assign(table_size, 0u);
                }
                std::vector<std::uint32_t> unary_lf_chain;
                unary_lf_chain.reserve(1024u);
                std::uint64_t unary_lf_hits = 0u;
                std::uint64_t unary_lf_hops = 0u;
                std::uint64_t unary_lf_built = 0u;
                std::uint64_t unary_lf_disabled = 0u;
                const unsigned round_robin_quantum = static_cast<unsigned>(std::max<std::uint64_t>(
                    1u, std::min<std::uint64_t>(
                            read_env_u64_relaxed("BF_HAPLOBUBBLE_GBZ_ROUND_ROBIN_QUANTUM", 16u),
                            static_cast<std::uint64_t>(std::numeric_limits<unsigned>::max()))));
                struct ActivePresencePath
                {
                    gbwt::size_type path_id = 0u;
                    CompactPathId logical_id = 0u;
                    gbwt::edge_type position = gbwt::invalid_edge();
                    std::uint32_t endpoint_id = std::numeric_limits<std::uint32_t>::max();
                    std::size_t logical_word = 0u;
                    std::uint64_t logical_bit = 0u;
                    gbwt::edge_type jump_origin = gbwt::invalid_edge();
                    gbwt::size_type jump_begin = 1u;
                    gbwt::size_type jump_end = 0u;
                    std::uint64_t jump_distance = 0u;
                    bool active = false;
                    bool jump_building = false;
                };

                const auto report_presence_progress = [&]()
                {
                    std::cerr << "[HAPLOBUBBLE_PROGRESS] targeted_gbz_presence_lf_scan"
                              << " scanned_paths=" << scanned_paths
                              << " scanned_steps=" << scanned_steps
                              << " endpoint_hits=" << endpoint_hits
                              << " unique_postings=" << unique_postings
                              << " lf_cache_hits=" << lf_cache.hits()
                              << " lf_cache_misses=" << lf_cache.misses()
                              << " lf_cache_run_window_hits=" << lf_cache.run_window_hits()
                              << " target_jump_hits=" << jump_cache.hits()
                              << " target_jump_builds=" << jump_cache.builds()
                              << " target_jump_hops_reused=" << jump_cache.hops_reused()
                              << " target_jump_singletons=" << jump_cache.singletons()
                              << " unary_lf_hits=" << unary_lf_hits
                              << " unary_lf_hops=" << unary_lf_hops
                              << " unary_lf_built=" << unary_lf_built
                              << " unary_lf_disabled=" << unary_lf_disabled << "\n";
                };

                const auto reset_jump_builder = [](ActivePresencePath &state)
                {
                    state.jump_origin = gbwt::invalid_edge();
                    state.jump_begin = 1u;
                    state.jump_end = 0u;
                    state.jump_distance = 0u;
                    state.jump_building = false;
                };

                const auto endpoint_id_for_position =
                    [&](gbwt::edge_type position, gbwt::size_type path_id)
                {
                    if (position == gbwt::invalid_edge())
                    {
                        gbz_fail("GBZ path contains an invalid LF position in " +
                                 path_label(path_id));
                    }
                    if (position.first == gbwt::ENDMARKER)
                        return no_endpoint32;
                    const gbwt::size_type raw_id = gbwt::Node::id(position.first);
                    if (raw_id == 0u ||
                        raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        gbz_fail("GBZ path contains an invalid node id in " + path_label(path_id));
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                    const std::uint32_t endpoint_id = lookup_endpoint_for_node(node);
                    if (endpoint_id != no_endpoint32 &&
                        endpoint_haplotypes.saturated_known(endpoint_id))
                    {
                        return no_endpoint32;
                    }
                    return endpoint_id;
                };

                const auto unary_lf_static_target = [&](gbwt::node_type encoded) -> bool
                {
                    if (encoded == gbwt::ENDMARKER || encoded == gbwt::invalid_node())
                        return false;
                    const gbwt::size_type raw_id = gbwt::Node::id(encoded);
                    if (raw_id == 0u ||
                        raw_id > static_cast<gbwt::size_type>(
                                     std::numeric_limits<handlegraph::nid_t>::max()))
                    {
                        return false;
                    }
                    const handlegraph::nid_t node = static_cast<handlegraph::nid_t>(raw_id);
                    const std::uint32_t endpoint_id = lookup_endpoint_for_node(node);
                    return endpoint_id != no_endpoint32 &&
                           !endpoint_haplotypes.saturated_known(endpoint_id);
                };

                const auto unary_lf_successor = [&](gbwt::node_type encoded) -> gbwt::node_type
                {
                    if (encoded == gbwt::ENDMARKER || encoded == gbwt::invalid_node() ||
                        !index.contains(encoded))
                    {
                        return gbwt::invalid_node();
                    }
                    const gbwt::size_type size = index.nodeSize(encoded);
                    if (size == 0u)
                        return gbwt::invalid_node();
                    gbwt::CompressedRecord record = index.record(encoded);
                    gbwt::size_type run_end = 0u;
                    const gbwt::edge_type next = record.runLF(0u, run_end);
                    if (next == gbwt::invalid_edge() || next.first == gbwt::ENDMARKER ||
                        next.first == gbwt::invalid_node())
                    {
                        return gbwt::invalid_node();
                    }
                    if (run_end != size - 1u || next.second != 0u || !index.contains(next.first) ||
                        index.nodeSize(next.first) != size || next.first == encoded)
                    {
                        return gbwt::invalid_node();
                    }
                    return next.first;
                };

                const auto try_unary_lf_jump = [&](gbwt::edge_type position) -> TargetedJumpResult
                {
                    if (!unary_lf_enabled || position.first == gbwt::ENDMARKER ||
                        position.first == gbwt::invalid_node())
                    {
                        return {};
                    }
                    if (static_cast<std::uint64_t>(position.first) >= unary_lf_state.size())
                    {
                        return {};
                    }
                    const std::uint32_t start = static_cast<std::uint32_t>(position.first);
                    if (unary_lf_state[start] == 2u)
                    {
                        const std::uint32_t distance = unary_lf_distance[start];
                        const std::uint32_t terminal = unary_lf_terminal[start];
                        if (distance == 0u || terminal == kNoUnaryTerminal)
                            return {};
                        ++unary_lf_hits;
                        unary_lf_hops += distance;
                        return {gbwt::edge_type(static_cast<gbwt::node_type>(terminal),
                                                position.second),
                                distance, true};
                    }

                    unary_lf_chain.clear();
                    gbwt::node_type current = position.first;
                    gbwt::node_type terminal = gbwt::invalid_node();
                    std::uint64_t terminal_distance = 0u;
                    bool ok = true;
                    while (true)
                    {
                        if (current == gbwt::ENDMARKER || current == gbwt::invalid_node() ||
                            static_cast<std::uint64_t>(current) >= unary_lf_state.size())
                        {
                            ok = false;
                            break;
                        }
                        const std::uint32_t current_index = static_cast<std::uint32_t>(current);
                        if (unary_lf_state[current_index] == 2u)
                        {
                            if (unary_lf_distance[current_index] != 0u &&
                                unary_lf_terminal[current_index] != kNoUnaryTerminal)
                            {
                                terminal =
                                    static_cast<gbwt::node_type>(unary_lf_terminal[current_index]);
                                terminal_distance = unary_lf_distance[current_index];
                            }
                            else
                            {
                                terminal = current;
                                terminal_distance = 0u;
                            }
                            break;
                        }
                        if (unary_lf_state[current_index] == 1u)
                        {
                            ok = false;
                            break;
                        }
                        if (unary_lf_static_target(current))
                        {
                            terminal = current;
                            terminal_distance = 0u;
                            unary_lf_state[current_index] = 2u;
                            unary_lf_terminal[current_index] = kNoUnaryTerminal;
                            unary_lf_distance[current_index] = 0u;
                            break;
                        }
                        const gbwt::node_type next = unary_lf_successor(current);
                        if (next == gbwt::invalid_node())
                        {
                            terminal = current;
                            terminal_distance = 0u;
                            unary_lf_state[current_index] = 2u;
                            unary_lf_terminal[current_index] = kNoUnaryTerminal;
                            unary_lf_distance[current_index] = 0u;
                            break;
                        }
                        unary_lf_state[current_index] = 1u;
                        unary_lf_chain.push_back(current_index);
                        current = next;
                        if (unary_lf_chain.size() > 1000000u)
                        {
                            ok = false;
                            break;
                        }
                    }

                    if (!ok || terminal == gbwt::invalid_node() ||
                        static_cast<std::uint64_t>(terminal) >=
                            static_cast<std::uint64_t>(kNoUnaryTerminal))
                    {
                        for (const std::uint32_t node : unary_lf_chain)
                        {
                            unary_lf_state[node] = 2u;
                            unary_lf_terminal[node] = kNoUnaryTerminal;
                            unary_lf_distance[node] = 0u;
                        }
                        ++unary_lf_disabled;
                        return {};
                    }

                    std::uint64_t distance = terminal_distance;
                    for (auto it = unary_lf_chain.rbegin(); it != unary_lf_chain.rend(); ++it)
                    {
                        if (distance >= static_cast<std::uint64_t>(kNoUnaryTerminal))
                        {
                            ok = false;
                            break;
                        }
                        ++distance;
                        if (distance >= static_cast<std::uint64_t>(kNoUnaryTerminal))
                        {
                            ok = false;
                            break;
                        }
                        const std::uint32_t node = *it;
                        unary_lf_terminal[node] = static_cast<std::uint32_t>(terminal);
                        unary_lf_distance[node] = static_cast<std::uint32_t>(distance);
                        unary_lf_state[node] = 2u;
                        ++unary_lf_built;
                    }
                    if (!ok)
                    {
                        for (const std::uint32_t node : unary_lf_chain)
                        {
                            unary_lf_terminal[node] = kNoUnaryTerminal;
                            unary_lf_distance[node] = 0u;
                            unary_lf_state[node] = 2u;
                        }
                        ++unary_lf_disabled;
                        return {};
                    }
                    const std::uint32_t cached_distance = unary_lf_distance[start];
                    const std::uint32_t terminal32 = unary_lf_terminal[start];
                    if (cached_distance == 0u || terminal32 == kNoUnaryTerminal)
                        return {};
                    ++unary_lf_hits;
                    unary_lf_hops += cached_distance;
                    return {
                        gbwt::edge_type(static_cast<gbwt::node_type>(terminal32), position.second),
                        cached_distance, true};
                };

                const auto note_scanned_steps = [&](std::uint64_t count)
                {
                    if (count > std::numeric_limits<std::uint64_t>::max() - scanned_steps)
                    {
                        throw std::overflow_error(
                            "haplobubble GBZ presence scan step counter overflow");
                    }
                    scanned_steps += count;
                    if (debug_timing)
                    {
                        while (scanned_steps >= progress_next_steps)
                        {
                            report_presence_progress();
                            progress_next_steps += 100000000ull;
                        }
                    }
                };

                const auto finish_presence_path = [&](ActivePresencePath &state)
                {
                    state.active = false;
                    reset_jump_builder(state);
                    ++scanned_paths;
                    if (debug_timing && (scanned_paths % 512u) == 0u)
                    {
                        report_presence_progress();
                    }
                };

                const auto update_jump_builder =
                    [&](ActivePresencePath &state, gbwt::edge_type current,
                        const TargetedLFStep &step, std::uint32_t next_endpoint_id)
                {
                    if (step.result == gbwt::invalid_edge())
                    {
                        gbz_fail("GBZ LF returned an invalid edge in " + path_label(state.path_id));
                    }
                    if (step.run.first > current.second || current.second > step.run.second)
                    {
                        reset_jump_builder(state);
                        return;
                    }

                    if (!state.jump_building)
                    {
                        state.jump_origin = current;
                        state.jump_begin = step.run.first;
                        state.jump_end = step.run.second;
                        state.jump_distance = 1u;
                        state.jump_building = true;
                    }
                    else
                    {
                        const gbwt::size_type origin_offset = state.jump_origin.second;
                        const gbwt::size_type left_margin = current.second - step.run.first;
                        const gbwt::size_type right_margin = step.run.second - current.second;
                        const gbwt::size_type allowed_begin =
                            (left_margin > origin_offset ? 0u : origin_offset - left_margin);
                        const gbwt::size_type max_offset =
                            std::numeric_limits<gbwt::size_type>::max();
                        const gbwt::size_type allowed_end =
                            (origin_offset > max_offset - right_margin
                                 ? max_offset
                                 : origin_offset + right_margin);
                        state.jump_begin = std::max(state.jump_begin, allowed_begin);
                        state.jump_end = std::min(state.jump_end, allowed_end);
                        if (state.jump_begin > state.jump_end)
                        {
                            reset_jump_builder(state);
                            return;
                        }
                        if (state.jump_distance == std::numeric_limits<std::uint64_t>::max())
                        {
                            throw std::overflow_error(
                                "haplobubble GBZ target-jump distance overflow");
                        }
                        ++state.jump_distance;
                    }

                    if (step.result.first == gbwt::ENDMARKER || next_endpoint_id != no_endpoint32)
                    {
                        if (state.jump_begin <= state.jump_origin.second &&
                            state.jump_origin.second <= state.jump_end)
                        {
                            gbwt::edge_type terminal_at_begin = step.result;
                            if (terminal_at_begin.first != gbwt::ENDMARKER)
                            {
                                const gbwt::size_type delta =
                                    state.jump_origin.second - state.jump_begin;
                                if (delta <= terminal_at_begin.second)
                                {
                                    terminal_at_begin.second -=
                                        static_cast<decltype(terminal_at_begin.second)>(delta);
                                    jump_cache.maybe_install_target_jump(
                                        state.jump_origin, state.jump_begin, state.jump_end,
                                        terminal_at_begin, state.jump_distance);
                                }
                            }
                            else
                            {
                                terminal_at_begin.second = 0u;
                                jump_cache.maybe_install_target_jump(
                                    state.jump_origin, state.jump_begin, state.jump_end,
                                    terminal_at_begin, state.jump_distance);
                            }
                        }
                        reset_jump_builder(state);
                    }
                };

                const auto scan_one_presence_step = [&](ActivePresencePath &state) -> std::uint64_t
                {
                    const std::uint32_t endpoint_id = state.endpoint_id;
                    if (endpoint_id != no_endpoint32)
                    {
                        ++endpoint_hits;
                        if (endpoint_haplotypes.set_known(endpoint_id, state.logical_word,
                                                          state.logical_bit))
                        {
                            ++unique_postings;
                        }
                        else
                        {
                            ++duplicate_postings;
                        }
                    }

                    if (endpoint_id == no_endpoint32)
                    {
                        const TargetedJumpResult unary_jump = try_unary_lf_jump(state.position);
                        if (unary_jump.hit)
                        {
                            reset_jump_builder(state);
                            note_scanned_steps(unary_jump.distance);
                            state.position = unary_jump.terminal;
                            state.endpoint_id =
                                endpoint_id_for_position(state.position, state.path_id);
                            return unary_jump.distance;
                        }
                    }

                    const TargetedJumpResult jump = jump_cache.try_target_jump(state.position);
                    if (jump.hit)
                    {
                        reset_jump_builder(state);
                        note_scanned_steps(jump.distance);
                        state.position = jump.terminal;
                        if (state.position.first == gbwt::ENDMARKER)
                        {
                            finish_presence_path(state);
                        }
                        else
                        {
                            state.endpoint_id =
                                endpoint_id_for_position(state.position, state.path_id);
                        }
                        return jump.distance;
                    }

                    const gbwt::edge_type current = state.position;
                    const TargetedLFStep step = lf_cache.advance_with_run(current);
                    const std::uint32_t next_endpoint_id =
                        endpoint_id_for_position(step.result, state.path_id);
                    update_jump_builder(state, current, step, next_endpoint_id);
                    note_scanned_steps(1u);
                    state.position = step.result;
                    state.endpoint_id = next_endpoint_id;
                    if (state.position.first == gbwt::ENDMARKER)
                    {
                        finish_presence_path(state);
                    }
                    return 1u;
                };

                const auto initialize_presence_path = [&](gbwt::size_type path_id)
                {
                    const gbwt::size_type forward = gbwt::Path::encode(path_id, false);
                    gbwt::edge_type position = index.start(forward);
                    if (position == gbwt::invalid_edge() || !index.contains(position) ||
                        position.first == gbwt::ENDMARKER)
                    {
                        gbz_fail("GBZ contains an empty forward path " + path_label(path_id));
                    }
                    ActivePresencePath state;
                    state.path_id = path_id;
                    state.logical_id = logical_path_for_gbwt_path(path_id);
                    if (static_cast<std::uint64_t>(state.logical_id) >= logical_path_count)
                    {
                        gbz_fail("GBZ logical haplotype id exceeds declared path count");
                    }
                    state.logical_word = static_cast<std::size_t>(state.logical_id >> 6u);
                    state.logical_bit = 1ull << (state.logical_id & 63u);
                    state.position = position;
                    state.endpoint_id = endpoint_id_for_position(position, path_id);
                    state.active = true;
                    return state;
                };

                const char *wavefront_env = std::getenv("BF_HAPLOBUBBLE_GBZ_WAVEFRONT_SCAN");
                const bool use_wavefront_scan =
                    use_logical_metadata && !(wavefront_env != nullptr && wavefront_env[0] == '0' &&
                                              wavefront_env[1] == '\0');

                if (use_wavefront_scan)
                {
                    std::vector<ActivePresencePath> active_paths;
                    std::vector<std::size_t> pending_exact;
                    std::vector<gbwt::size_type> sorted_lf_offsets;
                    std::vector<gbwt::edge_type> sorted_lf_results;
                    std::vector<gbwt::range_type> sorted_lf_runs;
                    for (std::size_t group_begin = 0u; group_begin < path_order.size();)
                    {
                        std::size_t group_end = group_begin + 1u;
                        const gbwt::PathName &first_meta =
                            index.metadata.path(path_order[group_begin]);
                        while (group_end < path_order.size())
                        {
                            const gbwt::PathName &meta = index.metadata.path(path_order[group_end]);
                            if (meta.contig != first_meta.contig || meta.count != first_meta.count)
                            {
                                break;
                            }
                            ++group_end;
                        }

                        active_paths.clear();
                        active_paths.reserve(group_end - group_begin);
                        for (std::size_t i = group_begin; i < group_end; ++i)
                        {
                            active_paths.push_back(initialize_presence_path(path_order[i]));
                        }
                        pending_exact.clear();
                        pending_exact.reserve(active_paths.size());

                        std::size_t active_count = active_paths.size();
                        while (active_count != 0u)
                        {
                            pending_exact.clear();
                            for (std::size_t state_index = 0u; state_index < active_paths.size();
                                 ++state_index)
                            {
                                ActivePresencePath &state = active_paths[state_index];
                                if (!state.active)
                                    continue;

                                const std::uint32_t endpoint_id = state.endpoint_id;
                                if (endpoint_id != no_endpoint32)
                                {
                                    ++endpoint_hits;
                                    if (endpoint_haplotypes.set_known(
                                            endpoint_id, state.logical_word, state.logical_bit))
                                    {
                                        ++unique_postings;
                                    }
                                    else
                                    {
                                        ++duplicate_postings;
                                    }
                                }

                                if (endpoint_id == no_endpoint32)
                                {
                                    const TargetedJumpResult unary_jump =
                                        try_unary_lf_jump(state.position);
                                    if (unary_jump.hit)
                                    {
                                        reset_jump_builder(state);
                                        note_scanned_steps(unary_jump.distance);
                                        state.position = unary_jump.terminal;
                                        state.endpoint_id =
                                            endpoint_id_for_position(state.position, state.path_id);
                                        continue;
                                    }
                                }

                                const TargetedJumpResult jump =
                                    jump_cache.try_target_jump(state.position);
                                if (jump.hit)
                                {
                                    reset_jump_builder(state);
                                    note_scanned_steps(jump.distance);
                                    state.position = jump.terminal;
                                    if (state.position.first == gbwt::ENDMARKER)
                                    {
                                        finish_presence_path(state);
                                        --active_count;
                                    }
                                    else
                                    {
                                        state.endpoint_id =
                                            endpoint_id_for_position(state.position, state.path_id);
                                    }
                                    continue;
                                }

                                pending_exact.push_back(state_index);
                            }

                            std::sort(pending_exact.begin(), pending_exact.end(),
                                      [&](std::size_t left, std::size_t right)
                                      {
                                          const gbwt::edge_type a = active_paths[left].position;
                                          const gbwt::edge_type b = active_paths[right].position;
                                          if (a.first != b.first)
                                              return a.first < b.first;
                                          if (a.second != b.second)
                                              return a.second < b.second;
                                          return left < right;
                                      });

                            for (std::size_t node_begin = 0u; node_begin < pending_exact.size();)
                            {
                                std::size_t node_end = node_begin + 1u;
                                const gbwt::node_type node =
                                    active_paths[pending_exact[node_begin]].position.first;
                                while (node_end < pending_exact.size() &&
                                       active_paths[pending_exact[node_end]].position.first == node)
                                {
                                    ++node_end;
                                }
                                if (node == gbwt::ENDMARKER || node == gbwt::invalid_node())
                                {
                                    gbz_fail(
                                        "GBZ wavefront scan encountered an invalid active node");
                                }
                                const gbwt::CompressedRecord decoded = index.record(node);
                                const std::size_t node_group_size = node_end - node_begin;
                                sorted_lf_offsets.resize(node_group_size);
                                for (std::size_t k = 0u; k < node_group_size; ++k)
                                {
                                    const gbwt::edge_type current =
                                        active_paths[pending_exact[node_begin + k]].position;
                                    if (k != 0u && current.second < sorted_lf_offsets[k - 1u])
                                    {
                                        gbz_fail(
                                            "GBZ wavefront LF offsets are not sorted within a record");
                                    }
                                    sorted_lf_offsets[k] = current.second;
                                }
                                lf_sorted(decoded, sorted_lf_offsets, sorted_lf_results,
                                          sorted_lf_runs);
                                for (std::size_t k = 0u; k < node_group_size; ++k)
                                {
                                    ActivePresencePath &state =
                                        active_paths[pending_exact[node_begin + k]];
                                    const gbwt::edge_type current = state.position;
                                    TargetedLFStep step;
                                    step.result = sorted_lf_results[k];
                                    step.run = sorted_lf_runs[k];
                                    step.derived_from_window = false;
                                    const std::uint32_t next_endpoint_id =
                                        endpoint_id_for_position(step.result, state.path_id);
                                    update_jump_builder(state, current, step, next_endpoint_id);
                                    note_scanned_steps(1u);
                                    state.position = step.result;
                                    state.endpoint_id = next_endpoint_id;
                                    if (state.position.first == gbwt::ENDMARKER)
                                    {
                                        finish_presence_path(state);
                                        --active_count;
                                    }
                                }
                                node_begin = node_end;
                            }
                        }
                        group_begin = group_end;
                    }
                }
                else if (use_logical_metadata)
                {
                    std::vector<ActivePresencePath> active_paths;
                    for (std::size_t group_begin = 0u; group_begin < path_order.size();)
                    {
                        std::size_t group_end = group_begin + 1u;
                        const gbwt::PathName &first_meta =
                            index.metadata.path(path_order[group_begin]);
                        while (group_end < path_order.size())
                        {
                            const gbwt::PathName &meta = index.metadata.path(path_order[group_end]);
                            if (meta.contig != first_meta.contig || meta.count != first_meta.count)
                            {
                                break;
                            }
                            ++group_end;
                        }

                        active_paths.clear();
                        active_paths.reserve(group_end - group_begin);
                        for (std::size_t i = group_begin; i < group_end; ++i)
                        {
                            active_paths.push_back(initialize_presence_path(path_order[i]));
                        }
                        std::size_t active_count = active_paths.size();
                        while (active_count != 0u)
                        {
                            for (ActivePresencePath &state : active_paths)
                            {
                                if (!state.active)
                                    continue;
                                std::uint64_t consumed = 0u;
                                while (consumed < round_robin_quantum && state.active)
                                {
                                    consumed += scan_one_presence_step(state);
                                }
                                if (!state.active)
                                    --active_count;
                            }
                        }
                        group_begin = group_end;
                    }
                }
                else
                {
                    for (const gbwt::size_type path_id : path_order)
                    {
                        ActivePresencePath state = initialize_presence_path(path_id);
                        while (state.active)
                        {
                            scan_one_presence_step(state);
                        }
                    }
                }
                std::vector<gbwt::size_type>().swap(path_order);
                std::vector<std::uint64_t>().swap(target_words);
                std::vector<std::uint32_t>().swap(rank_before_word);
                std::vector<std::uint32_t>().swap(endpoint_by_rank);
                std::vector<std::uint32_t>().swap(dense_target_endpoint);
            }

            if (presence_only_for_tsv && result.snarls.empty() && !result.explicit_pairs.empty())
            {
                std::uint64_t final_postings = 0u;
                for (std::size_t endpoint_id = 0u; endpoint_id < result.endpoints.size();
                     ++endpoint_id)
                {
                    final_postings += endpoint_haplotypes.count(endpoint_id);
                    result.endpoints[endpoint_id].single_paths.clear();
                    result.endpoints[endpoint_id].multivisit_paths.clear();
                }
                if (final_postings != unique_postings)
                {
                    throw std::logic_error(
                        "haplobubble GBZ logical presence posting count mismatch");
                }

                result.explicit_pair_strengths.assign(result.explicit_pairs.size(),
                                                      StrengthClass::Unknown);
                const std::size_t word_count = endpoint_haplotypes.word_count();
                std::uint64_t iso_pairs = 0u;
                std::uint64_t allo_pairs = 0u;
                std::uint64_t unknown_pairs = 0u;
                for (std::size_t pair_index = 0u; pair_index < result.explicit_pairs.size();
                     ++pair_index)
                {
                    const CompactPairRecord &pair = result.explicit_pairs[pair_index];
                    const std::size_t first = static_cast<std::size_t>(pair.first_side >> 1u);
                    const std::size_t second = static_cast<std::size_t>(pair.second_side >> 1u);
                    const std::uint64_t first_count = endpoint_haplotypes.count(first);
                    const std::uint64_t second_count = endpoint_haplotypes.count(second);
                    StrengthClass strength = StrengthClass::Unknown;
                    if (first_count != 0u && second_count != 0u)
                    {
                        bool same = first_count == second_count;
                        if (same)
                        {
                            const std::uint64_t *a = endpoint_haplotypes.words(first);
                            const std::uint64_t *b = endpoint_haplotypes.words(second);
                            for (std::size_t word = 0u; word < word_count; ++word)
                            {
                                if (a[word] != b[word])
                                {
                                    same = false;
                                    break;
                                }
                            }
                        }
                        strength = same ? StrengthClass::Iso : StrengthClass::Allo;
                    }
                    result.explicit_pair_strengths[pair_index] = strength;
                    if (strength == StrengthClass::Iso)
                    {
                        ++iso_pairs;
                    }
                    else if (strength == StrengthClass::Allo)
                    {
                        ++allo_pairs;
                    }
                    else
                    {
                        ++unknown_pairs;
                    }
                }

                if (debug_timing)
                {
                    std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_tsv_direct"
                              << " target_nodes=" << target_node_count64
                              << " scanned_paths=" << scanned_paths
                              << " scanned_steps=" << scanned_steps
                              << " endpoint_hits=" << endpoint_hits
                              << " unique_postings=" << unique_postings
                              << " duplicate_postings=" << duplicate_postings
                              << " final_postings=" << final_postings
                              << " explicit_pairs=" << result.explicit_pairs.size()
                              << " iso_pairs=" << iso_pairs << " allo_pairs=" << allo_pairs
                              << " unknown_pairs=" << unknown_pairs << "\n";
                }
                return result;
            }

            std::uint64_t final_postings = 0u;
            std::uint32_t next_profile_id = 0u;
            std::unordered_map<std::uint64_t, std::uint32_t> first_representative_by_hash;
            first_representative_by_hash.reserve(result.endpoints.size() / 4u + 1u);
            std::vector<std::uint32_t> next_representative_same_hash(result.endpoints.size(),
                                                                     no_endpoint32);
            const auto bitset_hash = [&](std::size_t endpoint_id)
            {
                std::uint64_t hash = 1469598103934665603ull;
                hash ^= endpoint_haplotypes.count(endpoint_id) + 0x9e3779b97f4a7c15ull;
                hash *= 1099511628211ull;
                const std::uint64_t *words = endpoint_haplotypes.words(endpoint_id);
                for (std::size_t word = 0u; word < endpoint_haplotypes.word_count(); ++word)
                {
                    hash ^= words[word] + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
                    hash *= 1099511628211ull;
                }
                return hash;
            };
            const auto bitsets_equal = [&](std::size_t left, std::size_t right)
            {
                if (endpoint_haplotypes.count(left) != endpoint_haplotypes.count(right))
                {
                    return false;
                }
                const std::uint64_t *a = endpoint_haplotypes.words(left);
                const std::uint64_t *b = endpoint_haplotypes.words(right);
                for (std::size_t word = 0u; word < endpoint_haplotypes.word_count(); ++word)
                {
                    if (a[word] != b[word])
                        return false;
                }
                return true;
            };
            for (std::size_t endpoint_id = 0u; endpoint_id < result.endpoints.size(); ++endpoint_id)
            {
                CompactEndpointProfile &endpoint = result.endpoints[endpoint_id];
                const std::uint64_t count = endpoint_haplotypes.count(endpoint_id);
                final_postings += count;
                const std::uint64_t hash = bitset_hash(endpoint_id);
                const std::uint32_t endpoint_id32 = static_cast<std::uint32_t>(endpoint_id);
                bool found = false;
                auto found_head = first_representative_by_hash.find(hash);
                if (found_head != first_representative_by_hash.end())
                {
                    for (std::uint32_t representative = found_head->second;
                         representative != no_endpoint32;
                         representative = next_representative_same_hash[representative])
                    {
                        if (bitsets_equal(endpoint_id, representative))
                        {
                            endpoint.presence_profile_id =
                                result.endpoints[representative].presence_profile_id;
                            found = true;
                            break;
                        }
                    }
                }
                if (!found)
                {
                    if (next_profile_id == std::numeric_limits<std::uint32_t>::max())
                    {
                        throw std::length_error("too many haplobubble compact presence profiles");
                    }
                    endpoint.presence_profile_id = next_profile_id++;
                    if (found_head == first_representative_by_hash.end())
                    {
                        first_representative_by_hash.emplace(hash, endpoint_id32);
                    }
                    else
                    {
                        next_representative_same_hash[endpoint_id32] = found_head->second;
                        found_head->second = endpoint_id32;
                    }
                }
                endpoint.presence_compact = true;
                endpoint.presence_count = count;
                endpoint.single_paths.clear();
                endpoint.multivisit_paths.clear();
            }
            std::vector<std::uint32_t>().swap(next_representative_same_hash);
            first_representative_by_hash.clear();
            if (final_postings != unique_postings)
            {
                throw std::logic_error("haplobubble GBZ logical presence posting count mismatch");
            }
            if (debug_timing)
            {
                std::cerr << "[HAPLOBUBBLE_DETAIL] targeted_gbz_presence_scan"
                          << " target_nodes=" << target_node_count64
                          << " scanned_paths=" << scanned_paths
                          << " scanned_steps=" << scanned_steps
                          << " endpoint_hits=" << endpoint_hits
                          << " unique_postings=" << unique_postings
                          << " duplicate_postings=" << duplicate_postings
                          << " final_postings=" << final_postings
                          << " compact_profiles=" << next_profile_id << "\n";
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

        return result;
    }

}
