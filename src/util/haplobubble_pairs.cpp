// Finds the haplobubble candidate pairs, sorts them with the haplotype paths that visit their ends, and writes
// the pair files.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/types.h>
#include <system_error>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "util/haplobubble.hpp"
#include "io/graph_io.hpp"
#include "util/context.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/haplobubble_pairs.hpp"
#include "io/gbz_parser.hpp"
#include "util/safe_files.hpp"
#include "util/haplobubble_spqri_paths.hpp"
#include "util/spqr_partition_strict_reload.hpp"
#include "util/top_view.hpp"
#include "util/all_topology.hpp"
#include "util/spqr_partition_views.hpp"

// Builds and writes the index of bubble candidates and the haplotype paths that visit their ends,
// as text or binary.
namespace haplobubble
{
    namespace
    {

        constexpr std::array<char, 8> k_index_magic{{'B', 'F', 'P', 'A', 'I', 'R', '\0', '\1'}};
        constexpr std::array<char, 8> k_candidates_magic{
            {'B', 'F', 'P', 'C', 'A', 'N', '\0', '\1'}};
        constexpr std::uint8_t k_flag_include_trivial = 1u << 0;
        constexpr std::uint8_t k_flag_include_superbubbles = 1u << 1;
        constexpr std::uint8_t k_flag_include_ultrabubbles = 1u << 2;

        enum class StringReferenceKind : std::uint8_t
        {
            CandidateEndpoint,
            PathEndpoint,
            SourceThread,
        };

        struct StringReference
        {
            std::string_view value;
            std::size_t index = 0;
            StringReferenceKind kind = StringReferenceKind::CandidateEndpoint;
        };

        struct StringRange
        {
            std::size_t begin = 0;
            std::size_t end = 0;
            std::size_t depth = 0;
        };

        std::uint16_t radix_byte(std::string_view value, std::size_t depth)
        {
            if (depth == value.size())
                return 0;
            return static_cast<std::uint16_t>(static_cast<unsigned char>(value[depth])) + 1u;
        }

        // MSD byte radix sort. The work grows with the total string bytes
        void radix_sort_string_references(std::vector<StringReference> &values)
        {
            if (values.size() < 2)
                return;
            std::vector<StringReference> scratch(values.size());
            std::vector<StringRange> pending;
            pending.push_back({0, values.size(), 0});
            while (!pending.empty())
            {
                const StringRange range = pending.back();
                pending.pop_back();
                if (range.end - range.begin < 2)
                    continue;

                std::array<std::size_t, 257> counts{};
                for (std::size_t i = range.begin; i < range.end; ++i)
                {
                    ++counts[radix_byte(values[i].value, range.depth)];
                }
                std::array<std::size_t, 257> offsets{};
                std::size_t offset = range.begin;
                for (std::size_t byte = 0; byte < counts.size(); ++byte)
                {
                    offsets[byte] = offset;
                    offset += counts[byte];
                }
                std::array<std::size_t, 257> next = offsets;
                for (std::size_t i = range.begin; i < range.end; ++i)
                {
                    scratch[next[radix_byte(values[i].value, range.depth)]++] = values[i];
                }
                for (std::size_t i = range.begin; i < range.end; ++i)
                {
                    values[i] = scratch[i];
                }
                for (std::size_t byte = 1; byte < counts.size(); ++byte)
                {
                    if (counts[byte] > 1)
                    {
                        pending.push_back(
                            {offsets[byte], offsets[byte] + counts[byte], range.depth + 1});
                    }
                }
            }
        }

        bool adjacent_equal_strings(const std::vector<StringReference> &values)
        {
            for (std::size_t i = 1; i < values.size(); ++i)
            {
                if (values[i - 1].value == values[i].value)
                    return true;
            }
            return false;
        }

        void validate_name(const std::string &name, const char *what)
        {
            if (name.empty())
            {
                throw std::runtime_error(std::string("haplobubble compact ") + what +
                                         " has an empty node name");
            }
        }

        void validate_candidate(const CandidatePair &candidate)
        {
            validate_name(candidate.first.name, "candidate");
            validate_name(candidate.second.name, "candidate");
            constexpr std::uint8_t known_topologies =
                TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep;
            if (candidate.first.name == candidate.second.name || candidate.topology_mask == 0 ||
                (candidate.topology_mask & ~known_topologies) != 0 ||
                (candidate.nontrivial_topology_mask & ~candidate.topology_mask) != 0)
            {
                throw std::runtime_error("haplobubble compact candidate has an invalid topology");
            }
        }

        void validate_profile(const CompactEndpointProfile &endpoint,
                              std::uint64_t eligible_path_count)
        {
            if (endpoint.presence_compact)
            {
                if (!endpoint.single_paths.empty() || !endpoint.multivisit_paths.empty())
                {
                    throw std::runtime_error(
                        "haplobubble compact presence profile must not materialize postings");
                }
                if (endpoint.presence_count > eligible_path_count)
                {
                    throw std::runtime_error(
                        "haplobubble compact presence profile count exceeds path count");
                }
                return;
            }
            const auto validate_list =
                [&](const std::vector<CompactPathId> &postings, const char *kind)
            {
                std::uint64_t previous = 0;
                for (std::size_t i = 0; i < postings.size(); ++i)
                {
                    const std::uint64_t path = postings[i];
                    if ((i != 0 && path <= previous) || path >= eligible_path_count)
                    {
                        throw std::runtime_error(std::string("haplobubble compact ") + kind +
                                                 " postings are invalid");
                    }
                    previous = path;
                }
            };
            validate_list(endpoint.single_paths, "single-path");
            validate_list(endpoint.multivisit_paths, "multivisit");
            std::size_t single = 0;
            std::size_t multi = 0;
            while (single < endpoint.single_paths.size() &&
                   multi < endpoint.multivisit_paths.size())
            {
                const std::uint64_t left = endpoint.single_paths[single];
                const std::uint64_t right = endpoint.multivisit_paths[multi];
                if (left < right)
                {
                    ++single;
                }
                else if (right < left)
                {
                    ++multi;
                }
                else
                {
                    throw std::runtime_error(
                        "haplobubble compact profile has a path in both visit classes");
                }
            }
        }

        std::uint64_t eligible_path_count(const CompactIndex &index)
        {
            if (index.excluded_path_count > index.path_count)
            {
                throw std::runtime_error("haplobubble compact excluded path count is invalid");
            }
            return index.path_count - index.excluded_path_count;
        }

        void validate_endpoint_table(const std::vector<CompactEndpointProfile> &endpoints)
        {
            std::vector<StringReference> names;
            names.reserve(endpoints.size());
            for (std::size_t i = 0; i < endpoints.size(); ++i)
            {
                validate_name(endpoints[i].name, "endpoint");
                names.push_back({endpoints[i].name, i, StringReferenceKind::CandidateEndpoint});
            }
            radix_sort_string_references(names);
            if (adjacent_equal_strings(names))
            {
                throw std::runtime_error("haplobubble compact endpoint table has duplicate names");
            }
        }

        void validate_selection(CompactSelection selection)
        {
            const std::uint8_t value = static_cast<std::uint8_t>(selection);
            if (value < static_cast<std::uint8_t>(CompactSelection::Iso) ||
                value > static_cast<std::uint8_t>(CompactSelection::Haplo))
            {
                throw std::runtime_error("invalid haplobubble compact selection");
            }
        }

        void validate_pair_record(const CompactPairRecord &pair, std::size_t endpoint_count)
        {
            constexpr std::uint8_t known_topologies =
                TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep;
            const std::uint64_t first = pair.first_side >> 1u;
            const std::uint64_t second = pair.second_side >> 1u;
            if (first >= endpoint_count || second >= endpoint_count || first == second ||
                pair.topology_mask == 0 || (pair.topology_mask & ~known_topologies) != 0 ||
                (pair.nontrivial_topology_mask & ~pair.topology_mask) != 0)
            {
                throw std::runtime_error("haplobubble compact explicit pair is invalid");
            }
        }

        void write_all(std::FILE *output, const void *data, std::size_t size)
        {
            const auto *bytes = static_cast<const unsigned char *>(data);
            while (size != 0)
            {
                const std::size_t written = std::fwrite(bytes, 1, size, output);
                if (written == 0)
                {
                    throw std::runtime_error("failed while writing haplobubble compact index");
                }
                bytes += written;
                size -= written;
            }
        }

        class BufferedFileWriter
        {
          public:
            explicit BufferedFileWriter(std::FILE *output) : output_(output)
            {
                if (output_ == nullptr)
                    throw std::logic_error("null haplobubble compact output");
            }

            void write(const void *data, std::size_t size)
            {
                const auto *bytes = static_cast<const unsigned char *>(data);
                while (size != 0)
                {
                    if (size >= buffer_.size())
                    {
                        flush();
                        write_all(output_, bytes, size);
                        return;
                    }
                    const std::size_t available = buffer_.size() - used_;
                    if (available == 0)
                    {
                        flush();
                        continue;
                    }
                    const std::size_t chunk = std::min(size, available);
                    std::copy_n(bytes, chunk, buffer_.begin() + static_cast<std::ptrdiff_t>(used_));
                    used_ += chunk;
                    bytes += chunk;
                    size -= chunk;
                }
            }

            void flush()
            {
                if (used_ == 0)
                    return;
                write_all(output_, buffer_.data(), used_);
                used_ = 0;
            }

          private:
            std::FILE *output_ = nullptr;
            std::array<unsigned char, 1024u * 1024u> buffer_{};
            std::size_t used_ = 0;
        };

        void write_all(BufferedFileWriter &output, const void *data, std::size_t size)
        {
            output.write(data, size);
        }

        void write_byte(BufferedFileWriter &output, std::uint8_t value)
        {
            write_all(output, &value, 1);
        }

        void write_varuint(BufferedFileWriter &output, std::uint64_t value)
        {
            unsigned char bytes[10];
            std::size_t count = 0;
            while (value >= 0x80u)
            {
                bytes[count++] =
                    static_cast<unsigned char>(static_cast<std::uint8_t>(value) | 0x80u);
                value >>= 7u;
            }
            bytes[count++] = static_cast<unsigned char>(value);
            write_all(output, bytes, count);
        }

        void write_string(BufferedFileWriter &output, std::string_view value)
        {
            write_varuint(output, value.size());
            if (!value.empty())
                write_all(output, value.data(), value.size());
        }

        void write_byte(std::FILE *output, std::uint8_t value)
        {
            write_all(output, &value, 1);
        }

        void write_varuint(std::FILE *output, std::uint64_t value)
        {
            unsigned char bytes[10];
            std::size_t count = 0;
            while (value >= 0x80u)
            {
                bytes[count++] =
                    static_cast<unsigned char>(static_cast<std::uint8_t>(value) | 0x80u);
                value >>= 7u;
            }
            bytes[count++] = static_cast<unsigned char>(value);
            write_all(output, bytes, count);
        }

        void write_string(std::FILE *output, std::string_view value)
        {
            write_varuint(output, value.size());
            if (!value.empty())
                write_all(output, value.data(), value.size());
        }

        void write_stream_byte(std::ostream &output, std::uint8_t value)
        {
            output.put(static_cast<char>(value));
            if (!output)
                throw std::runtime_error("failed while writing haplobubble compact factors");
        }

        void write_stream_varuint(std::ostream &output, std::uint64_t value)
        {
            while (value >= 0x80u)
            {
                write_stream_byte(output, static_cast<std::uint8_t>(value) | 0x80u);
                value >>= 7u;
            }
            write_stream_byte(output, static_cast<std::uint8_t>(value));
        }

        void write_stream_string(std::ostream &output, const std::string &value)
        {
            write_stream_varuint(output, value.size());
            output.write(value.data(), static_cast<std::streamsize>(value.size()));
            if (!output)
                throw std::runtime_error("failed while writing haplobubble compact factors");
        }

        std::uint8_t read_byte(std::istream &input, const char *what)
        {
            const int value = input.get();
            if (value == std::char_traits<char>::eof())
            {
                throw std::runtime_error(std::string("truncated haplobubble compact ") + what);
            }
            return static_cast<std::uint8_t>(value);
        }

        std::uint64_t read_varuint(std::istream &input, const char *what)
        {
            std::uint64_t value = 0;
            for (unsigned shift = 0; shift < 64u; shift += 7u)
            {
                const std::uint8_t byte = read_byte(input, what);
                if (shift == 63u && byte > 1u)
                {
                    throw std::runtime_error(std::string("invalid haplobubble compact ") + what);
                }
                value |= static_cast<std::uint64_t>(byte & 0x7fu) << shift;
                if ((byte & 0x80u) == 0)
                    return value;
            }
            throw std::runtime_error(std::string("invalid haplobubble compact ") + what);
        }

        std::size_t read_size(std::istream &input, const char *what)
        {
            const std::uint64_t value = read_varuint(input, what);
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error(std::string("haplobubble compact ") + what +
                                         " is too large");
            }
            return static_cast<std::size_t>(value);
        }

        std::string read_string(std::istream &input, const char *what)
        {
            const std::size_t size = read_size(input, what);
            std::string value(size, '\0');
            if (size != 0)
                input.read(value.data(), static_cast<std::streamsize>(size));
            if (!input)
                throw std::runtime_error(std::string("truncated haplobubble compact ") + what);
            return value;
        }

        void write_candidates_body(std::ostream &output, const CompactCandidates &candidates)
        {
            write_stream_varuint(output, candidates.snarls.size());
            for (const CompactSnarlClique &clique : candidates.snarls)
            {
                if (clique.endpoints.size() < 2)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl clique has fewer than two endpoints");
                }
                write_stream_byte(output, clique.default_nontrivial ? 1u : 0u);
                write_stream_varuint(output, clique.endpoints.size());
                for (const Endpoint &endpoint : clique.endpoints)
                {
                    validate_name(endpoint.name, "snarl endpoint");
                    write_stream_string(output, endpoint.name);
                    write_stream_byte(output, endpoint.reverse ? 1u : 0u);
                }
                write_stream_varuint(output, clique.trivial_pairs.size());
                for (const auto &pair : clique.trivial_pairs)
                {
                    if (pair.first >= clique.endpoints.size() ||
                        pair.second >= clique.endpoints.size() || pair.first == pair.second)
                    {
                        throw std::runtime_error(
                            "haplobubble compact snarl has an invalid trivial pair");
                    }
                    write_stream_varuint(output, pair.first);
                    write_stream_varuint(output, pair.second);
                }
            }

            write_stream_varuint(output, candidates.explicit_pairs.size());
            for (const CandidatePair &candidate : candidates.explicit_pairs)
            {
                validate_candidate(candidate);
                write_stream_string(output, candidate.first.name);
                write_stream_byte(output, candidate.first.reverse ? 1u : 0u);
                write_stream_string(output, candidate.second.name);
                write_stream_byte(output, candidate.second.reverse ? 1u : 0u);
                write_stream_byte(output, candidate.topology_mask);
                write_stream_byte(output, candidate.nontrivial_topology_mask);
            }
        }

        CompactCandidates read_candidates_body(std::istream &input)
        {
            CompactCandidates result;
            const std::size_t clique_count = read_size(input, "clique count");
            result.snarls.reserve(clique_count);
            for (std::size_t i = 0; i < clique_count; ++i)
            {
                CompactSnarlClique clique;
                const std::uint8_t default_nontrivial = read_byte(input, "clique flag");
                if (default_nontrivial > 1u)
                {
                    throw std::runtime_error("invalid haplobubble compact clique flag");
                }
                clique.default_nontrivial = default_nontrivial != 0;
                const std::size_t endpoint_count = read_size(input, "clique endpoint count");
                if (endpoint_count < 2)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl clique has fewer than two endpoints");
                }
                clique.endpoints.reserve(endpoint_count);
                for (std::size_t j = 0; j < endpoint_count; ++j)
                {
                    Endpoint endpoint;
                    endpoint.name = read_string(input, "clique endpoint name");
                    validate_name(endpoint.name, "snarl endpoint");
                    const std::uint8_t reverse = read_byte(input, "clique endpoint orientation");
                    if (reverse > 1u)
                    {
                        throw std::runtime_error("invalid haplobubble compact clique orientation");
                    }
                    endpoint.reverse = reverse != 0;
                    clique.endpoints.push_back(std::move(endpoint));
                }
                const std::size_t trivial_count = read_size(input, "trivial pair count");
                clique.trivial_pairs.reserve(trivial_count);
                for (std::size_t j = 0; j < trivial_count; ++j)
                {
                    const std::size_t first = read_size(input, "trivial pair endpoint");
                    const std::size_t second = read_size(input, "trivial pair endpoint");
                    if (first >= endpoint_count || second >= endpoint_count || first == second)
                    {
                        throw std::runtime_error("invalid haplobubble compact trivial pair");
                    }
                    clique.trivial_pairs.emplace_back(first, second);
                }
                result.snarls.push_back(std::move(clique));
            }

            const std::size_t pair_count = read_size(input, "explicit pair count");
            result.explicit_pairs.reserve(pair_count);
            for (std::size_t i = 0; i < pair_count; ++i)
            {
                CandidatePair candidate;
                candidate.first.name = read_string(input, "explicit first name");
                const std::uint8_t first_reverse = read_byte(input, "explicit first orientation");
                candidate.second.name = read_string(input, "explicit second name");
                const std::uint8_t second_reverse = read_byte(input, "explicit second orientation");
                if (first_reverse > 1u || second_reverse > 1u)
                {
                    throw std::runtime_error("invalid haplobubble compact explicit orientation");
                }
                candidate.first.reverse = first_reverse != 0;
                candidate.second.reverse = second_reverse != 0;
                candidate.topology_mask = read_byte(input, "explicit topology");
                candidate.nontrivial_topology_mask =
                    read_byte(input, "explicit nontrivial topology");
                validate_candidate(candidate);
                result.explicit_pairs.push_back(std::move(candidate));
            }
            return result;
        }

        void write_magic(std::ostream &output, const std::array<char, 8> &magic)
        {
            output.write(magic.data(), static_cast<std::streamsize>(magic.size()));
            if (!output)
                throw std::runtime_error("failed while writing haplobubble compact factors");
        }

        void read_magic(std::istream &input, const std::array<char, 8> &expected, const char *what)
        {
            std::array<char, 8> found{};
            input.read(found.data(), static_cast<std::streamsize>(found.size()));
            if (!input || found != expected)
            {
                throw std::runtime_error(std::string("invalid ") + what + " header");
            }
        }

        void write_path_list(std::FILE *output, const std::vector<CompactPathId> &paths)
        {
            write_varuint(output, paths.size());
            std::uint64_t previous = 0;
            for (std::size_t i = 0; i < paths.size(); ++i)
            {
                const std::uint64_t path = paths[i];
                if ((i != 0 && path <= previous) || path < previous)
                {
                    throw std::runtime_error("haplobubble compact path postings are not sorted");
                }
                write_varuint(output, i == 0 ? path : path - previous);
                previous = path;
            }
        }

        std::uint64_t pack_side(std::size_t endpoint_id, bool reverse)
        {
            if (endpoint_id > (std::numeric_limits<std::uint64_t>::max() >> 1u))
            {
                throw std::length_error("too many haplobubble compact endpoints");
            }
            return (static_cast<std::uint64_t>(endpoint_id) << 1u) |
                   static_cast<std::uint64_t>(reverse);
        }

        CompactIndex make_compact_index(std::size_t path_count, CompactSelection selection,
                                        bool include_trivial, bool include_superbubbles,
                                        bool include_ultrabubbles)
        {
            CompactIndex result;
            result.selection = selection;
            result.include_trivial = include_trivial;
            result.include_superbubbles = include_superbubbles;
            result.include_ultrabubbles = include_ultrabubbles;
            if (path_count > std::numeric_limits<std::uint64_t>::max())
            {
                throw std::length_error("too many haplobubble compact paths");
            }
            result.path_count = static_cast<std::uint64_t>(path_count);
            return result;
        }

        void resolve_endpoint_names(CompactIndex &result, std::vector<StringReference> &names,
                                    std::vector<std::size_t> &candidate_ids,
                                    std::vector<std::size_t> &path_ids)
        {
            radix_sort_string_references(names);
            for (std::size_t begin = 0; begin < names.size();)
            {
                std::size_t end = begin + 1u;
                while (end < names.size() && names[begin].value == names[end].value)
                    ++end;

                std::size_t source_count = 0u;
                bool is_candidate_endpoint = false;
                for (std::size_t i = begin; i < end; ++i)
                {
                    if (names[i].kind == StringReferenceKind::SourceThread)
                    {
                        ++source_count;
                    }
                    else if (names[i].kind == StringReferenceKind::CandidateEndpoint)
                    {
                        is_candidate_endpoint = true;
                    }
                }
                if (source_count > 1u)
                {
                    throw std::runtime_error(
                        "haplobubble path evidence has duplicate source_thread_id '" +
                        std::string(names[begin].value) + "'");
                }
                if (is_candidate_endpoint)
                {
                    const std::size_t endpoint_id = result.endpoints.size();
                    result.endpoints.push_back({std::string(names[begin].value), {}, {}});
                    for (std::size_t i = begin; i < end; ++i)
                    {
                        if (names[i].kind == StringReferenceKind::CandidateEndpoint)
                        {
                            candidate_ids[names[i].index] = endpoint_id;
                        }
                        else if (names[i].kind == StringReferenceKind::PathEndpoint)
                        {
                            path_ids[names[i].index] = endpoint_id;
                        }
                    }
                }
                begin = end;
            }
        }

        template <class Cliques, class SideAt>
        void append_compact_cliques(CompactIndex &result, const Cliques &sources,
                                    const SideAt &side_at)
        {
            result.snarls.reserve(sources.size());
            for (std::size_t i = 0u; i < sources.size(); ++i)
            {
                const auto &source = sources[i];
                if (source.endpoints.size() < 2u)
                    continue;
                CompactCliqueRecord clique;
                clique.default_nontrivial = source.default_nontrivial;
                clique.sides.reserve(source.endpoints.size());
                for (std::size_t j = 0u; j < source.endpoints.size(); ++j)
                {
                    const auto side = side_at(source, i, j);
                    clique.sides.push_back(pack_side(side.first, side.second));
                }
                clique.trivial_pairs.reserve(source.trivial_pairs.size());
                for (const auto &pair : source.trivial_pairs)
                {
                    if (pair.first >= source.endpoints.size() ||
                        pair.second >= source.endpoints.size() || pair.first == pair.second)
                    {
                        throw std::runtime_error(
                            "haplobubble compact snarl has an invalid trivial pair");
                    }
                    clique.trivial_pairs.emplace_back(pair.first, pair.second);
                }
                result.snarls.push_back(std::move(clique));
            }
        }

        template <class Pairs, class SideAt>
        void append_compact_pairs(CompactIndex &result, const Pairs &sources, const SideAt &side_at)
        {
            result.explicit_pairs.reserve(sources.size());
            std::uint8_t enabled_topologies = TopologySnarl | TopologyTwoSep;
            if (result.include_superbubbles)
                enabled_topologies |= TopologySuperbubble;
            if (result.include_ultrabubbles)
                enabled_topologies |= TopologyUltrabubble;
            const auto side_display_less = [&](std::uint64_t left, std::uint64_t right)
            {
                const std::string &left_name =
                    result.endpoints[static_cast<std::size_t>(left >> 1u)].name;
                const std::string &right_name =
                    result.endpoints[static_cast<std::size_t>(right >> 1u)].name;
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
            for (std::size_t i = 0u; i < sources.size(); ++i)
            {
                const auto &source = sources[i];
                const auto first = side_at(source, i, true);
                const auto second = side_at(source, i, false);
                if (first.first == second.first)
                {
                    throw std::runtime_error(
                        "haplobubble compact candidate has an invalid topology");
                }
                std::uint64_t first_side = pack_side(first.first, first.second);
                std::uint64_t second_side = pack_side(second.first, second.second);
                if (side_display_less(second_side, first_side))
                {
                    std::swap(first_side, second_side);
                }
                result.explicit_pairs.push_back({first_side, second_side, source.topology_mask,
                                                 source.nontrivial_topology_mask});
            }
            if (result.explicit_pairs.size() > 1u)
            {
                const auto endpoint_key = [](const CompactPairRecord &pair)
                {
                    std::uint64_t first = pair.first_side >> 1u;
                    std::uint64_t second = pair.second_side >> 1u;
                    if (second < first)
                        std::swap(first, second);
                    return std::make_pair(first, second);
                };
                std::sort(result.explicit_pairs.begin(), result.explicit_pairs.end(),
                          [&](const CompactPairRecord &left, const CompactPairRecord &right)
                          {
                              const auto left_key = endpoint_key(left);
                              const auto right_key = endpoint_key(right);
                              if (left_key.first != right_key.first)
                              {
                                  return left_key.first < right_key.first;
                              }
                              if (left_key.second != right_key.second)
                              {
                                  return left_key.second < right_key.second;
                              }
                              if (left.topology_mask != right.topology_mask)
                              {
                                  return left.topology_mask < right.topology_mask;
                              }
                              return left.nontrivial_topology_mask < right.nontrivial_topology_mask;
                          });
                std::size_t out = 0u;
                for (const CompactPairRecord &source : result.explicit_pairs)
                {
                    if (out != 0u &&
                        endpoint_key(result.explicit_pairs[out - 1u]) == endpoint_key(source))
                    {
                        CompactPairRecord &destination = result.explicit_pairs[out - 1u];
                        const bool destination_active =
                            (destination.topology_mask & enabled_topologies) != 0u;
                        const bool source_active =
                            (source.topology_mask & enabled_topologies) != 0u;
                        if ((!destination_active && source_active) ||
                            (destination_active == source_active &&
                             pair_display_less(source, destination)))
                        {
                            destination.first_side = source.first_side;
                            destination.second_side = source.second_side;
                        }
                        destination.topology_mask = static_cast<std::uint8_t>(
                            destination.topology_mask | source.topology_mask);
                        destination.nontrivial_topology_mask = static_cast<std::uint8_t>(
                            destination.nontrivial_topology_mask | source.nontrivial_topology_mask);
                    }
                    else
                    {
                        result.explicit_pairs[out++] = source;
                    }
                }
                result.explicit_pairs.resize(out);
            }
        }

        template <class Paths, class StepCount, class EndpointAt>
        void append_path_profiles(CompactIndex &result, const Paths &paths, std::size_t no_endpoint,
                                  const StepCount &step_count, const EndpointAt &endpoint_at)
        {
            std::vector<std::uint8_t> local_counts(result.endpoints.size(), 0u);
            std::vector<std::size_t> touched;
            std::uint64_t posting_path_id = 0u;
            for (std::size_t path_id = 0u; path_id < paths.size(); ++path_id)
            {
                if (!paths[path_id].eligible)
                    continue;
                touched.clear();
                const std::size_t steps = step_count(paths[path_id]);
                const std::size_t touch_bound = std::min(steps, result.endpoints.size());
                if (touched.capacity() < touch_bound)
                    touched.reserve(touch_bound);
                for (std::size_t step = 0u; step < steps; ++step)
                {
                    const std::size_t endpoint_id = endpoint_at(paths[path_id], path_id, step);
                    if (endpoint_id == no_endpoint)
                        continue;
                    std::uint8_t &count = local_counts[endpoint_id];
                    if (count == 0u)
                        touched.push_back(endpoint_id);
                    if (count < 2u)
                        ++count;
                }
                for (const std::size_t endpoint_id : touched)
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
                ++posting_path_id;
            }
        }

        bool parse_canonical_uint64_name_for_dense_index(std::string_view value,
                                                         std::uint64_t &output)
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

        std::size_t dense_numeric_endpoint_lookup(const std::vector<std::uint64_t> &endpoint_values,
                                                  const std::vector<std::uint32_t> &dense_lookup,
                                                  std::uint64_t value, std::size_t no_endpoint)
        {
            constexpr std::uint32_t no_endpoint32 = std::numeric_limits<std::uint32_t>::max();
            if (!dense_lookup.empty())
            {
                if (value >= dense_lookup.size())
                    return no_endpoint;
                const std::uint32_t endpoint = dense_lookup[static_cast<std::size_t>(value)];
                return endpoint == no_endpoint32 ? no_endpoint : static_cast<std::size_t>(endpoint);
            }
            const auto found =
                std::lower_bound(endpoint_values.begin(), endpoint_values.end(), value);
            if (found == endpoint_values.end() || *found != value)
                return no_endpoint;
            return static_cast<std::size_t>(found - endpoint_values.begin());
        }

        CompactIndex build_compact_index_dense_numeric(const CompactEvidence &evidence,
                                                       const CompactIdCandidates &candidates,
                                                       CompactSelection selection,
                                                       bool include_trivial,
                                                       bool include_superbubbles,
                                                       bool include_ultrabubbles)
        {
            if (!evidence.names.empty())
            {
                throw std::runtime_error(
                    "haplobubble dense numeric evidence must not carry a string name table");
            }
            CompactIndex result =
                make_compact_index(evidence.paths.size(), selection, include_trivial,
                                   include_superbubbles, include_ultrabubbles);

            constexpr std::size_t no_endpoint = std::numeric_limits<std::size_t>::max();
            constexpr std::uint32_t no_endpoint32 = std::numeric_limits<std::uint32_t>::max();
            constexpr std::uint64_t k_max_dense_slots = 250000000ull;

            std::vector<std::uint8_t> candidate_name_used(candidates.names.size(), 0u);
            const auto check_candidate_side = [&](const CompactSide &side)
            {
                if (side.name >= candidates.names.size())
                {
                    throw std::runtime_error(
                        "haplobubble compact candidate references an unknown local name");
                }
                candidate_name_used[side.name] = 1u;
            };
            for (const CompactIdSnarlClique &clique : candidates.snarls)
            {
                for (const CompactSide &side : clique.endpoints)
                    check_candidate_side(side);
            }
            constexpr std::uint8_t known_topologies =
                TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep;
            for (const CompactIdPair &pair : candidates.explicit_pairs)
            {
                check_candidate_side(pair.first);
                check_candidate_side(pair.second);
                if (pair.topology_mask == 0u || (pair.topology_mask & ~known_topologies) != 0u ||
                    (pair.nontrivial_topology_mask & ~pair.topology_mask) != 0u)
                {
                    throw std::runtime_error(
                        "haplobubble compact candidate has an invalid topology");
                }
            }

            std::vector<std::uint64_t> candidate_numeric(candidates.names.size(), 0u);
            std::vector<std::uint64_t> endpoint_values;
            endpoint_values.reserve(candidates.names.size());
            for (std::size_t i = 0u; i < candidates.names.size(); ++i)
            {
                validate_name(candidates.names[i], "candidate name table");
                if (candidate_name_used[i] == 0u)
                    continue;
                std::uint64_t value = 0u;
                if (!parse_canonical_uint64_name_for_dense_index(candidates.names[i], value))
                {
                    throw std::runtime_error(
                        "haplobubble dense numeric evidence requires numeric candidate names");
                }
                candidate_numeric[i] = value;
                endpoint_values.push_back(value);
            }
            std::sort(endpoint_values.begin(), endpoint_values.end());
            endpoint_values.erase(std::unique(endpoint_values.begin(), endpoint_values.end()),
                                  endpoint_values.end());
            if (endpoint_values.size() >= static_cast<std::size_t>(no_endpoint32))
            {
                throw std::length_error("too many haplobubble compact endpoints");
            }

            for (const std::uint64_t value : endpoint_values)
            {
                result.endpoints.push_back({std::to_string(value), {}, {}});
            }

            std::vector<std::uint32_t> dense_lookup;
            if (!endpoint_values.empty())
            {
                const std::uint64_t max_value = endpoint_values.back();
                const std::uint64_t dense_slots = max_value + 1u;
                const std::uint64_t endpoint_budget =
                    static_cast<std::uint64_t>(endpoint_values.size()) * 8u + 1000000u;
                if (max_value <
                        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) &&
                    dense_slots <= k_max_dense_slots && dense_slots <= endpoint_budget)
                {
                    dense_lookup.assign(static_cast<std::size_t>(dense_slots), no_endpoint32);
                    for (std::size_t endpoint_id = 0u; endpoint_id < endpoint_values.size();
                         ++endpoint_id)
                    {
                        dense_lookup[static_cast<std::size_t>(endpoint_values[endpoint_id])] =
                            static_cast<std::uint32_t>(endpoint_id);
                    }
                }
            }

            std::vector<std::size_t> candidate_ids(candidates.names.size(), no_endpoint);
            for (std::size_t i = 0u; i < candidates.names.size(); ++i)
            {
                if (candidate_name_used[i] == 0u)
                    continue;
                candidate_ids[i] = dense_numeric_endpoint_lookup(endpoint_values, dense_lookup,
                                                                 candidate_numeric[i], no_endpoint);
                if (candidate_ids[i] == no_endpoint)
                {
                    throw std::logic_error(
                        "haplobubble dense numeric candidate endpoint disappeared");
                }
            }

            append_compact_cliques(
                result, candidates.snarls,
                [&](const CompactIdSnarlClique &source, std::size_t, std::size_t j)
                {
                    const CompactSide &side = source.endpoints[j];
                    return std::make_pair(candidate_ids[side.name], side.reverse);
                });
            append_compact_pairs(result, candidates.explicit_pairs,
                                 [&](const CompactIdPair &source, std::size_t, bool first)
                                 {
                                     const CompactSide &side = first ? source.first : source.second;
                                     return std::make_pair(candidate_ids[side.name], side.reverse);
                                 });

            std::size_t previous_end = 0u;
            for (const CompactEvidencePath &path : evidence.paths)
            {
                if (path.step_begin != previous_end || path.step_end < path.step_begin ||
                    path.step_end > evidence.steps.size())
                {
                    throw std::runtime_error("haplobubble compact path has an invalid step range");
                }
                previous_end = static_cast<std::size_t>(path.step_end);
                if (!path.eligible)
                    ++result.excluded_path_count;
            }
            if (previous_end != evidence.steps.size())
            {
                throw std::runtime_error(
                    "haplobubble compact path ranges do not cover their steps");
            }

            std::vector<std::uint8_t> local_counts(result.endpoints.size(), 0u);
            std::vector<std::size_t> touched;
            std::uint64_t posting_path_id = 0u;
            for (const CompactEvidencePath &path : evidence.paths)
            {
                if (!path.eligible)
                    continue;
                touched.clear();
                const std::size_t step_count =
                    static_cast<std::size_t>(path.step_end - path.step_begin);
                const std::size_t touch_bound = std::min(step_count, result.endpoints.size());
                if (touched.capacity() < touch_bound)
                    touched.reserve(touch_bound);
                for (std::size_t step = 0u; step < step_count; ++step)
                {
                    const NameId name =
                        evidence.steps[static_cast<std::size_t>(path.step_begin) + step];
                    if (static_cast<std::uint64_t>(name) >= evidence.dense_numeric_count)
                    {
                        throw std::runtime_error(
                            "haplobubble compact path step references an unknown local name");
                    }
                    if (evidence.dense_numeric_base > std::numeric_limits<std::uint64_t>::max() -
                                                          static_cast<std::uint64_t>(name))
                    {
                        throw std::overflow_error("haplobubble dense numeric graph name overflow");
                    }
                    const std::uint64_t value =
                        evidence.dense_numeric_base + static_cast<std::uint64_t>(name);
                    const std::size_t endpoint_id = dense_numeric_endpoint_lookup(
                        endpoint_values, dense_lookup, value, no_endpoint);
                    if (endpoint_id == no_endpoint)
                        continue;
                    std::uint8_t &count = local_counts[endpoint_id];
                    if (count == 0u)
                        touched.push_back(endpoint_id);
                    if (count < 2u)
                        ++count;
                }
                for (const std::size_t endpoint_id : touched)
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
                ++posting_path_id;
            }
            return result;
        }

    }

    CompactIndex build_compact_index(const std::vector<EvidencePath> &paths,
                                     const CompactCandidates &candidates,
                                     CompactSelection selection, bool include_trivial,
                                     bool include_superbubbles, bool include_ultrabubbles)
    {
        CompactIndex result = make_compact_index(paths.size(), selection, include_trivial,
                                                 include_superbubbles, include_ultrabubbles);

        constexpr std::size_t no_endpoint = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> snarl_offsets(candidates.snarls.size(), no_endpoint);
        std::vector<std::size_t> explicit_offsets(candidates.explicit_pairs.size(), no_endpoint);
        std::vector<StringReference> names;
        std::size_t candidate_count = 0;
        const auto append_candidate_name = [&](const Endpoint &endpoint)
        {
            validate_name(endpoint.name, "endpoint");
            if (candidate_count == std::numeric_limits<std::size_t>::max())
            {
                throw std::length_error("too many haplobubble compact endpoint occurrences");
            }
            names.push_back(
                {endpoint.name, candidate_count++, StringReferenceKind::CandidateEndpoint});
        };

        for (std::size_t i = 0; i < candidates.snarls.size(); ++i)
        {
            const CompactSnarlClique &source = candidates.snarls[i];
            if (source.endpoints.size() < 2)
                continue;
            snarl_offsets[i] = candidate_count;
            for (const Endpoint &endpoint : source.endpoints)
                append_candidate_name(endpoint);
        }
        for (std::size_t i = 0; i < candidates.explicit_pairs.size(); ++i)
        {
            const CandidatePair &source = candidates.explicit_pairs[i];
            validate_candidate(source);
            explicit_offsets[i] = candidate_count;
            append_candidate_name(source.first);
            append_candidate_name(source.second);
        }

        std::vector<std::size_t> path_offsets(paths.size() + 1u, 0);
        for (std::size_t path_id = 0; path_id < paths.size(); ++path_id)
        {
            const EvidencePath &path = paths[path_id];
            if (path.source_thread_id.empty())
            {
                throw std::runtime_error("haplobubble path evidence has an empty source_thread_id");
            }
            if (path.endpoints.size() >
                std::numeric_limits<std::size_t>::max() - path_offsets[path_id])
            {
                throw std::length_error("too many haplobubble path endpoint occurrences");
            }
            path_offsets[path_id + 1u] = path_offsets[path_id] + path.endpoints.size();
            names.push_back({path.source_thread_id, path_id, StringReferenceKind::SourceThread});
            if (!path.eligible)
            {
                ++result.excluded_path_count;
                continue;
            }
            for (std::size_t step = 0; step < path.endpoints.size(); ++step)
            {
                const Endpoint &endpoint = path.endpoints[step];
                validate_name(endpoint.name, "path endpoint");
                names.push_back({endpoint.name, path_offsets[path_id] + step,
                                 StringReferenceKind::PathEndpoint});
            }
        }

        std::vector<std::size_t> candidate_ids(candidate_count, no_endpoint);
        std::vector<std::size_t> path_endpoint_ids(path_offsets.back(), no_endpoint);
        resolve_endpoint_names(result, names, candidate_ids, path_endpoint_ids);
        append_compact_cliques(result, candidates.snarls,
                               [&](const CompactSnarlClique &source, std::size_t i, std::size_t j) {
                                   return std::make_pair(candidate_ids[snarl_offsets[i] + j],
                                                         source.endpoints[j].reverse);
                               });
        append_compact_pairs(result, candidates.explicit_pairs,
                             [&](const CandidatePair &source, std::size_t i, bool first)
                             {
                                 const std::size_t offset = explicit_offsets[i] + (first ? 0u : 1u);
                                 return std::make_pair(candidate_ids[offset],
                                                       first ? source.first.reverse
                                                             : source.second.reverse);
                             });
        append_path_profiles(
            result, paths, no_endpoint,
            [](const EvidencePath &path) { return path.endpoints.size(); },
            [&](const EvidencePath &, std::size_t path_id, std::size_t step)
            { return path_endpoint_ids[path_offsets[path_id] + step]; });
        return result;
    }

    CompactIndex build_compact_index(const CompactEvidence &evidence,
                                     const CompactIdCandidates &candidates,
                                     CompactSelection selection, bool include_trivial,
                                     bool include_superbubbles, bool include_ultrabubbles)
    {
        if (evidence.dense_numeric_names)
        {
            return build_compact_index_dense_numeric(evidence, candidates, selection,
                                                     include_trivial, include_superbubbles,
                                                     include_ultrabubbles);
        }

        CompactIndex result = make_compact_index(evidence.paths.size(), selection, include_trivial,
                                                 include_superbubbles, include_ultrabubbles);

        constexpr std::size_t no_endpoint = std::numeric_limits<std::size_t>::max();
        std::vector<std::uint8_t> candidate_name_used(candidates.names.size(), 0u);
        const auto check_candidate_side = [&](const CompactSide &side)
        {
            if (side.name >= candidates.names.size())
            {
                throw std::runtime_error(
                    "haplobubble compact candidate references an unknown local name");
            }
            candidate_name_used[side.name] = 1u;
        };
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            for (const CompactSide &side : clique.endpoints)
                check_candidate_side(side);
        }
        constexpr std::uint8_t known_topologies =
            TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep;
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            check_candidate_side(pair.first);
            check_candidate_side(pair.second);
            if (pair.topology_mask == 0u || (pair.topology_mask & ~known_topologies) != 0u ||
                (pair.nontrivial_topology_mask & ~pair.topology_mask) != 0u)
            {
                throw std::runtime_error("haplobubble compact candidate has an invalid topology");
            }
        }

        std::vector<StringReference> names;
        names.reserve(candidates.names.size() + evidence.names.size());
        for (std::size_t i = 0; i < candidates.names.size(); ++i)
        {
            validate_name(candidates.names[i], "candidate name table");
            if (candidate_name_used[i] != 0u)
            {
                names.push_back({candidates.names[i], i, StringReferenceKind::CandidateEndpoint});
            }
        }
        for (std::size_t i = 0; i < evidence.names.size(); ++i)
        {
            validate_name(evidence.names[i], "path name table");
            names.push_back({evidence.names[i], i, StringReferenceKind::PathEndpoint});
        }

        std::vector<std::size_t> candidate_ids(candidates.names.size(), no_endpoint);
        std::vector<std::size_t> evidence_ids(evidence.names.size(), no_endpoint);
        resolve_endpoint_names(result, names, candidate_ids, evidence_ids);
        append_compact_cliques(result, candidates.snarls,
                               [&](const CompactIdSnarlClique &source, std::size_t, std::size_t j)
                               {
                                   const CompactSide &side = source.endpoints[j];
                                   return std::make_pair(candidate_ids[side.name], side.reverse);
                               });
        append_compact_pairs(result, candidates.explicit_pairs,
                             [&](const CompactIdPair &source, std::size_t, bool first)
                             {
                                 const CompactSide &side = first ? source.first : source.second;
                                 return std::make_pair(candidate_ids[side.name], side.reverse);
                             });

        std::size_t previous_end = 0u;
        for (const CompactEvidencePath &path : evidence.paths)
        {
            if (path.step_begin != previous_end || path.step_end < path.step_begin ||
                path.step_end > evidence.steps.size())
            {
                throw std::runtime_error("haplobubble compact path has an invalid step range");
            }
            previous_end = static_cast<std::size_t>(path.step_end);
            if (!path.eligible)
                ++result.excluded_path_count;
        }
        if (previous_end != evidence.steps.size())
        {
            throw std::runtime_error("haplobubble compact path ranges do not cover their steps");
        }

        append_path_profiles(
            result, evidence.paths, no_endpoint, [](const CompactEvidencePath &path)
            { return static_cast<std::size_t>(path.step_end - path.step_begin); },
            [&](const CompactEvidencePath &path, std::size_t, std::size_t step)
            {
                const NameId name =
                    evidence.steps[static_cast<std::size_t>(path.step_begin) + step];
                if (name >= evidence_ids.size())
                {
                    throw std::runtime_error(
                        "haplobubble compact path step references an unknown local name");
                }
                return evidence_ids[name];
            });
        return result;
    }

    bool parse_canonical_uint64_name(std::string_view value, std::uint64_t &output)
    {
        if (value.empty())
            return false;
        if (value.size() > 1u && value.front() == '0')
            return false;
        std::uint64_t result = 0;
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

    void write_uint64_decimal_string(BufferedFileWriter &output, std::uint64_t value)
    {
        unsigned char reversed[20];
        std::size_t count = 0;
        do
        {
            reversed[count++] = static_cast<unsigned char>('0' + (value % 10u));
            value /= 10u;
        } while (value != 0u);

        unsigned char digits[20];
        for (std::size_t i = 0; i < count; ++i)
        {
            digits[i] = reversed[count - 1u - i];
        }
        write_varuint(output, count);
        write_all(output, digits, count);
    }

    bool try_write_compact_index_numeric_dense(BufferedFileWriter &sink,
                                               const CompactEvidence &evidence,
                                               const CompactIdCandidates &candidates,
                                               const std::vector<std::uint8_t> &candidate_name_used,
                                               CompactSelection selection, bool include_trivial,
                                               bool include_superbubbles, bool include_ultrabubbles)
    {
        constexpr std::uint32_t no_endpoint32 = std::numeric_limits<std::uint32_t>::max();
        constexpr std::uint64_t k_max_dense_slots = 250000000ull;

        std::vector<std::uint64_t> candidate_numeric(candidates.names.size(), 0u);
        std::vector<std::uint64_t> endpoint_values;
        endpoint_values.reserve(candidates.names.size());
        for (std::size_t i = 0; i < candidates.names.size(); ++i)
        {
            validate_name(candidates.names[i], "candidate name table");
            if (candidate_name_used[i] == 0u)
                continue;
            std::uint64_t value = 0;
            if (!parse_canonical_uint64_name(candidates.names[i], value))
                return false;
            candidate_numeric[i] = value;
            endpoint_values.push_back(value);
        }
        if (endpoint_values.empty())
            return false;

        std::sort(endpoint_values.begin(), endpoint_values.end());
        endpoint_values.erase(std::unique(endpoint_values.begin(), endpoint_values.end()),
                              endpoint_values.end());
        if (endpoint_values.size() >= static_cast<std::size_t>(no_endpoint32))
        {
            return false;
        }

        const std::uint64_t max_value = endpoint_values.back();
        if (max_value >= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            return false;
        }
        const std::uint64_t dense_slots = max_value + 1u;
        const std::uint64_t endpoint_budget =
            static_cast<std::uint64_t>(endpoint_values.size()) * 8u + 1000000u;
        if (dense_slots > k_max_dense_slots || dense_slots > endpoint_budget)
        {
            return false;
        }

        std::vector<std::uint32_t> numeric_to_endpoint(static_cast<std::size_t>(dense_slots),
                                                       no_endpoint32);
        for (std::size_t endpoint_id = 0; endpoint_id < endpoint_values.size(); ++endpoint_id)
        {
            numeric_to_endpoint[static_cast<std::size_t>(endpoint_values[endpoint_id])] =
                static_cast<std::uint32_t>(endpoint_id);
        }

        std::vector<std::uint32_t> candidate_ids(candidates.names.size(), no_endpoint32);
        for (std::size_t i = 0; i < candidates.names.size(); ++i)
        {
            if (candidate_name_used[i] == 0u)
                continue;
            const std::uint64_t value = candidate_numeric[i];
            if (value >= dense_slots)
                return false;
            const std::uint32_t endpoint_id = numeric_to_endpoint[static_cast<std::size_t>(value)];
            if (endpoint_id == no_endpoint32)
                return false;
            candidate_ids[i] = endpoint_id;
        }
        candidate_numeric.clear();
        candidate_numeric.shrink_to_fit();

        std::vector<std::uint32_t> evidence_ids;
        if (!evidence.dense_numeric_names)
        {
            evidence_ids.assign(evidence.names.size(), no_endpoint32);
            for (std::size_t i = 0; i < evidence.names.size(); ++i)
            {
                validate_name(evidence.names[i], "path name table");
                std::uint64_t value = 0;
                if (!parse_canonical_uint64_name(evidence.names[i], value))
                    return false;
                if (value < dense_slots)
                {
                    evidence_ids[i] = numeric_to_endpoint[static_cast<std::size_t>(value)];
                }
            }
        }
        else
        {
            if (evidence.dense_numeric_count >
                static_cast<std::uint64_t>(std::numeric_limits<NameId>::max()) + 1u)
            {
                throw std::length_error("too many dense numeric haplobubble evidence names");
            }
            if (!evidence.names.empty())
                return false;
        }

        std::uint64_t excluded_path_count = 0;
        std::size_t previous_end = 0u;
        for (const CompactEvidencePath &path : evidence.paths)
        {
            if (path.step_begin != previous_end || path.step_end < path.step_begin ||
                path.step_end > evidence.steps.size())
            {
                throw std::runtime_error("haplobubble compact path has an invalid step range");
            }
            previous_end = static_cast<std::size_t>(path.step_end);
            if (!path.eligible)
                ++excluded_path_count;
        }
        if (previous_end != evidence.steps.size())
        {
            throw std::runtime_error("haplobubble compact path ranges do not cover their steps");
        }
        if (excluded_path_count > evidence.paths.size())
        {
            throw std::runtime_error("haplobubble compact excluded path count is invalid");
        }
        const std::uint64_t eligible_count =
            static_cast<std::uint64_t>(evidence.paths.size()) - excluded_path_count;

        const std::size_t endpoint_count = endpoint_values.size();
        std::vector<std::uint8_t> local_counts(endpoint_count, 0u);
        std::vector<std::uint32_t> touched;
        std::vector<std::uint64_t> single_counts(endpoint_count, 0u);
        std::vector<std::uint64_t> multi_counts(endpoint_count, 0u);

        const auto visit_profiles = [&](auto &&observe)
        {
            std::uint64_t posting_path_id = 0u;
            for (const CompactEvidencePath &path : evidence.paths)
            {
                if (!path.eligible)
                    continue;
                touched.clear();
                const std::size_t step_count =
                    static_cast<std::size_t>(path.step_end - path.step_begin);
                const std::size_t touch_bound = std::min(step_count, endpoint_count);
                if (touched.capacity() < touch_bound)
                    touched.reserve(touch_bound);
                for (std::size_t step = 0u; step < step_count; ++step)
                {
                    const NameId name =
                        evidence.steps[static_cast<std::size_t>(path.step_begin) + step];
                    std::uint32_t endpoint_id = no_endpoint32;
                    if (evidence.dense_numeric_names)
                    {
                        if (static_cast<std::uint64_t>(name) >= evidence.dense_numeric_count)
                        {
                            throw std::runtime_error(
                                "haplobubble compact path step references an unknown local name");
                        }
                        const std::uint64_t value =
                            evidence.dense_numeric_base + static_cast<std::uint64_t>(name);
                        if (value < dense_slots)
                        {
                            endpoint_id = numeric_to_endpoint[static_cast<std::size_t>(value)];
                        }
                    }
                    else
                    {
                        if (name >= evidence_ids.size())
                        {
                            throw std::runtime_error(
                                "haplobubble compact path step references an unknown local name");
                        }
                        endpoint_id = evidence_ids[name];
                    }
                    if (endpoint_id == no_endpoint32)
                        continue;
                    std::uint8_t &count = local_counts[endpoint_id];
                    if (count == 0u)
                        touched.push_back(endpoint_id);
                    if (count < 2u)
                        ++count;
                }
                for (const std::uint32_t endpoint_id : touched)
                {
                    observe(static_cast<std::size_t>(endpoint_id), local_counts[endpoint_id],
                            posting_path_id);
                    local_counts[endpoint_id] = 0u;
                }
                ++posting_path_id;
            }
        };

        visit_profiles(
            [&](std::size_t endpoint_id, std::uint8_t count, std::uint64_t)
            {
                if (count == 1u)
                {
                    ++single_counts[endpoint_id];
                }
                else
                {
                    ++multi_counts[endpoint_id];
                }
            });

        std::vector<std::uint64_t> single_offsets(endpoint_count + 1u, 0u);
        std::vector<std::uint64_t> multi_offsets(endpoint_count + 1u, 0u);
        for (std::size_t i = 0; i < endpoint_count; ++i)
        {
            single_offsets[i + 1u] = single_offsets[i] + single_counts[i];
            multi_offsets[i + 1u] = multi_offsets[i] + multi_counts[i];
        }
        single_counts.clear();
        single_counts.shrink_to_fit();
        multi_counts.clear();
        multi_counts.shrink_to_fit();

        write_all(sink, k_index_magic.data(), k_index_magic.size());
        write_byte(sink, static_cast<std::uint8_t>(selection));
        std::uint8_t flags = 0;
        if (include_trivial)
            flags |= k_flag_include_trivial;
        if (include_superbubbles)
            flags |= k_flag_include_superbubbles;
        if (include_ultrabubbles)
            flags |= k_flag_include_ultrabubbles;
        write_byte(sink, flags);
        write_varuint(sink, excluded_path_count);
        write_varuint(sink, evidence.paths.size());

        const auto write_profiles_with_posting_type = [&](auto posting_zero)
        {
            using PostingId = decltype(posting_zero);
            const std::uint64_t posting_max =
                static_cast<std::uint64_t>(std::numeric_limits<PostingId>::max());
            if (eligible_count != 0u && eligible_count - 1u > posting_max)
            {
                throw std::logic_error("haplobubble compact posting type is too small");
            }

            std::vector<PostingId> single_paths(static_cast<std::size_t>(single_offsets.back()));
            std::vector<PostingId> multi_paths(static_cast<std::size_t>(multi_offsets.back()));
            visit_profiles(
                [&](std::size_t endpoint_id, std::uint8_t count, std::uint64_t posting_path_id)
                {
                    if (count == 1u)
                    {
                        single_paths[static_cast<std::size_t>(single_offsets[endpoint_id]++)] =
                            static_cast<PostingId>(posting_path_id);
                    }
                    else
                    {
                        multi_paths[static_cast<std::size_t>(multi_offsets[endpoint_id]++)] =
                            static_cast<PostingId>(posting_path_id);
                    }
                });
            for (std::size_t i = endpoint_count; i > 0u; --i)
            {
                single_offsets[i] = single_offsets[i - 1u];
                multi_offsets[i] = multi_offsets[i - 1u];
            }
            single_offsets[0] = 0u;
            multi_offsets[0] = 0u;

            const auto write_path_range =
                [&](const auto &paths, std::uint64_t begin, std::uint64_t end)
            {
                write_varuint(sink, end - begin);
                std::uint64_t previous = 0;
                for (std::uint64_t offset = begin; offset < end; ++offset)
                {
                    const std::uint64_t path =
                        static_cast<std::uint64_t>(paths[static_cast<std::size_t>(offset)]);
                    if ((offset != begin && path <= previous) || path >= eligible_count)
                    {
                        throw std::runtime_error("haplobubble compact path postings are invalid");
                    }
                    write_varuint(sink, offset == begin ? path : path - previous);
                    previous = path;
                }
            };

            write_varuint(sink, endpoint_count);
            for (std::size_t endpoint_id = 0; endpoint_id < endpoint_count; ++endpoint_id)
            {
                write_uint64_decimal_string(sink, endpoint_values[endpoint_id]);
                write_path_range(single_paths, single_offsets[endpoint_id],
                                 single_offsets[endpoint_id + 1u]);
                write_path_range(multi_paths, multi_offsets[endpoint_id],
                                 multi_offsets[endpoint_id + 1u]);
            }
        };

        if (eligible_count <=
            static_cast<std::uint64_t>(std::numeric_limits<std::uint8_t>::max()) + 1u)
        {
            write_profiles_with_posting_type(std::uint8_t{0});
        }
        else if (eligible_count <=
                 static_cast<std::uint64_t>(std::numeric_limits<std::uint16_t>::max()) + 1u)
        {
            write_profiles_with_posting_type(std::uint16_t{0});
        }
        else if (eligible_count <=
                 static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1u)
        {
            write_profiles_with_posting_type(std::uint32_t{0});
        }
        else
        {
            write_profiles_with_posting_type(std::uint64_t{0});
        }

        numeric_to_endpoint.clear();
        numeric_to_endpoint.shrink_to_fit();
        endpoint_values.clear();
        endpoint_values.shrink_to_fit();
        single_offsets.clear();
        single_offsets.shrink_to_fit();
        multi_offsets.clear();
        multi_offsets.shrink_to_fit();

        std::size_t clique_count = 0u;
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            if (clique.endpoints.size() >= 2u)
                ++clique_count;
        }
        write_varuint(sink, clique_count);
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            if (clique.endpoints.size() < 2u)
                continue;
            write_byte(sink, clique.default_nontrivial ? 1u : 0u);
            write_varuint(sink, clique.endpoints.size());
            for (const CompactSide &side : clique.endpoints)
            {
                const std::uint32_t endpoint_id = candidate_ids[side.name];
                if (endpoint_id == no_endpoint32)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl references an unresolved endpoint");
                }
                write_varuint(sink, pack_side(endpoint_id, side.reverse));
            }
            write_varuint(sink, clique.trivial_pairs.size());
            for (const auto &pair : clique.trivial_pairs)
            {
                if (pair.first >= clique.endpoints.size() ||
                    pair.second >= clique.endpoints.size() || pair.first == pair.second)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl has an invalid trivial pair");
                }
                write_varuint(sink, pair.first);
                write_varuint(sink, pair.second);
            }
        }

        std::size_t pair_count = 0u;
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            const std::uint32_t first = candidate_ids[pair.first.name];
            const std::uint32_t second = candidate_ids[pair.second.name];
            if (first != no_endpoint32 && second != no_endpoint32 && first != second)
            {
                ++pair_count;
            }
        }
        write_varuint(sink, pair_count);
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            const std::uint32_t first = candidate_ids[pair.first.name];
            const std::uint32_t second = candidate_ids[pair.second.name];
            if (first == no_endpoint32 || second == no_endpoint32 || first == second)
                continue;
            write_varuint(sink, pack_side(first, pair.first.reverse));
            write_varuint(sink, pack_side(second, pair.second.reverse));
            write_byte(sink, pair.topology_mask);
            write_byte(sink, pair.nontrivial_topology_mask);
        }

        sink.flush();
        return true;
    }

    void write_compact_index(std::FILE *output, const CompactEvidence &evidence,
                             const CompactIdCandidates &candidates, CompactSelection selection,
                             bool include_trivial, bool include_superbubbles,
                             bool include_ultrabubbles)
    {
        if (output == nullptr)
            throw std::logic_error("null haplobubble compact output");
        validate_selection(selection);
        BufferedFileWriter sink(output);

        constexpr std::size_t no_endpoint = std::numeric_limits<std::size_t>::max();
        std::vector<std::uint8_t> candidate_name_used(candidates.names.size(), 0u);
        const auto check_candidate_side = [&](const CompactSide &side)
        {
            if (side.name >= candidates.names.size())
            {
                throw std::runtime_error(
                    "haplobubble compact candidate references an unknown local name");
            }
            candidate_name_used[side.name] = 1u;
        };
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            for (const CompactSide &side : clique.endpoints)
                check_candidate_side(side);
        }
        constexpr std::uint8_t known_topologies =
            TopologySnarl | TopologySuperbubble | TopologyUltrabubble | TopologyTwoSep;
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            check_candidate_side(pair.first);
            check_candidate_side(pair.second);
            if (pair.topology_mask == 0u || (pair.topology_mask & ~known_topologies) != 0u ||
                (pair.nontrivial_topology_mask & ~pair.topology_mask) != 0u)
            {
                throw std::runtime_error("haplobubble compact candidate has an invalid topology");
            }
        }

        if (try_write_compact_index_numeric_dense(sink, evidence, candidates, candidate_name_used,
                                                  selection, include_trivial, include_superbubbles,
                                                  include_ultrabubbles))
        {
            return;
        }
        if (evidence.dense_numeric_names)
        {
            throw std::runtime_error(
                "haplobubble dense numeric evidence could not use the numeric compact writer");
        }

        std::vector<StringReference> names;
        names.reserve(candidates.names.size() + evidence.names.size());
        for (std::size_t i = 0; i < candidates.names.size(); ++i)
        {
            validate_name(candidates.names[i], "candidate name table");
            if (candidate_name_used[i] != 0u)
            {
                names.push_back({candidates.names[i], i, StringReferenceKind::CandidateEndpoint});
            }
        }
        for (std::size_t i = 0; i < evidence.names.size(); ++i)
        {
            validate_name(evidence.names[i], "path name table");
            names.push_back({evidence.names[i], i, StringReferenceKind::PathEndpoint});
        }

        std::vector<std::size_t> candidate_ids(candidates.names.size(), no_endpoint);
        std::vector<std::size_t> evidence_ids(evidence.names.size(), no_endpoint);
        std::vector<std::string_view> endpoint_names;
        radix_sort_string_references(names);
        for (std::size_t begin = 0; begin < names.size();)
        {
            std::size_t end = begin + 1u;
            while (end < names.size() && names[begin].value == names[end].value)
                ++end;
            bool is_candidate_endpoint = false;
            for (std::size_t i = begin; i < end; ++i)
            {
                if (names[i].kind == StringReferenceKind::CandidateEndpoint)
                {
                    is_candidate_endpoint = true;
                    break;
                }
            }
            if (is_candidate_endpoint)
            {
                const std::size_t endpoint_id = endpoint_names.size();
                endpoint_names.emplace_back(names[begin].value);
                for (std::size_t i = begin; i < end; ++i)
                {
                    if (names[i].kind == StringReferenceKind::CandidateEndpoint)
                    {
                        candidate_ids[names[i].index] = endpoint_id;
                    }
                    else if (names[i].kind == StringReferenceKind::PathEndpoint)
                    {
                        evidence_ids[names[i].index] = endpoint_id;
                    }
                }
            }
            begin = end;
        }
        names.clear();
        names.shrink_to_fit();

        std::uint64_t excluded_path_count = 0;
        std::size_t previous_end = 0u;
        for (const CompactEvidencePath &path : evidence.paths)
        {
            if (path.step_begin != previous_end || path.step_end < path.step_begin ||
                path.step_end > evidence.steps.size())
            {
                throw std::runtime_error("haplobubble compact path has an invalid step range");
            }
            previous_end = static_cast<std::size_t>(path.step_end);
            if (!path.eligible)
                ++excluded_path_count;
        }
        if (previous_end != evidence.steps.size())
        {
            throw std::runtime_error("haplobubble compact path ranges do not cover their steps");
        }
        if (excluded_path_count > evidence.paths.size())
        {
            throw std::runtime_error("haplobubble compact excluded path count is invalid");
        }
        const std::uint64_t eligible_count =
            static_cast<std::uint64_t>(evidence.paths.size()) - excluded_path_count;

        const std::size_t endpoint_count = endpoint_names.size();
        std::vector<std::uint8_t> local_counts(endpoint_count, 0u);
        std::vector<std::size_t> touched;
        std::vector<std::uint64_t> single_counts(endpoint_count, 0u);
        std::vector<std::uint64_t> multi_counts(endpoint_count, 0u);

        const auto visit_profiles = [&](auto &&observe)
        {
            std::uint64_t posting_path_id = 0u;
            for (const CompactEvidencePath &path : evidence.paths)
            {
                if (!path.eligible)
                    continue;
                touched.clear();
                const std::size_t step_count =
                    static_cast<std::size_t>(path.step_end - path.step_begin);
                const std::size_t touch_bound = std::min(step_count, endpoint_count);
                if (touched.capacity() < touch_bound)
                    touched.reserve(touch_bound);
                for (std::size_t step = 0u; step < step_count; ++step)
                {
                    const NameId name =
                        evidence.steps[static_cast<std::size_t>(path.step_begin) + step];
                    if (name >= evidence_ids.size())
                    {
                        throw std::runtime_error(
                            "haplobubble compact path step references an unknown local name");
                    }
                    const std::size_t endpoint_id = evidence_ids[name];
                    if (endpoint_id == no_endpoint)
                        continue;
                    std::uint8_t &count = local_counts[endpoint_id];
                    if (count == 0u)
                        touched.push_back(endpoint_id);
                    if (count < 2u)
                        ++count;
                }
                for (const std::size_t endpoint_id : touched)
                {
                    observe(endpoint_id, local_counts[endpoint_id], posting_path_id);
                    local_counts[endpoint_id] = 0u;
                }
                ++posting_path_id;
            }
        };

        visit_profiles(
            [&](std::size_t endpoint_id, std::uint8_t count, std::uint64_t)
            {
                if (count == 1u)
                {
                    ++single_counts[endpoint_id];
                }
                else
                {
                    ++multi_counts[endpoint_id];
                }
            });

        std::vector<std::uint64_t> single_offsets(endpoint_count + 1u, 0u);
        std::vector<std::uint64_t> multi_offsets(endpoint_count + 1u, 0u);
        for (std::size_t i = 0; i < endpoint_count; ++i)
        {
            single_offsets[i + 1u] = single_offsets[i] + single_counts[i];
            multi_offsets[i + 1u] = multi_offsets[i] + multi_counts[i];
        }
        single_counts.clear();
        single_counts.shrink_to_fit();
        multi_counts.clear();
        multi_counts.shrink_to_fit();

        write_all(sink, k_index_magic.data(), k_index_magic.size());
        write_byte(sink, static_cast<std::uint8_t>(selection));
        std::uint8_t flags = 0;
        if (include_trivial)
            flags |= k_flag_include_trivial;
        if (include_superbubbles)
            flags |= k_flag_include_superbubbles;
        if (include_ultrabubbles)
            flags |= k_flag_include_ultrabubbles;
        write_byte(sink, flags);
        write_varuint(sink, excluded_path_count);
        write_varuint(sink, evidence.paths.size());

        const auto write_profiles_with_posting_type = [&](auto posting_zero)
        {
            using PostingId = decltype(posting_zero);
            const std::uint64_t posting_max =
                static_cast<std::uint64_t>(std::numeric_limits<PostingId>::max());
            if (eligible_count != 0u && eligible_count - 1u > posting_max)
            {
                throw std::logic_error("haplobubble compact posting type is too small");
            }

            std::vector<PostingId> single_paths(static_cast<std::size_t>(single_offsets.back()));
            std::vector<PostingId> multi_paths(static_cast<std::size_t>(multi_offsets.back()));
            // Use the prefix arrays as write positions while filling, then shift them back to the starts
            visit_profiles(
                [&](std::size_t endpoint_id, std::uint8_t count, std::uint64_t posting_path_id)
                {
                    if (count == 1u)
                    {
                        single_paths[static_cast<std::size_t>(single_offsets[endpoint_id]++)] =
                            static_cast<PostingId>(posting_path_id);
                    }
                    else
                    {
                        multi_paths[static_cast<std::size_t>(multi_offsets[endpoint_id]++)] =
                            static_cast<PostingId>(posting_path_id);
                    }
                });
            for (std::size_t i = endpoint_count; i > 0u; --i)
            {
                single_offsets[i] = single_offsets[i - 1u];
                multi_offsets[i] = multi_offsets[i - 1u];
            }
            single_offsets[0] = 0u;
            multi_offsets[0] = 0u;

            const auto write_path_range =
                [&](const auto &paths, std::uint64_t begin, std::uint64_t end)
            {
                write_varuint(sink, end - begin);
                std::uint64_t previous = 0;
                for (std::uint64_t offset = begin; offset < end; ++offset)
                {
                    const std::uint64_t path =
                        static_cast<std::uint64_t>(paths[static_cast<std::size_t>(offset)]);
                    if ((offset != begin && path <= previous) || path >= eligible_count)
                    {
                        throw std::runtime_error("haplobubble compact path postings are invalid");
                    }
                    write_varuint(sink, offset == begin ? path : path - previous);
                    previous = path;
                }
            };

            write_varuint(sink, endpoint_count);
            for (std::size_t endpoint_id = 0; endpoint_id < endpoint_count; ++endpoint_id)
            {
                write_string(sink, endpoint_names[endpoint_id]);
                write_path_range(single_paths, single_offsets[endpoint_id],
                                 single_offsets[endpoint_id + 1u]);
                write_path_range(multi_paths, multi_offsets[endpoint_id],
                                 multi_offsets[endpoint_id + 1u]);
            }
        };

        if (eligible_count <=
            static_cast<std::uint64_t>(std::numeric_limits<std::uint8_t>::max()) + 1u)
        {
            write_profiles_with_posting_type(std::uint8_t{0});
        }
        else if (eligible_count <=
                 static_cast<std::uint64_t>(std::numeric_limits<std::uint16_t>::max()) + 1u)
        {
            write_profiles_with_posting_type(std::uint16_t{0});
        }
        else if (eligible_count <=
                 static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1u)
        {
            write_profiles_with_posting_type(std::uint32_t{0});
        }
        else
        {
            write_profiles_with_posting_type(std::uint64_t{0});
        }

        endpoint_names.clear();
        endpoint_names.shrink_to_fit();
        single_offsets.clear();
        single_offsets.shrink_to_fit();
        multi_offsets.clear();
        multi_offsets.shrink_to_fit();

        std::size_t clique_count = 0u;
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            if (clique.endpoints.size() >= 2u)
                ++clique_count;
        }
        write_varuint(sink, clique_count);
        for (const CompactIdSnarlClique &clique : candidates.snarls)
        {
            if (clique.endpoints.size() < 2u)
                continue;
            write_byte(sink, clique.default_nontrivial ? 1u : 0u);
            write_varuint(sink, clique.endpoints.size());
            for (const CompactSide &side : clique.endpoints)
            {
                const std::size_t endpoint_id = candidate_ids[side.name];
                if (endpoint_id == no_endpoint)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl references an unresolved endpoint");
                }
                write_varuint(sink, pack_side(endpoint_id, side.reverse));
            }
            write_varuint(sink, clique.trivial_pairs.size());
            for (const auto &pair : clique.trivial_pairs)
            {
                if (pair.first >= clique.endpoints.size() ||
                    pair.second >= clique.endpoints.size() || pair.first == pair.second)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl has an invalid trivial pair");
                }
                write_varuint(sink, pair.first);
                write_varuint(sink, pair.second);
            }
        }

        std::size_t pair_count = 0u;
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            const std::size_t first = candidate_ids[pair.first.name];
            const std::size_t second = candidate_ids[pair.second.name];
            if (first != no_endpoint && second != no_endpoint && first != second)
            {
                ++pair_count;
            }
        }
        write_varuint(sink, pair_count);
        for (const CompactIdPair &pair : candidates.explicit_pairs)
        {
            const std::size_t first = candidate_ids[pair.first.name];
            const std::size_t second = candidate_ids[pair.second.name];
            if (first == no_endpoint || second == no_endpoint || first == second)
                continue;
            write_varuint(sink, pack_side(first, pair.first.reverse));
            write_varuint(sink, pack_side(second, pair.second.reverse));
            write_byte(sink, pair.topology_mask);
            write_byte(sink, pair.nontrivial_topology_mask);
        }

        sink.flush();
    }

    void append_compact_candidates(CompactCandidates &destination, CompactCandidates &&source)
    {
        destination.snarls.insert(destination.snarls.end(),
                                  std::make_move_iterator(source.snarls.begin()),
                                  std::make_move_iterator(source.snarls.end()));
        destination.explicit_pairs.insert(destination.explicit_pairs.end(),
                                          std::make_move_iterator(source.explicit_pairs.begin()),
                                          std::make_move_iterator(source.explicit_pairs.end()));
    }

    void write_compact_index(std::FILE *output, const CompactIndex &index)
    {
        if (output == nullptr)
            throw std::logic_error("null haplobubble compact output");
        validate_selection(index.selection);
        if (!index.explicit_pair_strengths.empty())
        {
            throw std::runtime_error(
                "haplobubble explicit pair strengths are TSV-only and cannot be serialized");
        }
        if (std::any_of(index.endpoints.begin(), index.endpoints.end(),
                        [](const CompactEndpointProfile &endpoint)
                        { return endpoint.presence_compact; }))
        {
            throw std::runtime_error(
                "haplobubble compact presence profiles are TSV-only and cannot be serialized");
        }
        const std::uint64_t eligible_count = eligible_path_count(index);
        validate_endpoint_table(index.endpoints);
        for (const CompactEndpointProfile &endpoint : index.endpoints)
        {
            validate_profile(endpoint, eligible_count);
        }
        for (const CompactCliqueRecord &clique : index.snarls)
        {
            if (clique.sides.size() < 2)
            {
                throw std::runtime_error(
                    "haplobubble compact snarl clique has fewer than two endpoints");
            }
            for (const std::uint64_t side : clique.sides)
            {
                if ((side >> 1u) >= index.endpoints.size())
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl references an unknown endpoint");
                }
            }
            for (const auto &pair : clique.trivial_pairs)
            {
                if (pair.first >= clique.sides.size() || pair.second >= clique.sides.size() ||
                    pair.first == pair.second)
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl has an invalid trivial pair");
                }
            }
        }
        for (const CompactPairRecord &pair : index.explicit_pairs)
        {
            validate_pair_record(pair, index.endpoints.size());
        }

        write_all(output, k_index_magic.data(), k_index_magic.size());
        write_byte(output, static_cast<std::uint8_t>(index.selection));
        std::uint8_t flags = 0;
        if (index.include_trivial)
            flags |= k_flag_include_trivial;
        if (index.include_superbubbles)
            flags |= k_flag_include_superbubbles;
        if (index.include_ultrabubbles)
            flags |= k_flag_include_ultrabubbles;
        write_byte(output, flags);
        write_varuint(output, index.excluded_path_count);
        write_varuint(output, index.path_count);

        write_varuint(output, index.endpoints.size());
        for (const CompactEndpointProfile &endpoint : index.endpoints)
        {
            write_string(output, endpoint.name);
            write_path_list(output, endpoint.single_paths);
            write_path_list(output, endpoint.multivisit_paths);
        }

        write_varuint(output, index.snarls.size());
        for (const CompactCliqueRecord &clique : index.snarls)
        {
            write_byte(output, clique.default_nontrivial ? 1u : 0u);
            write_varuint(output, clique.sides.size());
            for (const std::uint64_t side : clique.sides)
            {
                write_varuint(output, side);
            }
            write_varuint(output, clique.trivial_pairs.size());
            for (const auto &pair : clique.trivial_pairs)
            {
                write_varuint(output, pair.first);
                write_varuint(output, pair.second);
            }
        }

        write_varuint(output, index.explicit_pairs.size());
        for (const CompactPairRecord &pair : index.explicit_pairs)
        {
            write_varuint(output, pair.first_side);
            write_varuint(output, pair.second_side);
            write_byte(output, pair.topology_mask);
            write_byte(output, pair.nontrivial_topology_mask);
        }
    }

    namespace
    {

        struct TsvIntersectionCounts
        {
            std::size_t n11 = 0;
            std::size_t n12 = 0;
            std::size_t n21 = 0;
            std::size_t n22 = 0;
        };

        struct TsvPairKey
        {
            std::size_t first = 0;
            std::size_t second = 0;

            bool operator==(const TsvPairKey &other) const noexcept
            {
                return first == other.first && second == other.second;
            }
        };

        struct TsvPairKeyHash
        {
            std::size_t operator()(const TsvPairKey &key) const noexcept
            {
                return key.first ^
                       (key.second + 0x9e3779b97f4a7c15ull + (key.first << 6u) + (key.first >> 2u));
            }
        };

        struct TsvProfileInfo
        {
            std::size_t representative = 0;
            std::size_t endpoint_count = 0;
        };

        void tsv_write_all(std::FILE *output, const char *data, std::size_t size)
        {
            while (size != 0u)
            {
                const std::size_t written = std::fwrite(data, 1u, size, output);
                if (written == 0u)
                {
                    throw std::runtime_error("failed while writing haplobubble TSV output");
                }
                data += written;
                size -= written;
            }
        }

        void tsv_write_literal(std::FILE *output, const char *value)
        {
            std::fputs(value, output);
            if (std::ferror(output))
            {
                throw std::runtime_error("failed while writing haplobubble TSV output");
            }
        }

        void tsv_append_field(std::string &row, const std::string &value)
        {
            for (char ch : value)
            {
                if (ch == '\t')
                {
                    row += "\\t";
                }
                else if (ch == '\n')
                {
                    row += "\\n";
                }
                else if (ch == '\r')
                {
                    row += "\\r";
                }
                else if (ch == '\\')
                {
                    row += "\\\\";
                }
                else
                {
                    row.push_back(ch);
                }
            }
        }

        void tsv_append_u64(std::string &row, std::uint64_t value)
        {
            char buffer[32];
            const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
            if (result.ec != std::errc{})
            {
                throw std::runtime_error("failed while formatting haplobubble TSV integer");
            }
            row.append(buffer, result.ptr);
        }

        void tsv_append_size(std::string &row, std::size_t value)
        {
            tsv_append_u64(row, static_cast<std::uint64_t>(value));
        }

        void tsv_append_topology_class(std::string &row, std::uint8_t mask)
        {
            bool wrote = false;
            const auto add = [&](const char *name)
            {
                if (wrote)
                    row.push_back(',');
                row += name;
                wrote = true;
            };
            if ((mask & TopologySnarl) != 0u)
                add("snarl");
            if ((mask & TopologyTwoSep) != 0u)
                add("2sep");
            if ((mask & TopologySuperbubble) != 0u)
                add("superbubble");
            if ((mask & TopologyUltrabubble) != 0u)
                add("ultrabubble");
        }

        std::uint8_t tsv_enabled_topologies(const CompactIndex &index)
        {
            std::uint8_t result = TopologySnarl | TopologyTwoSep;
            if (index.include_superbubbles)
                result |= TopologySuperbubble;
            if (index.include_ultrabubbles)
                result |= TopologyUltrabubble;
            return result;
        }

        bool tsv_trivial_pair(const CompactCliqueRecord &clique, std::size_t left,
                              std::size_t right)
        {
            for (const auto &pair : clique.trivial_pairs)
            {
                if ((pair.first == left && pair.second == right) ||
                    (pair.first == right && pair.second == left))
                {
                    return true;
                }
            }
            return false;
        }

        std::size_t tsv_profile_hash(const CompactEndpointProfile &profile)
        {
            std::size_t hash = profile.single_paths.size() + 0x9e3779b97f4a7c15ull;
            const auto mix = [&](std::uint64_t value)
            {
                const std::size_t item = static_cast<std::size_t>(value ^ (value >> 32u));
                hash ^= item + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
            };
            mix(profile.multivisit_paths.size());
            for (const std::uint64_t path : profile.single_paths)
                mix(path << 1u);
            for (const std::uint64_t path : profile.multivisit_paths)
                mix((path << 1u) | 1u);
            return hash;
        }

        bool tsv_profiles_equal(const CompactEndpointProfile &left,
                                const CompactEndpointProfile &right)
        {
            return left.single_paths == right.single_paths &&
                   left.multivisit_paths == right.multivisit_paths;
        }

        std::size_t tsv_count_intersection(const std::vector<CompactPathId> &left,
                                           const std::vector<CompactPathId> &right)
        {
            std::size_t total = 0u;
            std::size_t i = 0u;
            std::size_t j = 0u;
            while (i < left.size() && j < right.size())
            {
                if (left[i] < right[j])
                {
                    ++i;
                }
                else if (right[j] < left[i])
                {
                    ++j;
                }
                else
                {
                    ++total;
                    ++i;
                    ++j;
                }
            }
            return total;
        }

        TsvIntersectionCounts tsv_count_profile_intersections(const CompactEndpointProfile &first,
                                                              const CompactEndpointProfile &second)
        {
            return {tsv_count_intersection(first.single_paths, second.single_paths),
                    tsv_count_intersection(first.single_paths, second.multivisit_paths),
                    tsv_count_intersection(first.multivisit_paths, second.single_paths),
                    tsv_count_intersection(first.multivisit_paths, second.multivisit_paths)};
        }

        std::vector<std::size_t>
        tsv_profile_ids(const std::vector<CompactEndpointProfile> &endpoints,
                        std::vector<TsvProfileInfo> &profiles)
        {
            std::vector<std::size_t> profile_ids(endpoints.size(), 0u);
            std::unordered_map<std::size_t, std::vector<std::size_t>> by_hash;
            by_hash.reserve(endpoints.size());
            profiles.reserve(endpoints.size());
            for (std::size_t endpoint_id = 0u; endpoint_id < endpoints.size(); ++endpoint_id)
            {
                std::vector<std::size_t> &matches =
                    by_hash[tsv_profile_hash(endpoints[endpoint_id])];
                std::size_t profile_id = profiles.size();
                for (const std::size_t candidate : matches)
                {
                    if (tsv_profiles_equal(endpoints[profiles[candidate].representative],
                                           endpoints[endpoint_id]))
                    {
                        profile_id = candidate;
                        break;
                    }
                }
                if (profile_id == profiles.size())
                {
                    profiles.push_back({endpoint_id, 0u});
                    matches.push_back(profile_id);
                }
                profile_ids[endpoint_id] = profile_id;
                ++profiles[profile_id].endpoint_count;
            }
            return profile_ids;
        }

        StrengthClass tsv_strength_from_counts(std::size_t h_first, std::size_t h_second,
                                               std::size_t h_first_only, std::size_t h_second_only)
        {
            if (h_first == 0u || h_second == 0u)
                return StrengthClass::Unknown;
            if (h_first_only == 0u && h_second_only == 0u)
                return StrengthClass::Iso;
            return StrengthClass::Allo;
        }

        bool tsv_keep_for_selection(CompactSelection selection, StrengthClass strength)
        {
            switch (selection)
            {
            case CompactSelection::Iso:
                return strength == StrengthClass::Iso;
            case CompactSelection::Allo:
                return strength == StrengthClass::Allo;
            case CompactSelection::Haplo:
                return strength == StrengthClass::Iso || strength == StrengthClass::Allo;
            case CompactSelection::All:
                return strength == StrengthClass::Iso || strength == StrengthClass::Allo ||
                       strength == StrengthClass::Unknown;
            }
            return false;
        }

        const char *tsv_strength_class_name(StrengthClass strength) noexcept
        {
            switch (strength)
            {
            case StrengthClass::Iso:
                return "isobubbles";
            case StrengthClass::Allo:
                return "allobubbles";
            case StrengthClass::Unknown:
                return "unknown";
            }
            return "unknown";
        }

    }

    void write_compact_tsv(std::FILE *output, const CompactIndex &index, CompactSelection selection)
    {
        if (output == nullptr)
            throw std::logic_error("null haplobubble TSV output");
        static thread_local std::vector<char> output_buffer;
        constexpr std::size_t output_buffer_size = 4u * 1024u * 1024u;
        if (output_buffer.size() < output_buffer_size)
        {
            output_buffer.resize(output_buffer_size);
        }
        (void)std::setvbuf(output, output_buffer.data(), _IOFBF, output_buffer.size());
        validate_selection(selection);
        if (index.excluded_path_count > index.path_count)
        {
            throw std::runtime_error("haplobubble compact excluded path count is invalid");
        }
        if (!index.explicit_pair_strengths.empty())
        {
            if (index.explicit_pair_strengths.size() != index.explicit_pairs.size())
            {
                throw std::runtime_error("haplobubble compact pair outcome table has wrong size");
            }
            if (!index.snarls.empty())
            {
                throw std::runtime_error(
                    "haplobubble compact pair outcome TSV does not support snarl cliques");
            }
            for (const CompactEndpointProfile &endpoint : index.endpoints)
            {
                validate_name(endpoint.name, "endpoint");
            }
            for (const CompactPairRecord &pair : index.explicit_pairs)
            {
                validate_pair_record(pair, index.endpoints.size());
            }
            const std::uint8_t enabled = tsv_enabled_topologies(index);
            tsv_write_literal(output, "left\tright\ttopology_class\thaplotype_class\n");
            std::string row;
            row.reserve(128u);
            for (std::size_t pair_index = 0u; pair_index < index.explicit_pairs.size();
                 ++pair_index)
            {
                const CompactPairRecord &pair = index.explicit_pairs[pair_index];
                const std::uint8_t topology_source =
                    index.include_trivial ? pair.topology_mask : pair.nontrivial_topology_mask;
                const std::uint8_t topology = static_cast<std::uint8_t>(topology_source & enabled);
                if (topology == 0u)
                    continue;
                const StrengthClass strength = index.explicit_pair_strengths[pair_index];
                if (!tsv_keep_for_selection(selection, strength))
                    continue;
                const std::size_t first = static_cast<std::size_t>(pair.first_side >> 1u);
                const std::size_t second = static_cast<std::size_t>(pair.second_side >> 1u);
                row.clear();
                tsv_append_field(row, index.endpoints[first].name);
                row.push_back((pair.first_side & 1u) != 0u ? '-' : '+');
                row.push_back('	');
                tsv_append_field(row, index.endpoints[second].name);
                row.push_back((pair.second_side & 1u) != 0u ? '-' : '+');
                row.push_back('	');
                tsv_append_topology_class(row, topology);
                row.push_back('	');
                row += tsv_strength_class_name(strength);
                row.push_back('\n');
                tsv_write_all(output, row.data(), row.size());
            }
            if (std::fflush(output) != 0 || std::ferror(output))
            {
                throw std::runtime_error("failed while finalizing haplobubble TSV output");
            }
            return;
        }
        const bool any_compact_presence_profile = std::any_of(
            index.endpoints.begin(), index.endpoints.end(),
            [](const CompactEndpointProfile &endpoint) { return endpoint.presence_compact; });
        const bool compact_presence_profiles = std::all_of(
            index.endpoints.begin(), index.endpoints.end(),
            [](const CompactEndpointProfile &endpoint) { return endpoint.presence_compact; });
        if (any_compact_presence_profile && !compact_presence_profiles)
        {
            throw std::runtime_error(
                "haplobubble TSV cannot mix compact and materialized presence profiles");
        }
        if (compact_presence_profiles)
        {
            for (const CompactEndpointProfile &endpoint : index.endpoints)
            {
                validate_name(endpoint.name, "endpoint");
            }
        }
        else
        {
            validate_endpoint_table(index.endpoints);
        }
        const std::uint64_t eligible_count = index.path_count - index.excluded_path_count;
        for (const CompactEndpointProfile &endpoint : index.endpoints)
        {
            validate_profile(endpoint, eligible_count);
        }
        for (const CompactCliqueRecord &clique : index.snarls)
        {
            if (clique.sides.size() < 2u)
            {
                throw std::runtime_error(
                    "haplobubble compact snarl clique has fewer than two endpoints");
            }
            for (const std::uint64_t side : clique.sides)
            {
                if ((side >> 1u) >= index.endpoints.size())
                {
                    throw std::runtime_error(
                        "haplobubble compact snarl references an unknown endpoint");
                }
            }
        }
        for (const CompactPairRecord &pair : index.explicit_pairs)
        {
            validate_pair_record(pair, index.endpoints.size());
        }

        const bool presence_profiles =
            compact_presence_profiles ||
            std::all_of(index.endpoints.begin(), index.endpoints.end(),
                        [](const CompactEndpointProfile &endpoint) {
                            return !endpoint.presence_compact && endpoint.multivisit_paths.empty();
                        });
        std::vector<TsvProfileInfo> profiles;
        std::vector<std::size_t> profile_ids;
        std::vector<std::size_t> presence_profile_ids;
        std::unordered_map<TsvPairKey, TsvIntersectionCounts, TsvPairKeyHash> cached_intersections;
        if (presence_profiles && !compact_presence_profiles)
        {
            presence_profile_ids.assign(index.endpoints.size(), 0u);
            std::unordered_map<std::uint64_t, std::vector<std::size_t>> representatives_by_hash;
            representatives_by_hash.reserve(index.endpoints.size() / 2u + 1u);
            std::size_t next_profile_id = 0u;
            for (std::size_t endpoint_id = 0u; endpoint_id < index.endpoints.size(); ++endpoint_id)
            {
                const auto &paths = index.endpoints[endpoint_id].single_paths;
                std::uint64_t hash = 1469598103934665603ull;
                for (const CompactPathId path : paths)
                {
                    hash ^= static_cast<std::uint64_t>(path) + 0x9e3779b97f4a7c15ull;
                    hash *= 1099511628211ull;
                }
                hash ^= static_cast<std::uint64_t>(paths.size());
                auto &representatives = representatives_by_hash[hash];
                bool found = false;
                for (const std::size_t representative : representatives)
                {
                    if (index.endpoints[representative].single_paths == paths)
                    {
                        presence_profile_ids[endpoint_id] = presence_profile_ids[representative];
                        found = true;
                        break;
                    }
                }
                if (!found)
                {
                    representatives.push_back(endpoint_id);
                    presence_profile_ids[endpoint_id] = next_profile_id++;
                }
            }
        }
        else if (!presence_profiles)
        {
            profile_ids = tsv_profile_ids(index.endpoints, profiles);
            cached_intersections.reserve(index.endpoints.size());
        }

        struct PairStats
        {
            StrengthClass strength = StrengthClass::Unknown;
            std::size_t h_first = 0;
            std::size_t h_second = 0;
            std::size_t h_shared = 0;
            std::size_t h_first_only = 0;
            std::size_t h_second_only = 0;
        };

        const auto classify_pair = [&](std::size_t first, std::size_t second) -> PairStats
        {
            const CompactEndpointProfile &first_profile = index.endpoints[first];
            const CompactEndpointProfile &second_profile = index.endpoints[second];
            PairStats stats;
            if (presence_profiles)
            {
                if (compact_presence_profiles)
                {
                    stats.h_first = static_cast<std::size_t>(first_profile.presence_count);
                    stats.h_second = static_cast<std::size_t>(second_profile.presence_count);
                    if (stats.h_first == 0u || stats.h_second == 0u)
                    {
                        stats.strength = StrengthClass::Unknown;
                    }
                    else if (first_profile.presence_profile_id ==
                             second_profile.presence_profile_id)
                    {
                        stats.h_shared = stats.h_first;
                        stats.strength = StrengthClass::Iso;
                    }
                    else
                    {
                        stats.strength = StrengthClass::Allo;
                    }
                    return stats;
                }
                stats.h_first = first_profile.single_paths.size();
                stats.h_second = second_profile.single_paths.size();
                if (stats.h_first == 0u || stats.h_second == 0u)
                {
                    stats.strength = StrengthClass::Unknown;
                }
                else if (presence_profile_ids[first] == presence_profile_ids[second])
                {
                    stats.h_shared = stats.h_first;
                    stats.strength = StrengthClass::Iso;
                }
                else
                {
                    stats.strength = StrengthClass::Allo;
                }
                return stats;
            }

            const std::size_t first_profile_id = profile_ids[first];
            const std::size_t second_profile_id = profile_ids[second];
            TsvIntersectionCounts intersections;
            if (first_profile_id == second_profile_id)
            {
                intersections.n11 = first_profile.single_paths.size();
                intersections.n22 = first_profile.multivisit_paths.size();
            }
            else if (profiles[first_profile_id].endpoint_count == 1u &&
                     profiles[second_profile_id].endpoint_count == 1u)
            {
                intersections = tsv_count_profile_intersections(first_profile, second_profile);
            }
            else
            {
                const bool reverse_profiles = first_profile_id > second_profile_id;
                const TsvPairKey key{reverse_profiles ? second_profile_id : first_profile_id,
                                     reverse_profiles ? first_profile_id : second_profile_id};
                const auto found = cached_intersections.find(key);
                if (found == cached_intersections.end())
                {
                    const auto inserted = cached_intersections.emplace(
                        key, tsv_count_profile_intersections(
                                 index.endpoints[profiles[key.first].representative],
                                 index.endpoints[profiles[key.second].representative]));
                    intersections = inserted.first->second;
                }
                else
                {
                    intersections = found->second;
                }
                if (reverse_profiles)
                    std::swap(intersections.n12, intersections.n21);
            }

            const std::size_t Ua = first_profile.single_paths.size();
            const std::size_t Ub = second_profile.single_paths.size();
            const std::size_t Ma = first_profile.multivisit_paths.size();
            const std::size_t Mb = second_profile.multivisit_paths.size();
            const std::size_t first_haplotype_count = Ua + Ma;
            const std::size_t second_haplotype_count = Ub + Mb;
            const std::size_t shared_haplotype_count =
                intersections.n11 + intersections.n12 + intersections.n21 + intersections.n22;
            stats.h_first = first_haplotype_count;
            stats.h_second = second_haplotype_count;
            stats.h_shared = shared_haplotype_count;
            stats.h_first_only = first_haplotype_count - shared_haplotype_count;
            stats.h_second_only = second_haplotype_count - shared_haplotype_count;
            stats.strength = tsv_strength_from_counts(stats.h_first, stats.h_second,
                                                      stats.h_first_only, stats.h_second_only);
            return stats;
        };

        const auto count_selected =
            [&](std::size_t iso_count, std::size_t allo_count, std::size_t unknown_count)
        {
            switch (selection)
            {
            case CompactSelection::Iso:
                return iso_count;
            case CompactSelection::Allo:
                return allo_count;
            case CompactSelection::Haplo:
                return iso_count + allo_count;
            case CompactSelection::All:
                return iso_count + allo_count + unknown_count;
            }
            return std::size_t{0};
        };

        const auto aggregate_class =
            [](std::size_t iso_count, std::size_t allo_count, std::size_t unknown_count)
        {
            const std::size_t nonzero =
                (iso_count != 0u) + (allo_count != 0u) + (unknown_count != 0u);
            if (nonzero != 1u)
                return "mixed";
            if (iso_count != 0u)
                return "isobubbles";
            if (allo_count != 0u)
                return "allobubbles";
            return "unknown";
        };

        const auto append_oriented_side = [&](std::string &row, std::uint64_t side)
        {
            const std::size_t endpoint_id = static_cast<std::size_t>(side >> 1u);
            tsv_append_field(row, index.endpoints[endpoint_id].name);
            row.push_back((side & 1u) != 0u ? '-' : '+');
        };

        const auto append_endpoint_list = [&](std::string &row, const CompactCliqueRecord &clique)
        {
            for (std::size_t i = 0u; i < clique.sides.size(); ++i)
            {
                if (i != 0u)
                    row.push_back(';');
                append_oriented_side(row, clique.sides[i]);
            }
        };

        if (index.snarls.empty())
        {
            const std::uint8_t enabled = tsv_enabled_topologies(index);
            tsv_write_literal(output, "left\tright\ttopology_class\thaplotype_class\n");
            std::string pair_row;
            pair_row.reserve(192u);
            for (const CompactPairRecord &pair : index.explicit_pairs)
            {
                const std::uint8_t topology_source =
                    index.include_trivial ? pair.topology_mask : pair.nontrivial_topology_mask;
                const std::uint8_t topology = static_cast<std::uint8_t>(topology_source & enabled);
                if (topology == 0u)
                    continue;
                const std::size_t first = static_cast<std::size_t>(pair.first_side >> 1u);
                const std::size_t second = static_cast<std::size_t>(pair.second_side >> 1u);
                if (first >= index.endpoints.size() || second >= index.endpoints.size() ||
                    first == second)
                {
                    throw std::runtime_error("haplobubble compact explicit pair is invalid");
                }
                const PairStats stats = classify_pair(first, second);
                if (!tsv_keep_for_selection(selection, stats.strength))
                    continue;
                pair_row.clear();
                append_oriented_side(pair_row, pair.first_side);
                pair_row.push_back('\t');
                append_oriented_side(pair_row, pair.second_side);
                pair_row.push_back('\t');
                tsv_append_topology_class(pair_row, topology);
                pair_row.push_back('\t');
                pair_row += tsv_strength_class_name(stats.strength);
                pair_row.push_back('\n');
                tsv_write_all(output, pair_row.data(), pair_row.size());
            }
            if (std::fflush(output) != 0 || std::ferror(output))
            {
                throw std::runtime_error("failed while finalizing haplobubble TSV output");
            }
            return;
        }

        tsv_write_literal(output,
                          "row_type\ttopology_class\thaplotype_class\tendpoints\tleft\tright\t"
                          "n_total_pairs\tn_isobubble_pairs\tn_allobubble_pairs\tn_unknown_pairs\t"
                          "n_haplotypes_left\tn_haplotypes_right\n");

        std::string clique_row;
        clique_row.reserve(512u);
        for (const CompactCliqueRecord &clique : index.snarls)
        {
            std::size_t pair_count = 0u;
            std::size_t iso_count = 0u;
            std::size_t allo_count = 0u;
            std::size_t unknown_count = 0u;
            for (std::size_t left = 0u; left < clique.sides.size(); ++left)
            {
                for (std::size_t right = left + 1u; right < clique.sides.size(); ++right)
                {
                    const std::size_t first = static_cast<std::size_t>(clique.sides[left] >> 1u);
                    const std::size_t second = static_cast<std::size_t>(clique.sides[right] >> 1u);
                    if (first == second)
                        continue;
                    const bool trivial =
                        !clique.default_nontrivial || tsv_trivial_pair(clique, left, right);
                    if (!index.include_trivial && trivial)
                        continue;
                    ++pair_count;
                    const PairStats stats = classify_pair(first, second);
                    if (stats.strength == StrengthClass::Iso)
                    {
                        ++iso_count;
                    }
                    else if (stats.strength == StrengthClass::Allo)
                    {
                        ++allo_count;
                    }
                    else
                    {
                        ++unknown_count;
                    }
                }
            }
            const std::size_t selected = count_selected(iso_count, allo_count, unknown_count);
            if (selected == 0u)
                continue;

            clique_row.clear();
            clique_row += "clique\t";
            if (clique.default_nontrivial)
                clique_row += "snarl";
            clique_row.push_back('\t');
            clique_row += aggregate_class(iso_count, allo_count, unknown_count);
            clique_row.push_back('\t');
            append_endpoint_list(clique_row, clique);
            clique_row += "\t\t\t";
            tsv_append_size(clique_row, pair_count);
            clique_row.push_back('\t');
            tsv_append_size(clique_row, iso_count);
            clique_row.push_back('\t');
            tsv_append_size(clique_row, allo_count);
            clique_row.push_back('\t');
            tsv_append_size(clique_row, unknown_count);
            clique_row += "\t\t\n";
            tsv_write_all(output, clique_row.data(), clique_row.size());
        }

        const std::uint8_t enabled = tsv_enabled_topologies(index);
        std::string pair_row;
        pair_row.reserve(192u);
        for (const CompactPairRecord &pair : index.explicit_pairs)
        {
            const std::uint8_t topology_source =
                index.include_trivial ? pair.topology_mask : pair.nontrivial_topology_mask;
            const std::uint8_t topology = static_cast<std::uint8_t>(topology_source & enabled);
            if (topology == 0u)
                continue;
            const std::size_t first = static_cast<std::size_t>(pair.first_side >> 1u);
            const std::size_t second = static_cast<std::size_t>(pair.second_side >> 1u);
            if (first >= index.endpoints.size() || second >= index.endpoints.size() ||
                first == second)
            {
                throw std::runtime_error("haplobubble compact explicit pair is invalid");
            }
            const PairStats stats = classify_pair(first, second);
            if (!tsv_keep_for_selection(selection, stats.strength))
                continue;
            pair_row.clear();
            pair_row += "pair\t";
            tsv_append_topology_class(pair_row, topology);
            pair_row.push_back('\t');
            pair_row += tsv_strength_class_name(stats.strength);
            pair_row += "\t\t";
            tsv_append_field(pair_row, index.endpoints[first].name);
            pair_row.push_back((pair.first_side & 1u) != 0u ? '-' : '+');
            pair_row.push_back('\t');
            tsv_append_field(pair_row, index.endpoints[second].name);
            pair_row.push_back((pair.second_side & 1u) != 0u ? '-' : '+');
            pair_row.push_back('\t');
            tsv_append_size(pair_row, 1u);
            pair_row.push_back('\t');
            tsv_append_size(pair_row, stats.strength == StrengthClass::Iso ? 1u : 0u);
            pair_row.push_back('\t');
            tsv_append_size(pair_row, stats.strength == StrengthClass::Allo ? 1u : 0u);
            pair_row.push_back('\t');
            tsv_append_size(pair_row, stats.strength == StrengthClass::Unknown ? 1u : 0u);
            pair_row.push_back('\t');
            tsv_append_size(pair_row, stats.h_first);
            pair_row.push_back('\t');
            tsv_append_size(pair_row, stats.h_second);
            pair_row.push_back('\n');
            tsv_write_all(output, pair_row.data(), pair_row.size());
        }
        if (std::fflush(output) != 0 || std::ferror(output))
        {
            throw std::runtime_error("failed while finalizing haplobubble TSV output");
        }
    }

    void write_compact_tsv(std::FILE *output, const CompactIndex &index)
    {
        write_compact_tsv(output, index, index.selection);
    }

    void write_compact_candidates(std::ostream &output, const CompactCandidates &candidates)
    {
        write_magic(output, k_candidates_magic);
        write_candidates_body(output, candidates);
    }

    CompactCandidates read_compact_candidates(std::istream &input)
    {
        read_magic(input, k_candidates_magic, "haplobubble compact factor");
        CompactCandidates result = read_candidates_body(input);
        if (input.peek() != std::char_traits<char>::eof())
        {
            throw std::runtime_error("haplobubble compact factor has trailing data");
        }
        return result;
    }

}

// Finds snarl candidates for haplotype bubbles and builds their cliques and pairs.
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace haplobubble
{
    namespace
    {

        struct ParsedEndpoint
        {
            Endpoint endpoint;
            std::uint32_t node = 0;
            std::uint8_t sign = 0;
            bool resolvable = false;
        };

        struct PackedEndpointRequest
        {
            std::uint32_t node = 0;
            std::uint32_t side = 0;
            std::size_t original_index = 0;
        };

        struct ResolvedPackedNode
        {
            std::uint32_t node = 0;
            std::string name;
            NameId name_id = 0;
            bool trash = false;
        };

        struct ParsedIdEndpoint
        {
            CompactSide side;
            std::uint32_t node = 0;
            std::uint8_t sign = 0;
            bool resolvable = false;
            bool trash = false;
        };

        struct IndexedResolvedName
        {
            std::string_view name;
            std::size_t resolved_index = 0;
        };

        struct NameSortRange
        {
            std::size_t begin = 0;
            std::size_t end = 0;
            std::size_t depth = 0;
        };

        template <class Storage> void release_storage(Storage &values)
        {
            Storage empty;
            values.swap(empty);
        }

        void release_graph_storage_after_unique_neighbors(const Context &context)
        {
            Context &C = const_cast<Context &>(context);
            C.G.clear();
            C.inDeg.clear();
            C.outDeg.clear();
            C.isEntry.clear();
            C.isExit.clear();
            C._edge2types.clear();
            C._edge2cnt.clear();
            C._goodCutVertices.clear();
            release_storage(C._edges);
            release_storage(C.directSpqrGraphEdgeTypePairs);
            release_storage(C.directSpqrGraphComponents);
            release_storage(C.directSpqrGraphComponentNodes);
            release_storage(C.directSpqrGraphComponentEdges);
            release_storage(C.mixedSelfLoopByNodeIndex);
            release_storage(C.mixedSelfLoopAdjacencyOffsets);
            release_storage(C.mixedSelfLoopAdjacency);
            release_storage(C.nodeByGlobalId);
#if defined(__GLIBC__)
            malloc_trim(0);
#endif
        }

        struct IndexedStringName
        {
            std::uint32_t node = 0;
            const std::string *name = nullptr;
        };

        template <class Value, class KeyOf>
        void radix_sort_u32(std::vector<Value> &values, const KeyOf &key_of)
        {
            if (values.size() < 2u)
                return;
            constexpr std::size_t radix_size = 256u;
            std::vector<Value> scratch(values.size());
            std::array<std::size_t, radix_size> counts{};
            std::array<std::size_t, radix_size> offsets{};
            for (unsigned pass = 0u; pass < 4u; ++pass)
            {
                counts.fill(0u);
                const unsigned shift = pass * 8u;
                for (const Value &value : values)
                {
                    const std::uint8_t byte = static_cast<std::uint8_t>(key_of(value) >> shift);
                    ++counts[byte];
                }
                std::size_t next = 0u;
                for (std::size_t byte = 0u; byte < radix_size; ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const Value &value : values)
                {
                    const std::uint8_t byte = static_cast<std::uint8_t>(key_of(value) >> shift);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        bool parse_endpoint(const std::string &text,
                            const std::unordered_map<std::string, spqr_compat::node> &name_to_node,
                            ParsedEndpoint &result)
        {
            if (text.size() < 2)
                return false;
            const char orientation = text.back();
            if (orientation != '+' && orientation != '-')
                return false;

            result.endpoint.name.assign(text.data(), text.size() - 1);
            if (result.endpoint.name.empty())
                return false;
            result.endpoint.reverse = orientation == '-';
            result.sign = result.endpoint.reverse ? 1u : 0u;

            // Unknown names are kept and printed as non trivial pairs
            if (result.endpoint.name == "_trash")
                return true;
            const auto found = name_to_node.find(result.endpoint.name);
            if (found == name_to_node.end())
                return true;
            result.node = static_cast<std::uint32_t>(found->second.idx);
            result.resolvable = true;
            return true;
        }

        Endpoint endpoint_from_oriented_name(const std::string &value, const char *topology)
        {
            if (value.size() < 2 || (value.back() != '+' && value.back() != '-'))
            {
                throw std::runtime_error(std::string("haplobubble ") + topology +
                                         " candidate has a malformed oriented endpoint '" + value +
                                         "'");
            }
            Endpoint result;
            result.name.assign(value.data(), value.size() - 1);
            result.reverse = value.back() == '-';
            if (result.name.empty())
            {
                throw std::runtime_error(std::string("haplobubble ") + topology +
                                         " candidate has an empty endpoint name");
            }
            return result;
        }

        Endpoint factory_endpoint_from_oriented_name(std::string_view value, std::string_view side)
        {
            if (value.empty() || (value.back() != '+' && value.back() != '-'))
            {
                throw std::runtime_error("haplobubble snarl candidate has a malformed " +
                                         std::string(side) + " oriented endpoint '" +
                                         std::string(value) + "' (expected a terminal '+' or '-')");
            }

            Endpoint result;
            result.name.assign(value.data(), value.size() - 1);
            result.reverse = value.back() == '-';
            if (result.name.empty())
            {
                throw std::runtime_error("haplobubble snarl candidate has an empty " +
                                         std::string(side) + " endpoint name");
            }
            if (result.name.find_first_of(std::string_view("\t\r\n\0", 4)) != std::string::npos)
            {
                throw std::runtime_error(
                    "haplobubble snarl candidate " + std::string(side) +
                    " endpoint name contains a tab, newline, or NUL character");
            }
            return result;
        }

        struct SuperbubbleOutNeighbor
        {
            spqr_compat::node source{nullptr};
            bool active = false;
            spqr_compat::node neighbor{nullptr};
            bool seen = false;
            bool has_other = false;
        };

        std::vector<SuperbubbleOutNeighbor>
        collect_superbubble_out_neighbors(const Context &context)
        {
            std::vector<SuperbubbleOutNeighbor> result(context.G.numberOfNodes());
            for (const auto &pair : context.superbubbles)
            {
                if (pair.first.idx >= result.size())
                {
                    throw std::runtime_error("haplobubble superbubble source is outside the graph");
                }
                SuperbubbleOutNeighbor &source = result[pair.first.idx];
                source.source = pair.first;
                source.active = true;
            }

            // Many bubbles can share a hub. Read its neighbours only once
            for (SuperbubbleOutNeighbor &source : result)
            {
                if (!source.active)
                    continue;
                context.G.forEachAdj(source.source,
                                     [&](spqr_compat::node, spqr_compat::edge edge)
                                     {
                                         if (source.has_other)
                                             return;
                                         if (context.G.source(edge) != source.source)
                                             return;
                                         const spqr_compat::node target = context.G.target(edge);
                                         if (!source.seen)
                                         {
                                             source.neighbor = target;
                                             source.seen = true;
                                         }
                                         else if (source.neighbor != target)
                                         {
                                             source.has_other = true;
                                         }
                                     });
            }
            return result;
        }

        bool haplobubble_detail_timing_enabled()
        {
            return false;
        }

        std::chrono::steady_clock::time_point haplobubble_now()
        {
            return std::chrono::steady_clock::now();
        }

        double haplobubble_elapsed_ms(std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double, std::milli>(haplobubble_now() - start).count();
        }

        struct UniqueNeighborBuildStats
        {
            std::size_t node_count = 0;
            std::size_t active_count = 0;
            std::size_t needed_trash_count = 0;
            bool sparse_active_route = false;
        };

        constexpr std::uint32_t invalid_unique_neighbor() noexcept
        {
            return std::numeric_limits<std::uint32_t>::max();
        }

        struct TrashNeighbors
        {
            std::uint32_t first = invalid_unique_neighbor();
            std::uint32_t second = invalid_unique_neighbor();
            std::uint32_t third = invalid_unique_neighbor();
        };

        std::size_t build_trash_node_flags(const Context &context, std::size_t node_count,
                                           std::vector<std::uint8_t> &is_trash)
        {
            is_trash.assign(node_count, 0u);
            const std::size_t compact_trash_count =
                std::min(is_trash.size(), context.isTrashNodeByIndex.size());
            std::copy_n(context.isTrashNodeByIndex.begin(), compact_trash_count, is_trash.begin());
            std::size_t trash_count = 0u;
            for (std::uint8_t flag : is_trash)
            {
                if (flag != 0u)
                    ++trash_count;
            }
            for (const auto &item : context.node2name)
            {
                if (item.first.idx < node_count && item.second == "_trash" &&
                    is_trash[item.first.idx] == 0u)
                {
                    is_trash[item.first.idx] = 1u;
                    ++trash_count;
                }
            }
            return trash_count;
        }

        void add_unique_neighbor_candidate(std::uint8_t &count, spqr_compat::node &slot,
                                           spqr_compat::node candidate)
        {
            if (count > 1u)
                return;
            if (count == 0u || slot == candidate)
            {
                slot = candidate;
                if (count == 0u)
                    ++count;
            }
            else
            {
                ++count;
            }
        }

        void add_trash_neighbor(TrashNeighbors &neighbors, std::uint32_t candidate)
        {
            const std::uint32_t invalid = invalid_unique_neighbor();
            if (candidate == neighbors.first || candidate == neighbors.second ||
                candidate == neighbors.third)
            {
                return;
            }
            if (neighbors.first == invalid)
            {
                neighbors.first = candidate;
            }
            else if (neighbors.second == invalid)
            {
                neighbors.second = candidate;
            }
            else if (neighbors.third == invalid)
            {
                // Three are enough because removing the current node still leaves two
                neighbors.third = candidate;
            }
        }

        void build_unique_real_neighbors(const Context &context,
                                         std::vector<std::uint32_t> &unique_plus,
                                         std::vector<std::uint32_t> &unique_minus)
        {
            const std::size_t node_count = context.G.numberOfNodes();
            const std::uint32_t invalid = invalid_unique_neighbor();
            if (node_count == 0u)
            {
                unique_plus.clear();
                unique_minus.clear();
                return;
            }

            unique_plus.assign(node_count, invalid);
            unique_minus.assign(node_count, invalid);
            std::vector<std::uint8_t> is_trash;
            build_trash_node_flags(context, node_count, is_trash);

            std::vector<TrashNeighbors> trash_neighbors(node_count);
            for (spqr_compat::node trash : context.G.nodes)
            {
                if (is_trash[trash.idx] == 0u)
                    continue;
                TrashNeighbors &neighbors = trash_neighbors[trash.idx];
                context.G.forEachAdj(trash,
                                     [&](spqr_compat::node other, spqr_compat::edge)
                                     {
                                         const std::uint32_t candidate = other.idx;
                                         if (candidate >= node_count || is_trash[candidate] != 0u)
                                             return;
                                         add_trash_neighbor(neighbors, candidate);
                                     });
            }

            for (spqr_compat::node u : context.G.nodes)
            {
                spqr_compat::node nbr_plus{nullptr};
                spqr_compat::node nbr_minus{nullptr};
                std::uint8_t count_plus = 0u;
                std::uint8_t count_minus = 0u;

                context.G.forEachAdj(
                    u,
                    [&](spqr_compat::node other, spqr_compat::edge edge)
                    {
                        const auto types = edgePartTypes(context, edge);
                        const EdgePartType type_at_u =
                            context.G.source(edge) == u ? types.first : types.second;
                        std::uint8_t *count = nullptr;
                        spqr_compat::node *slot = nullptr;
                        if (type_at_u == EdgePartType::PLUS)
                        {
                            count = &count_plus;
                            slot = &nbr_plus;
                        }
                        else if (type_at_u == EdgePartType::MINUS)
                        {
                            count = &count_minus;
                            slot = &nbr_minus;
                        }
                        else
                        {
                            return;
                        }

                        if (*count > 1u)
                            return;
                        const bool other_is_trash =
                            other.idx < is_trash.size() && is_trash[other.idx] != 0u;
                        if (other_is_trash)
                        {
                            const TrashNeighbors &neighbors = trash_neighbors[other.idx];
                            const auto add_from_trash = [&](std::uint32_t candidate)
                            {
                                if (candidate == invalid || candidate == u.idx)
                                    return;
                                add_unique_neighbor_candidate(*count, *slot,
                                                              spqr_compat::node{candidate});
                            };
                            add_from_trash(neighbors.first);
                            add_from_trash(neighbors.second);
                            add_from_trash(neighbors.third);
                        }
                        else
                        {
                            add_unique_neighbor_candidate(*count, *slot, other);
                        }
                    });

                if (count_plus == 1u)
                    unique_plus[u.idx] = nbr_plus.idx;
                if (count_minus == 1u)
                    unique_minus[u.idx] = nbr_minus.idx;
            }
        }

        std::vector<std::uint32_t> collect_active_snarl_nodes(const Context &context,
                                                              std::size_t node_count)
        {
            std::vector<std::uint8_t> active(node_count, 0u);
            std::vector<std::uint32_t> active_nodes;
            const auto mark_side = [&](std::uint32_t side)
            {
                const std::uint32_t node = side >> 1u;
                if (node >= node_count)
                {
                    throw std::runtime_error(
                        "haplobubble packed snarl endpoint is outside the graph");
                }
                if (active[node] == 0u)
                {
                    active[node] = 1u;
                    active_nodes.push_back(node);
                }
            };
            for (const std::uint64_t pair : context.fastSnarlPairs)
            {
                mark_side(static_cast<std::uint32_t>(pair >> 32u));
                mark_side(static_cast<std::uint32_t>(pair));
            }
            for (const auto &clique : context.fastSnarlCliques)
            {
                if (clique.size() < 2u)
                    continue;
                for (const std::uint32_t side : clique)
                    mark_side(side);
            }
            return active_nodes;
        }

        std::size_t build_unique_real_neighbors_for_active_nodes(
            const Context &context, const std::vector<std::uint32_t> &active_nodes,
            std::vector<std::uint32_t> &unique_plus, std::vector<std::uint32_t> &unique_minus)
        {
            const std::size_t node_count = context.G.numberOfNodes();
            const std::uint32_t invalid = invalid_unique_neighbor();
            unique_plus.assign(node_count, invalid);
            unique_minus.assign(node_count, invalid);
            if (node_count == 0u || active_nodes.empty())
                return 0u;

            std::vector<std::uint8_t> is_trash;
            const std::size_t trash_count = build_trash_node_flags(context, node_count, is_trash);

            std::vector<std::uint32_t> needed_trash_nodes;
            if (trash_count != 0u)
            {
                std::vector<std::uint8_t> needed_trash(node_count, 0u);
                for (const std::uint32_t u_idx : active_nodes)
                {
                    if (u_idx >= node_count || is_trash[u_idx] != 0u)
                        continue;
                    context.G.forEachAdj(spqr_compat::node{u_idx},
                                         [&](spqr_compat::node other, spqr_compat::edge)
                                         {
                                             if (other.idx < node_count &&
                                                 is_trash[other.idx] != 0u &&
                                                 needed_trash[other.idx] == 0u)
                                             {
                                                 needed_trash[other.idx] = 1u;
                                                 needed_trash_nodes.push_back(other.idx);
                                             }
                                         });
                }
            }

            std::vector<std::uint32_t> trash_slot;
            std::vector<TrashNeighbors> trash_neighbors;
            if (!needed_trash_nodes.empty())
            {
                trash_slot.assign(node_count, invalid);
                trash_neighbors.resize(needed_trash_nodes.size());
                for (std::size_t i = 0u; i < needed_trash_nodes.size(); ++i)
                {
                    trash_slot[needed_trash_nodes[i]] = static_cast<std::uint32_t>(i);
                }
                for (std::size_t i = 0u; i < needed_trash_nodes.size(); ++i)
                {
                    const std::uint32_t trash_idx = needed_trash_nodes[i];
                    TrashNeighbors &neighbors = trash_neighbors[i];
                    context.G.forEachAdj(spqr_compat::node{trash_idx},
                                         [&](spqr_compat::node other, spqr_compat::edge)
                                         {
                                             const std::uint32_t candidate = other.idx;
                                             if (candidate >= node_count ||
                                                 is_trash[candidate] != 0u)
                                                 return;
                                             add_trash_neighbor(neighbors, candidate);
                                         });
                }
            }

            for (const std::uint32_t u_idx : active_nodes)
            {
                if (u_idx >= node_count || is_trash[u_idx] != 0u)
                    continue;
                spqr_compat::node nbr_plus{nullptr};
                spqr_compat::node nbr_minus{nullptr};
                std::uint8_t count_plus = 0u;
                std::uint8_t count_minus = 0u;
                const spqr_compat::node u{u_idx};

                context.G.forEachAdj(
                    u,
                    [&](spqr_compat::node other, spqr_compat::edge edge)
                    {
                        const auto types = edgePartTypes(context, edge);
                        const EdgePartType type_at_u =
                            context.G.source(edge) == u ? types.first : types.second;
                        std::uint8_t *count = nullptr;
                        spqr_compat::node *slot = nullptr;
                        if (type_at_u == EdgePartType::PLUS)
                        {
                            count = &count_plus;
                            slot = &nbr_plus;
                        }
                        else if (type_at_u == EdgePartType::MINUS)
                        {
                            count = &count_minus;
                            slot = &nbr_minus;
                        }
                        else
                        {
                            return;
                        }

                        if (*count > 1u)
                            return;
                        const bool other_is_trash =
                            other.idx < is_trash.size() && is_trash[other.idx] != 0u;
                        if (other_is_trash)
                        {
                            if (trash_slot.empty() || other.idx >= trash_slot.size())
                                return;
                            const std::uint32_t slot_index = trash_slot[other.idx];
                            if (slot_index == invalid || slot_index >= trash_neighbors.size())
                                return;
                            const TrashNeighbors &neighbors = trash_neighbors[slot_index];
                            const auto add_from_trash = [&](std::uint32_t candidate)
                            {
                                if (candidate == invalid || candidate == u_idx)
                                    return;
                                add_unique_neighbor_candidate(*count, *slot,
                                                              spqr_compat::node{candidate});
                            };
                            add_from_trash(neighbors.first);
                            add_from_trash(neighbors.second);
                            add_from_trash(neighbors.third);
                        }
                        else
                        {
                            add_unique_neighbor_candidate(*count, *slot, other);
                        }
                    });

                if (count_plus == 1u)
                    unique_plus[u_idx] = nbr_plus.idx;
                if (count_minus == 1u)
                    unique_minus[u_idx] = nbr_minus.idx;
            }
            return needed_trash_nodes.size();
        }

        UniqueNeighborBuildStats
        build_unique_real_neighbors_adaptive(const Context &context,
                                             std::vector<std::uint32_t> &unique_plus,
                                             std::vector<std::uint32_t> &unique_minus)
        {
            UniqueNeighborBuildStats stats;
            stats.node_count = context.G.numberOfNodes();
            if (stats.node_count == 0u)
            {
                unique_plus.clear();
                unique_minus.clear();
                return stats;
            }
            std::vector<std::uint32_t> active_nodes =
                collect_active_snarl_nodes(context, stats.node_count);
            stats.active_count = active_nodes.size();
            if (active_nodes.empty())
            {
                const std::uint32_t invalid = invalid_unique_neighbor();
                unique_plus.assign(stats.node_count, invalid);
                unique_minus.assign(stats.node_count, invalid);
                return stats;
            }

            // If snarls touch most nodes, one full pass is cheaper than sparse side data
            stats.sparse_active_route = active_nodes.size() * 4u < stats.node_count * 3u;
            if (stats.sparse_active_route)
            {
                stats.needed_trash_count = build_unique_real_neighbors_for_active_nodes(
                    context, active_nodes, unique_plus, unique_minus);
            }
            else
            {
                build_unique_real_neighbors(context, unique_plus, unique_minus);
            }
            return stats;
        }

        template <class Parsed, class SameName>
        void append_trivial_pairs(const std::vector<Parsed> &members, bool enabled,
                                  const std::vector<std::uint32_t> &unique_plus,
                                  const std::vector<std::uint32_t> &unique_minus,
                                  std::vector<std::int64_t> &side_positions,
                                  std::vector<std::size_t> &touched_sides,
                                  std::vector<std::pair<std::size_t, std::size_t>> &result,
                                  const SameName &same_name)
        {
            if (!enabled)
                return;

            touched_sides.clear();
            for (std::size_t position = 0u; position < members.size(); ++position)
            {
                const Parsed &endpoint = members[position];
                if (!endpoint.resolvable || endpoint.node >= unique_plus.size())
                    continue;
                const std::size_t side =
                    static_cast<std::size_t>(endpoint.node) * 2u + endpoint.sign;
                if (side >= side_positions.size())
                {
                    throw std::runtime_error("haplobubble snarl endpoint is outside the graph");
                }
                if (side_positions[side] < 0)
                {
                    side_positions[side] = static_cast<std::int64_t>(position);
                    touched_sides.push_back(side);
                }
            }

            const auto neighbor_of = [&](const Parsed &endpoint) {
                return endpoint.sign == 0u ? unique_plus[endpoint.node]
                                           : unique_minus[endpoint.node];
            };
            for (std::size_t left = 0u; left < members.size(); ++left)
            {
                const Parsed &endpoint = members[left];
                if (!endpoint.resolvable || endpoint.node >= unique_plus.size())
                    continue;
                const std::uint32_t neighbor = neighbor_of(endpoint);
                if (neighbor >= unique_plus.size())
                    continue;
                for (std::uint8_t sign = 0u; sign < 2u; ++sign)
                {
                    const std::size_t side = static_cast<std::size_t>(neighbor) * 2u + sign;
                    if (side >= side_positions.size())
                        continue;
                    const std::int64_t right_position = side_positions[side];
                    if (right_position <= static_cast<std::int64_t>(left))
                        continue;
                    const Parsed &right = members[static_cast<std::size_t>(right_position)];
                    if (same_name(endpoint, right) || neighbor_of(endpoint) != right.node ||
                        neighbor_of(right) != endpoint.node)
                    {
                        continue;
                    }
                    result.emplace_back(left, static_cast<std::size_t>(right_position));
                }
            }
            for (const std::size_t side : touched_sides)
                side_positions[side] = -1;
        }

        void append_compact_clique(CompactCandidates &result, std::vector<ParsedEndpoint> endpoints,
                                   bool default_nontrivial,
                                   const std::vector<std::uint32_t> &unique_plus,
                                   const std::vector<std::uint32_t> &unique_minus,
                                   std::vector<std::int64_t> &side_positions,
                                   std::vector<std::size_t> &touched_sides)
        {
            CompactSnarlClique clique;
            std::vector<ParsedEndpoint> members;
            members.reserve(endpoints.size());
            clique.endpoints.reserve(endpoints.size());
            for (ParsedEndpoint &endpoint : endpoints)
            {
                // `_trash` is internal, never a real endpoint
                if (endpoint.endpoint.name == "_trash")
                    continue;
                clique.endpoints.push_back(endpoint.endpoint);
                members.push_back(std::move(endpoint));
            }
            if (members.size() < 2)
                return;

            append_trivial_pairs(members, default_nontrivial, unique_plus, unique_minus,
                                 side_positions, touched_sides, clique.trivial_pairs,
                                 [](const ParsedEndpoint &left, const ParsedEndpoint &right)
                                 { return left.endpoint.name == right.endpoint.name; });

            clique.default_nontrivial = default_nontrivial;
            result.snarls.push_back(std::move(clique));
        }

        const std::string *string_name_at(const std::vector<IndexedStringName> &names,
                                          std::size_t &position, std::uint32_t node)
        {
            while (position < names.size() && names[position].node < node)
                ++position;
            return position < names.size() && names[position].node == node ? names[position].name
                                                                           : nullptr;
        }

        const std::string *
        spqr_string_name_at(const std::vector<std::pair<std::uint32_t, std::string>> &names,
                            std::size_t &position, std::uint32_t node)
        {
            while (position < names.size() && names[position].first < node)
                ++position;
            return position < names.size() && names[position].first == node
                       ? &names[position].second
                       : nullptr;
        }

        const std::string *
        spqr_string_name_lookup(const std::vector<std::pair<std::uint32_t, std::string>> &names,
                                std::uint32_t node)
        {
            const auto found = std::lower_bound(names.begin(), names.end(), node,
                                                [](const auto &item, std::uint32_t value)
                                                { return item.first < value; });
            return found != names.end() && found->first == node ? &found->second : nullptr;
        }

        std::string resolve_packed_node_name(const Context &context, std::uint32_t node,
                                             const std::string *direct_name,
                                             const std::string *sparse_name,
                                             const std::string *spqr_sparse_name)
        {
            if (direct_name != nullptr)
                return *direct_name;

            if (context.directSpqrInputGraphUsesIndexNames && context.spqrIndex &&
                node < context.spqrIndex->graph_node_count())
            {
                const auto &index = *context.spqrIndex;
                const std::uint32_t node_count = index.graph_node_count();
                if (index.node_names.size() == node_count)
                {
                    std::string name = index.name(index.node_names[node]);
                    return spqr_generated_name::is_trash_name(name, node) ? std::string("_trash")
                                                                          : name;
                }
                if (index.has_compact_numeric_graph_node_names())
                {
                    bool numeric_valid = spqr_sparse_name == nullptr;
                    if (numeric_valid && !index.graph_node_numeric_name_valid.empty())
                    {
                        if (node >= index.graph_node_numeric_name_valid.size())
                        {
                            throw std::runtime_error(
                                "SPQR index numeric graph node validity table is truncated");
                        }
                        numeric_valid = index.graph_node_numeric_name_valid[node] != 0;
                    }
                    if (numeric_valid)
                    {
                        const std::uint64_t numeric = index.graph_node_numeric_name_at(node);
                        return index.uses_oriented_numeric_graph_node_names()
                                   ? spqr_index::IndexedSpqrTree::oriented_numeric_graph_node_name(
                                         numeric)
                                   : std::to_string(numeric);
                    }
                    if (spqr_sparse_name != nullptr)
                    {
                        return spqr_generated_name::is_trash_name(*spqr_sparse_name, node)
                                   ? std::string("_trash")
                                   : *spqr_sparse_name;
                    }
                }
                return std::to_string(node);
            }

            if (node < context.nodeNamesByIndex.size() && !context.nodeNamesByIndex[node].empty())
            {
                return context.nodeNamesByIndex[node];
            }
            if (node < context.isTrashNodeByIndex.size() && context.isTrashNodeByIndex[node] != 0u)
            {
                return "_trash";
            }
            const bool numeric_available = node < context.nodeNumericNamesByIndex.size() &&
                                           (context.nodeNumericNameValidByIndex.empty() ||
                                            (node < context.nodeNumericNameValidByIndex.size() &&
                                             context.nodeNumericNameValidByIndex[node] != 0u));
            if (numeric_available && sparse_name == nullptr)
            {
                const std::uint64_t numeric = context.nodeNumericNamesByIndex[node];
                if (spqr_index::graph_profile_is_oriented_double(context.spqrIndexInputGraphView))
                {
                    return spqr_index::IndexedSpqrTree::oriented_numeric_graph_node_name(numeric);
                }
                return std::to_string(numeric);
            }
            if (sparse_name != nullptr)
                return *sparse_name;
            return std::to_string(node);
        }

        std::size_t packed_endpoint_count(const Context &context)
        {
            const std::size_t limit = std::numeric_limits<std::size_t>::max();
            if (context.fastSnarlPairs.size() > limit / 2u)
            {
                throw std::length_error("too many haplobubble packed snarl endpoints");
            }
            std::size_t count = context.fastSnarlPairs.size() * 2u;
            for (const auto &clique : context.fastSnarlCliques)
            {
                if (clique.size() < 2u)
                    continue;
                if (count > limit - clique.size())
                {
                    throw std::length_error("too many haplobubble packed snarl endpoints");
                }
                count += clique.size();
            }
            return count;
        }

        template <class ConsumeGroup>
        std::vector<PackedEndpointRequest>
        resolve_packed_endpoint_groups(const Context &context,
                                       const std::vector<std::uint32_t> &unique_plus,
                                       std::size_t endpoint_count, ConsumeGroup &&consume_group)
        {
            std::vector<PackedEndpointRequest> requests;
            requests.reserve(endpoint_count);
            const auto add_request = [&](std::uint32_t side)
            {
                const std::uint32_t node = side >> 1u;
                if (node >= unique_plus.size())
                {
                    throw std::runtime_error(
                        "haplobubble packed snarl endpoint is outside the graph");
                }
                requests.push_back({node, side, requests.size()});
            };
            for (const std::uint64_t pair : context.fastSnarlPairs)
            {
                add_request(static_cast<std::uint32_t>(pair >> 32u));
                add_request(static_cast<std::uint32_t>(pair));
            }
            for (const auto &clique : context.fastSnarlCliques)
            {
                if (clique.size() < 2u)
                    continue;
                for (const std::uint32_t side : clique)
                    add_request(side);
            }
            if (requests.empty())
                return requests;

            radix_sort_u32(requests,
                           [](const PackedEndpointRequest &request) { return request.node; });

            std::vector<IndexedStringName> direct_names;
            direct_names.reserve(context.node2name.size());
            for (const auto &item : context.node2name)
            {
                direct_names.push_back({static_cast<std::uint32_t>(item.first.idx), &item.second});
            }
            radix_sort_u32(direct_names, [](const IndexedStringName &item) { return item.node; });

            std::size_t direct_position = 0u;
            std::size_t spqr_sparse_position = 0u;
            for (std::size_t begin = 0u; begin < requests.size();)
            {
                const std::uint32_t node = requests[begin].node;
                std::size_t end = begin + 1u;
                while (end < requests.size() && requests[end].node == node)
                    ++end;

                const std::string *direct_name =
                    string_name_at(direct_names, direct_position, node);
                const std::string *sparse_name = context.sparseNodeNameAt(node);
                const std::string *spqr_sparse_name = nullptr;
                if (context.spqrIndex)
                {
                    spqr_sparse_name = spqr_string_name_at(
                        context.spqrIndex->graph_node_string_names, spqr_sparse_position, node);
                }
                std::string name = resolve_packed_node_name(context, node, direct_name, sparse_name,
                                                            spqr_sparse_name);
                consume_group(requests, begin, end, node, std::move(name));
                begin = end;
            }
            return requests;
        }

        std::vector<ParsedEndpoint>
        resolve_packed_endpoints(const Context &context,
                                 const std::vector<std::uint32_t> &unique_plus)
        {
            const std::size_t endpoint_count = packed_endpoint_count(context);
            std::vector<ParsedEndpoint> resolved(endpoint_count);
            resolve_packed_endpoint_groups(
                context, unique_plus, endpoint_count,
                [&](const std::vector<PackedEndpointRequest> &requests, std::size_t begin,
                    std::size_t end, std::uint32_t node, std::string &&name)
                {
                    for (std::size_t i = begin; i < end; ++i)
                    {
                        const PackedEndpointRequest &request = requests[i];
                        ParsedEndpoint &endpoint = resolved[request.original_index];
                        endpoint.endpoint.name = name;
                        endpoint.endpoint.reverse = (request.side & 1u) != 0u;
                        endpoint.node = node;
                        endpoint.sign = static_cast<std::uint8_t>(request.side & 1u);
                        endpoint.resolvable = name != "_trash";
                    }
                });
            return resolved;
        }

        void append_compact_id_clique(CompactIdCandidates &result,
                                      std::vector<ParsedIdEndpoint> endpoints,
                                      const std::vector<std::uint32_t> &unique_plus,
                                      const std::vector<std::uint32_t> &unique_minus,
                                      std::vector<std::int64_t> &side_positions,
                                      std::vector<std::size_t> &touched_sides)
        {
            CompactIdSnarlClique clique;
            std::vector<ParsedIdEndpoint> members;
            members.reserve(endpoints.size());
            clique.endpoints.reserve(endpoints.size());
            for (ParsedIdEndpoint &endpoint : endpoints)
            {
                if (endpoint.trash)
                    continue;
                clique.endpoints.push_back(endpoint.side);
                members.push_back(std::move(endpoint));
            }
            if (members.size() < 2u)
                return;

            append_trivial_pairs(members, true, unique_plus, unique_minus, side_positions,
                                 touched_sides, clique.trivial_pairs,
                                 [](const ParsedIdEndpoint &left, const ParsedIdEndpoint &right)
                                 { return left.side.name == right.side.name; });
            result.snarls.push_back(std::move(clique));
        }

        NameId ensure_lazy_packed_name_id(const Context &context, std::uint32_t node,
                                          CompactIdCandidates &result,
                                          std::vector<NameId> &node_name_ids,
                                          std::vector<std::uint8_t> &node_trash)
        {
            constexpr NameId invalid_name = std::numeric_limits<NameId>::max();
            if (node >= node_name_ids.size())
            {
                throw std::runtime_error("haplobubble packed snarl endpoint is outside the graph");
            }
            if (node_name_ids[node] != invalid_name || node_trash[node] != 0u)
            {
                return node_name_ids[node];
            }

            const std::string *direct_name = nullptr;
            const auto direct_found = context.node2name.find(spqr_compat::node{node});
            if (direct_found != context.node2name.end())
            {
                direct_name = &direct_found->second;
            }
            const std::string *sparse_name = context.sparseNodeNameAt(node);
            const std::string *spqr_sparse_name = nullptr;
            if (context.spqrIndex)
            {
                spqr_sparse_name =
                    spqr_string_name_lookup(context.spqrIndex->graph_node_string_names, node);
            }
            std::string name =
                resolve_packed_node_name(context, node, direct_name, sparse_name, spqr_sparse_name);
            if (name == "_trash")
            {
                node_trash[node] = 1u;
                return invalid_name;
            }
            if (result.names.size() >= static_cast<std::size_t>(std::numeric_limits<NameId>::max()))
            {
                throw std::length_error("too many distinct haplobubble candidate names");
            }
            const NameId id = static_cast<NameId>(result.names.size());
            result.names.push_back(std::move(name));
            node_name_ids[node] = id;
            return id;
        }

        std::uint64_t packed_pair_unoriented_node_key(std::uint64_t pair)
        {
            std::uint32_t first = static_cast<std::uint32_t>(pair >> 32u) >> 1u;
            std::uint32_t second = static_cast<std::uint32_t>(pair) >> 1u;
            if (second < first)
                std::swap(first, second);
            return (static_cast<std::uint64_t>(first) << 32u) | static_cast<std::uint64_t>(second);
        }

        bool packed_pair_is_trivial(std::uint64_t pair,
                                    const std::vector<std::uint32_t> &unique_plus,
                                    const std::vector<std::uint32_t> &unique_minus)
        {
            const std::uint32_t first_side = static_cast<std::uint32_t>(pair >> 32u);
            const std::uint32_t second_side = static_cast<std::uint32_t>(pair);
            const std::uint32_t first_node = first_side >> 1u;
            const std::uint32_t second_node = second_side >> 1u;
            const std::uint8_t first_sign = static_cast<std::uint8_t>(first_side & 1u);
            const std::uint8_t second_sign = static_cast<std::uint8_t>(second_side & 1u);
            if (first_node >= unique_plus.size() || second_node >= unique_plus.size() ||
                unique_minus.size() != unique_plus.size())
            {
                return false;
            }
            const std::uint32_t first_neighbor =
                first_sign == 0u ? unique_plus[first_node] : unique_minus[first_node];
            const std::uint32_t second_neighbor =
                second_sign == 0u ? unique_plus[second_node] : unique_minus[second_node];
            return first_neighbor == second_node && second_neighbor == first_node;
        }

        ParsedIdEndpoint lazy_packed_id_endpoint(const Context &context, std::uint32_t side,
                                                 CompactIdCandidates &result,
                                                 std::vector<NameId> &node_name_ids,
                                                 std::vector<std::uint8_t> &node_trash)
        {
            constexpr NameId invalid_name = std::numeric_limits<NameId>::max();
            const std::uint32_t node = side >> 1u;
            const NameId id =
                ensure_lazy_packed_name_id(context, node, result, node_name_ids, node_trash);
            ParsedIdEndpoint endpoint;
            endpoint.node = node;
            endpoint.sign = static_cast<std::uint8_t>(side & 1u);
            endpoint.trash = id == invalid_name;
            endpoint.resolvable = !endpoint.trash;
            endpoint.side = {endpoint.trash ? 0u : id, (side & 1u) != 0u};
            return endpoint;
        }

        void append_compact_id_pair(CompactIdCandidates &result, const ParsedIdEndpoint &first,
                                    const ParsedIdEndpoint &second,
                                    const std::vector<std::uint32_t> &unique_plus,
                                    const std::vector<std::uint32_t> &unique_minus,
                                    std::uint8_t topology_mask = TopologySnarl,
                                    bool force_nontrivial = false)
        {
            if (first.trash || second.trash)
                return;
            // Keep two endpoint snarls as a CompactIdPair, not a heap vector per pair
            if (first.side.name == second.side.name)
                return;

            bool nontrivial = true;
            if (!force_nontrivial && first.resolvable && second.resolvable &&
                first.node < unique_plus.size() && second.node < unique_plus.size())
            {
                const auto neighbor_of = [&](const ParsedIdEndpoint &endpoint) {
                    return endpoint.sign == 0u ? unique_plus[endpoint.node]
                                               : unique_minus[endpoint.node];
                };
                const std::uint32_t first_neighbor = neighbor_of(first);
                if (first_neighbor == second.node && neighbor_of(second) == first.node)
                {
                    nontrivial = false;
                }
            }

            CompactIdPair pair;
            pair.first = first.side;
            pair.second = second.side;
            pair.topology_mask = topology_mask;
            pair.nontrivial_topology_mask = nontrivial ? topology_mask : 0u;
            result.explicit_pairs.push_back(pair);
        }

        template <class Parsed, class Append>
        void consume_packed_endpoint_batches(const Context &context,
                                             std::vector<Parsed> &packed_endpoints, Append &&append)
        {
            std::size_t packed_position = 0u;
            const auto consume = [&](std::size_t size)
            {
                if (size < 2u)
                    return;
                if (packed_position > packed_endpoints.size() ||
                    size > packed_endpoints.size() - packed_position)
                {
                    throw std::logic_error(
                        "haplobubble packed endpoint batch ended before its snarl factors");
                }
                std::vector<Parsed> endpoints;
                endpoints.reserve(size);
                for (std::size_t i = 0u; i < size; ++i)
                {
                    endpoints.push_back(std::move(packed_endpoints[packed_position++]));
                }
                append(std::move(endpoints));
            };

            for (std::size_t i = 0u; i < context.fastSnarlPairs.size(); ++i)
            {
                consume(2u);
            }
            for (const auto &clique : context.fastSnarlCliques)
                consume(clique.size());
            if (packed_position != packed_endpoints.size())
            {
                throw std::logic_error(
                    "haplobubble packed endpoint batch outlived its snarl factors");
            }
        }

    }

    Endpoint parse_snarl_endpoint(std::string_view oriented_name)
    {
        return factory_endpoint_from_oriented_name(oriented_name, "snarl");
    }

    namespace
    {

        CompactCandidates extract_snarl_factors_impl(const Context &context,
                                                     bool enforce_strict_storage)
        {
            if (enforce_strict_storage &&
                context.strictBubbleMode != Context::StrictBubbleMode::None)
            {
                if (!context.node2name.empty())
                {
                    throw std::runtime_error(
                        "haplobubble strict direct route reached non-compact node-name storage; "
                        "rebuild the graph with compact name tables");
                }
                if (!context.snarls.empty())
                {
                    throw std::runtime_error(
                        "haplobubble strict direct route reached the string snarl fallback; "
                        "the compact SPQR factor stream is incomplete");
                }
            }
            std::vector<std::uint32_t> unique_plus;
            std::vector<std::uint32_t> unique_minus;
            build_unique_real_neighbors(context, unique_plus, unique_minus);

            CompactCandidates result;
            std::vector<std::int64_t> side_positions;
            if (unique_plus.size() > std::numeric_limits<std::size_t>::max() / 2u)
            {
                throw std::runtime_error("haplobubble graph has too many oriented endpoints");
            }
            side_positions.assign(unique_plus.size() * 2u, -1);
            std::vector<std::size_t> touched_sides;
            std::vector<ParsedEndpoint> packed_endpoints =
                resolve_packed_endpoints(context, unique_plus);
            consume_packed_endpoint_batches(context, packed_endpoints,
                                            [&](std::vector<ParsedEndpoint> endpoints)
                                            {
                                                append_compact_clique(
                                                    result, std::move(endpoints), true, unique_plus,
                                                    unique_minus, side_positions, touched_sides);
                                            });

            if (context.snarls.empty())
                return result;

            // name2node may be empty, so rebuild it only when a fallback clique needs it
            std::unordered_map<std::string, spqr_compat::node> fallback_name_to_node;
            const auto *name_to_node = &context.name2node;
            if (name_to_node->empty())
            {
                fallback_name_to_node.reserve(context.node2name.size());
                for (const auto &item : context.node2name)
                {
                    fallback_name_to_node.emplace(item.second, item.first);
                }
                name_to_node = &fallback_name_to_node;
            }
            for (const auto &source : context.snarls)
            {
                if (source.size() < 2)
                    continue;
                std::vector<ParsedEndpoint> endpoints;
                endpoints.reserve(source.size());
                for (const std::string &endpoint : source)
                {
                    ParsedEndpoint parsed;
                    if (!parse_endpoint(endpoint, *name_to_node, parsed))
                    {
                        throw std::runtime_error(
                            "haplobubble snarl candidate has a malformed endpoint '" + endpoint +
                            "'");
                    }
                    endpoints.push_back(std::move(parsed));
                }
                append_compact_clique(result, std::move(endpoints), true, unique_plus, unique_minus,
                                      side_positions, touched_sides);
            }
            return result;
        }

    }

    CompactCandidates extract_snarl_factors(const Context &context)
    {
        return extract_snarl_factors_impl(context, true);
    }

    CompactCandidates extract_snarl_factors_for_pair_export(const Context &context)
    {
        if (context.strictBubbleMode == Context::StrictBubbleMode::None)
        {
            throw std::logic_error("pair export named snarl extraction requires the strict route");
        }
        return extract_snarl_factors_impl(context, false);
    }

    CompactIdCandidates extract_snarl_factors_id(const Context &context)
    {
        if (context.strictBubbleMode == Context::StrictBubbleMode::None)
        {
            throw std::logic_error(
                "haplobubble ID-only snarl extraction is reserved for the strict route");
        }
        if (!context.snarls.empty())
        {
            throw std::runtime_error(
                "haplobubble strict direct route reached the string snarl fallback; "
                "the compact SPQR factor stream is incomplete");
        }

        CompactIdCandidates result;
        const std::size_t fast_pair_count = context.fastSnarlPairs.size();
        const std::size_t fast_clique_count = context.fastSnarlCliques.size();
        std::vector<std::uint64_t> unique_two_sep_storage;
        const std::vector<std::uint64_t> *unique_two_sep_pairs = nullptr;
        if (!context.fastTwoSepPairs.empty())
        {
            if (context.fastTwoSepPairsSortedUnique)
            {
                unique_two_sep_pairs = &context.fastTwoSepPairs;
            }
            else
            {
                unique_two_sep_storage = context.fastTwoSepPairs;
                std::sort(unique_two_sep_storage.begin(), unique_two_sep_storage.end());
                unique_two_sep_storage.erase(
                    std::unique(unique_two_sep_storage.begin(), unique_two_sep_storage.end()),
                    unique_two_sep_storage.end());
                unique_two_sep_pairs = &unique_two_sep_storage;
            }
        }
        const std::size_t fast_two_sep_pair_count =
            unique_two_sep_pairs == nullptr ? 0u : unique_two_sep_pairs->size();
        const bool use_two_sep_universe = context.fastTwoSepPairsEnabled;
        const bool pure_two_sep_universe =
            use_two_sep_universe && fast_pair_count == 0u && fast_clique_count == 0u;
        // In 2 separation mode the candidates are the 2 separation pairs, so no pair means no result
        if (use_two_sep_universe && fast_two_sep_pair_count == 0u)
            return result;
        if (!use_two_sep_universe && fast_pair_count == 0u && fast_clique_count == 0u &&
            fast_two_sep_pair_count == 0u)
        {
            return result;
        }

        std::vector<std::uint32_t> unique_plus;
        std::vector<std::uint32_t> unique_minus;
        const bool debug_timing = haplobubble_detail_timing_enabled();
        const auto unique_start = haplobubble_now();
        UniqueNeighborBuildStats unique_stats;
        unique_stats.node_count = context.G.numberOfNodes();
        if (!pure_two_sep_universe)
        {
            unique_stats = build_unique_real_neighbors_adaptive(context, unique_plus, unique_minus);
        }
        if (debug_timing)
        {
            std::cerr << "[HAPLOBUBBLE_DETAIL] unique_real_neighbors ms="
                      << haplobubble_elapsed_ms(unique_start)
                      << " nodes=" << unique_stats.node_count
                      << " active=" << unique_stats.active_count
                      << " sparse=" << (unique_stats.sparse_active_route ? 1 : 0)
                      << " needed_trash=" << unique_stats.needed_trash_count
                      << " pure_two_sep=" << (pure_two_sep_universe ? 1 : 0) << "\n";
        }
        release_graph_storage_after_unique_neighbors(context);

        const std::size_t explicit_pair_reserve = use_two_sep_universe
                                                      ? fast_two_sep_pair_count
                                                      : fast_pair_count + fast_two_sep_pair_count;
        if (explicit_pair_reserve > result.explicit_pairs.max_size() ||
            (!use_two_sep_universe && fast_clique_count > result.snarls.max_size()))
        {
            throw std::length_error("too many compact haplobubble topology factors");
        }
        result.explicit_pairs.reserve(explicit_pair_reserve);
        if (!use_two_sep_universe)
            result.snarls.reserve(fast_clique_count);

        std::vector<std::int64_t> side_positions;
        std::vector<std::size_t> touched_sides;
        if (fast_clique_count != 0u)
        {
            if (unique_plus.size() > std::numeric_limits<std::size_t>::max() / 2u)
            {
                throw std::runtime_error("haplobubble graph has too many oriented endpoints");
            }
            side_positions.assign(unique_plus.size() * 2u, -1);
        }
        constexpr NameId invalid_name = std::numeric_limits<NameId>::max();
        const std::size_t node_lookup_size =
            pure_two_sep_universe ? unique_stats.node_count : unique_plus.size();
        std::vector<NameId> node_name_ids(node_lookup_size, invalid_name);
        std::vector<std::uint8_t> node_trash(node_lookup_size, 0u);

        std::vector<std::uint64_t> snarl_pair_node_keys;
        std::vector<std::uint64_t> snarl_nontrivial_pair_node_keys;
        if (use_two_sep_universe && unique_two_sep_pairs != nullptr &&
            (!context.fastSnarlPairs.empty() || fast_clique_count != 0u))
        {
            std::vector<std::uint64_t> two_sep_node_keys;
            two_sep_node_keys.reserve(unique_two_sep_pairs->size());
            for (const std::uint64_t pair : *unique_two_sep_pairs)
            {
                two_sep_node_keys.push_back(packed_pair_unoriented_node_key(pair));
            }
            std::sort(two_sep_node_keys.begin(), two_sep_node_keys.end());
            two_sep_node_keys.erase(std::unique(two_sep_node_keys.begin(), two_sep_node_keys.end()),
                                    two_sep_node_keys.end());
            const auto in_two_sep_universe = [&](std::uint64_t key)
            { return std::binary_search(two_sep_node_keys.begin(), two_sep_node_keys.end(), key); };
            const auto append_snarl_key = [&](std::uint32_t first_side, std::uint32_t second_side)
            {
                const std::uint64_t packed = (static_cast<std::uint64_t>(first_side) << 32u) |
                                             static_cast<std::uint64_t>(second_side);
                const std::uint64_t key = packed_pair_unoriented_node_key(packed);
                if (!in_two_sep_universe(key))
                    return;
                snarl_pair_node_keys.push_back(key);
                if (!packed_pair_is_trivial(packed, unique_plus, unique_minus))
                {
                    snarl_nontrivial_pair_node_keys.push_back(key);
                }
            };
            snarl_pair_node_keys.reserve(std::min<std::size_t>(
                fast_two_sep_pair_count, context.fastSnarlPairs.size() + 1024u));
            snarl_nontrivial_pair_node_keys.reserve(snarl_pair_node_keys.capacity());
            for (const std::uint64_t pair : context.fastSnarlPairs)
            {
                append_snarl_key(static_cast<std::uint32_t>(pair >> 32u),
                                 static_cast<std::uint32_t>(pair));
            }
            for (const auto &clique : context.fastSnarlCliques)
            {
                for (std::size_t i = 0u; i < clique.size(); ++i)
                {
                    for (std::size_t j = i + 1u; j < clique.size(); ++j)
                    {
                        append_snarl_key(clique[i], clique[j]);
                    }
                }
            }
            std::sort(snarl_pair_node_keys.begin(), snarl_pair_node_keys.end());
            snarl_pair_node_keys.erase(
                std::unique(snarl_pair_node_keys.begin(), snarl_pair_node_keys.end()),
                snarl_pair_node_keys.end());
            std::sort(snarl_nontrivial_pair_node_keys.begin(),
                      snarl_nontrivial_pair_node_keys.end());
            snarl_nontrivial_pair_node_keys.erase(
                std::unique(snarl_nontrivial_pair_node_keys.begin(),
                            snarl_nontrivial_pair_node_keys.end()),
                snarl_nontrivial_pair_node_keys.end());
        }

        if (!use_two_sep_universe)
        {
            for (const std::uint64_t pair : context.fastSnarlPairs)
            {
                ParsedIdEndpoint first =
                    lazy_packed_id_endpoint(context, static_cast<std::uint32_t>(pair >> 32u),
                                            result, node_name_ids, node_trash);
                ParsedIdEndpoint second = lazy_packed_id_endpoint(
                    context, static_cast<std::uint32_t>(pair), result, node_name_ids, node_trash);
                append_compact_id_pair(result, first, second, unique_plus, unique_minus);
            }
        }
        if (unique_two_sep_pairs != nullptr && !unique_two_sep_pairs->empty())
        {
            for (const std::uint64_t pair : *unique_two_sep_pairs)
            {
                ParsedIdEndpoint first =
                    lazy_packed_id_endpoint(context, static_cast<std::uint32_t>(pair >> 32u),
                                            result, node_name_ids, node_trash);
                ParsedIdEndpoint second = lazy_packed_id_endpoint(
                    context, static_cast<std::uint32_t>(pair), result, node_name_ids, node_trash);
                const std::uint64_t bare_key = packed_pair_unoriented_node_key(pair);
                std::uint8_t topology_mask = TopologyTwoSep;
                std::uint8_t nontrivial_topology_mask = TopologyTwoSep;
                if (!snarl_pair_node_keys.empty() &&
                    std::binary_search(snarl_pair_node_keys.begin(), snarl_pair_node_keys.end(),
                                       bare_key))
                {
                    topology_mask = static_cast<std::uint8_t>(topology_mask | TopologySnarl);
                }
                if (!snarl_nontrivial_pair_node_keys.empty() &&
                    std::binary_search(snarl_nontrivial_pair_node_keys.begin(),
                                       snarl_nontrivial_pair_node_keys.end(), bare_key))
                {
                    nontrivial_topology_mask =
                        static_cast<std::uint8_t>(nontrivial_topology_mask | TopologySnarl);
                }
                const std::size_t before_append = result.explicit_pairs.size();
                append_compact_id_pair(result, first, second, unique_plus, unique_minus,
                                       topology_mask, true);
                if (result.explicit_pairs.size() != before_append)
                {
                    result.explicit_pairs.back().nontrivial_topology_mask =
                        nontrivial_topology_mask;
                }
            }
        }
        if (!use_two_sep_universe)
        {
            for (const auto &clique : context.fastSnarlCliques)
            {
                const std::size_t size = clique.size();
                if (size < 2u)
                    continue;
                std::vector<ParsedIdEndpoint> endpoints;
                endpoints.reserve(size);
                for (const std::uint32_t side : clique)
                {
                    endpoints.push_back(
                        lazy_packed_id_endpoint(context, side, result, node_name_ids, node_trash));
                }
                append_compact_id_clique(result, std::move(endpoints), unique_plus, unique_minus,
                                         side_positions, touched_sides);
            }
        }
        return result;
    }

    std::vector<CandidatePair> extract_superbubble_candidates(const Context &context)
    {
        std::vector<CandidatePair> result;
        result.reserve(context.superbubbles.size());
        const auto out_neighbors = collect_superbubble_out_neighbors(context);
        for (const auto &pair : context.superbubbles)
        {
            CandidatePair candidate;
            candidate.first = endpoint_from_oriented_name(
                GraphIO::contextGraphNodeName(context, pair.first), "superbubble");
            candidate.second = endpoint_from_oriented_name(
                GraphIO::contextGraphNodeName(context, pair.second), "superbubble");
            if (candidate.first.name == candidate.second.name)
                continue;
            candidate.topology_mask = TopologySuperbubble;
            if (pair.first.idx >= out_neighbors.size())
            {
                throw std::runtime_error("haplobubble superbubble source is outside the graph");
            }
            const SuperbubbleOutNeighbor &source = out_neighbors[pair.first.idx];
            if (!source.active || !source.seen || source.has_other ||
                source.neighbor != pair.second)
            {
                candidate.nontrivial_topology_mask = TopologySuperbubble;
            }
            result.push_back(std::move(candidate));
        }
        return result;
    }

    std::vector<CandidatePair> extract_ultrabubble_candidates(const Context &context,
                                                              bool mark_nontrivial)
    {
        std::vector<CandidatePair> result;
        result.reserve(context.ultrabubbleIncPacked.size());
        for (const auto &pair : context.ultrabubbleIncPacked)
        {
            const std::uint32_t first_id = pair.first >> 1u;
            const std::uint32_t second_id = pair.second >> 1u;
            if (first_id >= context.ubNodeNames.size() || second_id >= context.ubNodeNames.size())
            {
                throw std::runtime_error(
                    "haplobubble ultrabubble candidate endpoint is outside the node-name table");
            }
            if (context.ubNodeNames[first_id] == context.ubNodeNames[second_id])
            {
                continue;
            }
            CandidatePair candidate;
            candidate.first = {context.ubNodeNames[first_id], (pair.first & 1u) == 0u};
            candidate.second = {context.ubNodeNames[second_id], (pair.second & 1u) == 0u};
            candidate.topology_mask = TopologyUltrabubble;
            if (mark_nontrivial)
            {
                candidate.nontrivial_topology_mask = TopologyUltrabubble;
            }
            result.push_back(std::move(candidate));
        }
        return result;
    }

    // Runs the isobubble and allobubble commands. Reads the haplotype paths of a GFA or GBZ file
    // and checks the input file did not change during the run.
    namespace
    {

        struct SourceIdentity
        {
            std::uintmax_t device = 0;
            std::uintmax_t inode = 0;
            std::intmax_t size = 0;
            std::intmax_t mtime_seconds = 0;
            std::intmax_t mtime_nanoseconds = 0;
            std::intmax_t ctime_seconds = 0;
            std::intmax_t ctime_nanoseconds = 0;
        };

        bool operator==(const SourceIdentity &left, const SourceIdentity &right)
        {
            return left.device == right.device && left.inode == right.inode &&
                   left.size == right.size && left.mtime_seconds == right.mtime_seconds &&
                   left.mtime_nanoseconds == right.mtime_nanoseconds &&
                   left.ctime_seconds == right.ctime_seconds &&
                   left.ctime_nanoseconds == right.ctime_nanoseconds;
        }

        bool haplobubble_debug_timing_enabled()
        {
            return false;
        }

        bool haplobubble_async_gfa_evidence_enabled()
        {
            const char *value = std::getenv("BF_HAPLOBUBBLE_ASYNC_GFA_EVIDENCE");
            if (value == nullptr)
                return true;
            return value[0] != '\0' && value[0] != '0';
        }

        class ScopedHaplobubbleTimer
        {
          public:
            explicit ScopedHaplobubbleTimer(const char *label)
                : label_(label), enabled_(haplobubble_debug_timing_enabled()), start_{}
            {
                if (enabled_)
                    std::cerr << "[HAPLOBUBBLE_TIMING] start " << label_ << "\n";
            }

            ~ScopedHaplobubbleTimer()
            {
                if (!enabled_)
                    return;
                const auto end = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(end - start_).count();
                std::cerr << "[HAPLOBUBBLE_TIMING] end " << label_ << " ms=" << ms << "\n";
            }

          private:
            const char *label_;
            bool enabled_;
            std::chrono::steady_clock::time_point start_;
        };

        SourceIdentity source_identity(const std::string &path)
        {
            struct stat metadata
            {
            };
            if (::stat(path.c_str(), &metadata) != 0)
            {
                throw std::runtime_error("cannot stat direct path-evidence source '" + path +
                                         "': " + std::string(std::strerror(errno)));
            }

            SourceIdentity result;
            result.device = static_cast<std::uintmax_t>(metadata.st_dev);
            result.inode = static_cast<std::uintmax_t>(metadata.st_ino);
            result.size = static_cast<std::intmax_t>(metadata.st_size);
#if defined(__APPLE__)
            result.mtime_seconds = static_cast<std::intmax_t>(metadata.st_mtimespec.tv_sec);
            result.mtime_nanoseconds = static_cast<std::intmax_t>(metadata.st_mtimespec.tv_nsec);
            result.ctime_seconds = static_cast<std::intmax_t>(metadata.st_ctimespec.tv_sec);
            result.ctime_nanoseconds = static_cast<std::intmax_t>(metadata.st_ctimespec.tv_nsec);
#else
            result.mtime_seconds = static_cast<std::intmax_t>(metadata.st_mtim.tv_sec);
            result.mtime_nanoseconds = static_cast<std::intmax_t>(metadata.st_mtim.tv_nsec);
            result.ctime_seconds = static_cast<std::intmax_t>(metadata.st_ctim.tv_sec);
            result.ctime_nanoseconds = static_cast<std::intmax_t>(metadata.st_ctim.tv_nsec);
#endif
            return result;
        }

        struct PreparedEvidenceCache
        {
            bool ready = false;
            std::string source_path;
            SourceIdentity source;
            CompactEvidence evidence;
            bool evidence_ready = false;
            bool defer_gfa_compact_evidence = false;
            bool defer_gbz_compact_evidence = false;
            std::future<CompactEvidence> async_gfa_compact_evidence;
            GBZParser::StreamedPathSource gbz_source;
        };

        // Kept here as a static, so Context does not need a new field
        PreparedEvidenceCache &prepared_evidence_cache()
        {
            static PreparedEvidenceCache cache;
            return cache;
        }

        void release_direct_solve_state_after_extraction(const Context &context)
        {
            // Free the solver buffers before build_compact_index to lower peak memory
            Context &C = const_cast<Context &>(context);

            C.G.clear();
            C.inDeg.clear();
            C.outDeg.clear();
            C.isEntry.clear();
            C.isExit.clear();
            C._edge2types.clear();
            C._edge2cnt.clear();
            C._goodCutVertices.clear();
            release_storage(C._edges);

            C.spqrIndex.reset();
            C.spqrIndexBubbleEdgeTypesChecked = false;
            C.spqrIndexHasCompleteBubbleEdgeTypes = false;
            C.spqrIndexInputLoaded = false;
            C.directSpqrInputGraphEdgesMaterialized = false;
            release_storage(C.directSpqrGraphEdgeTypePairs);
            release_storage(C.directSpqrGraphComponents);
            release_storage(C.directSpqrGraphComponentNodes);
            release_storage(C.directSpqrGraphComponentEdges);

            release_storage(C.name2node);
            release_storage(C.node2name);
            release_storage(C.nodeNamesByIndex);
            release_storage(C.nodeBpLengthsByIndex);
            release_storage(C.segmentBpLengthsByName);
            release_storage(C.nodeNumericNamesByIndex);
            release_storage(C.nodeNumericNameValidByIndex);
            release_storage(C.sparseNodeNameOrdinalByIndex);
            release_storage(C.sparseNodeNames);
            release_storage(C.isTrashNodeByIndex);
            release_storage(C.inputHaplotypePaths);
            release_storage(C.inputHaplotypeSteps);
            release_storage(C.mixedSelfLoopByNodeIndex);
            release_storage(C.mixedSelfLoopAdjacencyOffsets);
            release_storage(C.mixedSelfLoopAdjacency);

            release_storage(C.superbubbles);
            release_storage(C.snarls);
            C.fastSnarlPairsEnabled = false;
            C.fastTwoSepPairsEnabled = false;
            release_storage(C.fastSnarlPairs);
            release_storage(C.fastSnarlCliques);
            release_storage(C.fastTwoSepPairs);
            C.fastTwoSepPairsSortedUnique = true;
            release_storage(C.nodeByGlobalId);
            release_storage(C.ultrabubbleIncidences);
            release_storage(C.ultrabubbleIncPacked);
            release_storage(C.ubIsTip);
            release_storage(C.ubNodeNames);
            release_storage(C.ubOffset);
            release_storage(C.ubEdges);
            release_storage(C.ubClsdText);
            C.ubNumNodes = 0;
        }

        [[noreturn]] void fail_source_changed(const std::string &path, const char *phase)
        {
            throw std::runtime_error("direct path evidence source changed " + std::string(phase) +
                                     " loading: '" + path + "'");
        }

        CompactEvidence read_original_gfa_compact_evidence_checked(const std::string &path,
                                                                   const SourceIdentity &expected)
        {
            SourceIdentity before;
            try
            {
                before = source_identity(path);
            }
            catch (const std::exception &)
            {
                fail_source_changed(path, "before");
            }
            if (!(before == expected))
            {
                fail_source_changed(path, "before");
            }

            CompactEvidence evidence = read_gfa_compact_evidence(path);

            SourceIdentity after;
            try
            {
                after = source_identity(path);
            }
            catch (const std::exception &)
            {
                fail_source_changed(path, "after");
            }
            if (!(after == expected))
            {
                fail_source_changed(path, "during");
            }
            return evidence;
        }

        void verify_prepared_source(const PreparedEvidenceCache &cache, const Context &context,
                                    const char *phase)
        {
            if (!cache.ready || cache.source_path != context.graphPath)
            {
                throw std::runtime_error("direct path evidence was not prepared for input '" +
                                         context.graphPath + "'");
            }
            SourceIdentity current;
            try
            {
                current = source_identity(context.graphPath);
            }
            catch (const std::exception &)
            {
                fail_source_changed(context.graphPath, phase);
            }
            if (!(current == cache.source))
            {
                fail_source_changed(context.graphPath, phase);
            }
        }

        std::string lowercase(std::string value)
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

        bool has_suffix(const std::string &value, const char *suffix)
        {
            const std::string lowered = lowercase(value);
            const std::string expected(suffix);
            return lowered.size() >= expected.size() &&
                   lowered.compare(lowered.size() - expected.size(), expected.size(), expected) ==
                       0;
        }

        bool is_gbz_path(const std::string &path)
        {
            return has_suffix(path, ".gbz") || has_suffix(path, ".gbz.gz") ||
                   has_suffix(path, ".gbz.bgz") || has_suffix(path, ".gbz.bz2") ||
                   has_suffix(path, ".gbz.xz");
        }

        class MaterializedInput
        {
          public:
            explicit MaterializedInput(const Context &context) : path_(context.graphPath)
            {
                if (context.compression != Context::Compression::None)
                {
                    temporary_path_ =
                        GraphIO::decompressInputToTempFile(context.graphPath, context.compression);
                    path_ = temporary_path_;
                }
            }

            ~MaterializedInput()
            {
                if (!temporary_path_.empty())
                    std::remove(temporary_path_.c_str());
            }

            MaterializedInput(const MaterializedInput &) = delete;
            MaterializedInput &operator=(const MaterializedInput &) = delete;

            const std::string &path() const noexcept { return path_; }

          private:
            std::string path_;
            std::string temporary_path_;
        };

        CompactSelection compact_selection(Context::StrictBubbleMode mode)
        {
            switch (mode)
            {
            case Context::StrictBubbleMode::Iso:
                return CompactSelection::Iso;
            case Context::StrictBubbleMode::Allo:
                return CompactSelection::Allo;
            case Context::StrictBubbleMode::All:
                return CompactSelection::All;
            case Context::StrictBubbleMode::Haplo:
                return CompactSelection::Haplo;
            case Context::StrictBubbleMode::None:
                break;
            }
            throw std::logic_error("haplobubble compact output requested without a command mode");
        }

        const char *strict_tsv_default_name(Context::StrictBubbleMode mode)
        {
            switch (mode)
            {
            case Context::StrictBubbleMode::Iso:
                return "isobubbles.tsv";
            case Context::StrictBubbleMode::Allo:
                return "allobubbles.tsv";
            case Context::StrictBubbleMode::All:
                return "bubbles.tsv";
            case Context::StrictBubbleMode::Haplo:
                return "haplobubbles.tsv";
            case Context::StrictBubbleMode::None:
                break;
            }
            throw std::logic_error("haplobubble TSV output requested without a command mode");
        }

        bool path_ends_with_separator(const std::string &path)
        {
            return !path.empty() && (path.back() == '/' || path.back() == '\\');
        }

        bool path_is_existing_directory(const std::string &path)
        {
            struct stat metadata
            {
            };
            return ::stat(path.c_str(), &metadata) == 0 && S_ISDIR(metadata.st_mode);
        }

        std::string join_output_path(const std::string &directory, const char *filename)
        {
            if (directory.empty() || path_ends_with_separator(directory))
            {
                return directory + filename;
            }
            return directory + "/" + filename;
        }

        bool strict_binary_cache_requested(const Context &context)
        {
            return has_suffix(context.outputPath, ".bfpairs") &&
                   !path_ends_with_separator(context.outputPath) &&
                   !path_is_existing_directory(context.outputPath);
        }

        std::string strict_visible_output_path(const Context &context)
        {
            if (path_ends_with_separator(context.outputPath) ||
                path_is_existing_directory(context.outputPath))
            {
                return join_output_path(context.outputPath,
                                        strict_tsv_default_name(context.strictBubbleMode));
            }
            return context.outputPath;
        }

        void write_strict_index_output(const Context &context, const CompactIndex &index)
        {
            if (strict_binary_cache_requested(context))
            {
                atomic_output::write_file(context.outputPath, "haplobubble compact cache output",
                                          [&](std::FILE *output)
                                          { write_compact_index(output, index); });
                return;
            }
            if ((path_ends_with_separator(context.outputPath) ||
                 path_is_existing_directory(context.outputPath)) &&
                context.strictBubbleMode == Context::StrictBubbleMode::All)
            {
                const std::string bubbles_path =
                    join_output_path(context.outputPath, "bubbles.tsv");
                atomic_output::write_file(
                    bubbles_path, "haplobubble all TSV output", [&](std::FILE *output)
                    { write_compact_tsv(output, index, CompactSelection::All); });
                return;
            }
            const std::string output_path = strict_visible_output_path(context);
            atomic_output::write_file(output_path, "haplobubble TSV output",
                                      [&](std::FILE *output) { write_compact_tsv(output, index); });
        }

        void ensure_direct_compact_evidence_loaded(PreparedEvidenceCache &cache,
                                                   const Context &context, const char *phase)
        {
            verify_prepared_source(cache, context, phase);
            if (cache.evidence_ready)
                return;
            if (!cache.defer_gfa_compact_evidence)
            {
                throw std::runtime_error(
                    "direct compact path evidence was not supplied by the graph reader");
            }

            CompactEvidence evidence;
            if (cache.async_gfa_compact_evidence.valid())
            {
                evidence = cache.async_gfa_compact_evidence.get();
                verify_prepared_source(cache, context, "after async compact evidence");
            }
            else if (context.compression == Context::Compression::None)
            {
                evidence =
                    read_original_gfa_compact_evidence_checked(context.graphPath, cache.source);
            }
            else
            {
                MaterializedInput input(context);
                evidence = read_gfa_compact_evidence(input.path());
                SourceIdentity after;
                try
                {
                    after = source_identity(context.graphPath);
                }
                catch (const std::exception &)
                {
                    fail_source_changed(context.graphPath, "after");
                }
                if (!(after == cache.source))
                {
                    fail_source_changed(context.graphPath, "during");
                }
            }

            cache.evidence = std::move(evidence);
            cache.evidence_ready = true;
            cache.defer_gfa_compact_evidence = false;
        }

    }

    void prepare_direct_path_evidence(const Context &context)
    {
        PreparedEvidenceCache &cache = prepared_evidence_cache();
        cache = PreparedEvidenceCache{};

        if (context.strictBubbleMode == Context::StrictBubbleMode::None)
        {
            throw std::logic_error(
                "haplobubble direct path evidence requested without a command mode");
        }
        const SourceIdentity before = source_identity(context.graphPath);
        if (context.inputFormat == Context::InputFormat::SpqrIndex)
        {
            // The .spqri index is loaded later, but each later run still checks it is the same file
            cache.source_path = context.graphPath;
            cache.source = before;
            cache.ready = true;
            return;
        }
        if (!context.gfaInput)
        {
            throw std::runtime_error(
                "isobubbles, allobubbles and all require GFA, GBZ, or .spqri input");
        }

        const bool gbz = is_gbz_path(context.graphPath);
        if (gbz)
        {
            const SourceIdentity after = source_identity(context.graphPath);
            if (!(before == after))
                fail_source_changed(context.graphPath, "during");
            cache.source_path = context.graphPath;
            cache.source = after;
            cache.ready = true;
            cache.defer_gbz_compact_evidence = true;
            return;
        }

        cache.source_path = context.graphPath;
        cache.source = before;
        cache.defer_gfa_compact_evidence = true;
        if (context.compression == Context::Compression::None &&
            haplobubble_async_gfa_evidence_enabled())
        {
            const std::string path = context.graphPath;
            const SourceIdentity source = cache.source;
            try
            {
                cache.async_gfa_compact_evidence = std::async(
                    std::launch::async, [path, source]()
                    { return read_original_gfa_compact_evidence_checked(path, source); });
            }
            catch (const std::system_error &error)
            {
                std::cerr << "Warning: could not start async GFA compact "
                             "evidence loader; falling back to synchronous load: "
                          << error.what() << "\n";
                cache.async_gfa_compact_evidence = std::future<CompactEvidence>{};
            }
        }
        cache.ready = true;
    }

    void verify_direct_input_identity(const Context &context, const char *phase)
    {
        if (phase == nullptr || *phase == '\0')
            phase = "before";
        verify_prepared_source(prepared_evidence_cache(), context, phase);
    }

    std::vector<EvidencePath> take_prepared_direct_path_evidence(const Context &context)
    {
        PreparedEvidenceCache &cache = prepared_evidence_cache();
        ensure_direct_compact_evidence_loaded(cache, context, "before");
        std::vector<EvidencePath> result;
        result.reserve(cache.evidence.paths.size());
        for (std::size_t i = 0u; i < cache.evidence.paths.size(); ++i)
        {
            const CompactEvidencePath &source = cache.evidence.paths[i];
            EvidencePath path;
            path.source_thread_id = std::to_string(i + 1u);
            path.eligible = source.eligible;
            const std::size_t begin = static_cast<std::size_t>(source.step_begin);
            const std::size_t end = static_cast<std::size_t>(source.step_end);
            path.endpoints.reserve(end - begin);
            for (std::size_t step = begin; step < end; ++step)
            {
                const NameId name = cache.evidence.steps[step];
                if (name >= cache.evidence.names.size())
                {
                    throw std::runtime_error("direct compact evidence references an unknown name");
                }
                path.endpoints.push_back({cache.evidence.names[name], false});
            }
            result.push_back(std::move(path));
        }
        cache.evidence = {};
        cache.evidence_ready = false;
        return result;
    }

    void store_prepared_direct_gbz_source(const Context &context,
                                          GBZParser::StreamedPathSource source)
    {
        if (!source)
            throw std::logic_error("empty direct GBZ source supplied");
        PreparedEvidenceCache &cache = prepared_evidence_cache();
        verify_prepared_source(cache, context, "while loading GBZ source");
        if (!cache.defer_gbz_compact_evidence)
        {
            throw std::logic_error("direct GBZ source supplied for a non-GBZ route");
        }
        if (cache.gbz_source)
        {
            throw std::logic_error("direct GBZ source was supplied twice");
        }
        cache.gbz_source = std::move(source);
    }

    CompactEvidence take_prepared_direct_compact_evidence(const Context &context)
    {
        PreparedEvidenceCache &cache = prepared_evidence_cache();
        ensure_direct_compact_evidence_loaded(cache, context, "before");
        cache.evidence_ready = false;
        return std::move(cache.evidence);
    }

    void write_compact_output(const Context &context, const std::vector<EvidencePath> &paths,
                              CompactCandidates candidates, bool embedded_path_universe)
    {
        if (context.strictBubbleMode == Context::StrictBubbleMode::None)
        {
            throw std::logic_error("haplobubble compact output requested without a command mode");
        }

        if (embedded_path_universe)
        {
            std::cerr << "Note: direct .spqri compact output uses its embedded "
                         "physical path universe ("
                      << paths.size() << " records).\n";
        }
        const bool had_candidates =
            !candidates.snarls.empty() || !candidates.explicit_pairs.empty();
        if (paths.empty() && had_candidates)
        {
            std::cerr << "Warning: input has no embedded physical path evidence; "
                         "all deferred classifications are unknown.\n";
        }
        if (bfcore::haplobubble::maybe_run_pair_export(context, paths, candidates))
            return;
        CompactIndex index = build_compact_index(
            paths, candidates, compact_selection(context.strictBubbleMode), context.includeTrivial,
            context.allIncludeSuperbubbles, context.allIncludeUltrabubbles);

        write_strict_index_output(context, index);
    }

    void write_direct_snarl_output(const Context &context, CompactCandidates additional)
    {
        if (bfcore::haplobubble::pair_export_requested() &&
            context.inputFormat != Context::InputFormat::SpqrIndex)
        {
            CompactCandidates candidates = extract_snarl_factors_for_pair_export(context);
            for (auto &snarl : additional.snarls)
            {
                candidates.snarls.push_back(std::move(snarl));
            }
            for (auto &pair : additional.explicit_pairs)
            {
                candidates.explicit_pairs.push_back(std::move(pair));
            }
            const std::vector<EvidencePath> paths = take_prepared_direct_path_evidence(context);
            const bool had_candidates =
                !candidates.snarls.empty() || !candidates.explicit_pairs.empty();
            if (paths.empty() && had_candidates)
            {
                std::cerr << "Warning: input has no embedded physical path evidence; "
                             "all deferred classifications are unknown.\n";
            }
            if (!bfcore::haplobubble::maybe_run_pair_export(context, paths, candidates))
            {
                throw std::logic_error("pair export graph route lost its active request");
            }
            return;
        }
        if (!additional.snarls.empty() || !additional.explicit_pairs.empty())
        {
            throw std::logic_error(
                "haplobubble strict ID-only output received legacy string factors");
        }
        CompactIdCandidates candidates;
        {
            ScopedHaplobubbleTimer timer("extract_snarl_factors_id");
            candidates = extract_snarl_factors_id(context);
        }
        PreparedEvidenceCache &cache = prepared_evidence_cache();
        if (context.inputFormat != Context::InputFormat::SpqrIndex &&
            cache.defer_gbz_compact_evidence)
        {
            verify_prepared_source(cache, context, "before targeted GBZ compact evidence");
            {
                ScopedHaplobubbleTimer timer("release_direct_solve_state_after_extraction");
                release_direct_solve_state_after_extraction(context);
            }
            CompactIndex index;
            {
                ScopedHaplobubbleTimer timer("build_targeted_gbz_compact_index");
                if (cache.gbz_source)
                {
                    index = build_gbz_compact_index_targeted(
                        *cache.gbz_source, std::move(candidates),
                        compact_selection(context.strictBubbleMode), context.includeTrivial,
                        context.allIncludeSuperbubbles, context.allIncludeUltrabubbles,
                        !strict_binary_cache_requested(context));
                }
                else
                {
                    index = GBZParser::build_strict_compact_index_file(
                        context.graphPath, static_cast<int>(context.threads), std::move(candidates),
                        compact_selection(context.strictBubbleMode), context.includeTrivial,
                        context.allIncludeSuperbubbles, context.allIncludeUltrabubbles,
                        !strict_binary_cache_requested(context));
                }
            }
            verify_prepared_source(cache, context, "after targeted GBZ compact evidence");
            cache.gbz_source.reset();
            cache.defer_gbz_compact_evidence = false;
            {
                ScopedHaplobubbleTimer timer(strict_binary_cache_requested(context)
                                                 ? "write_compact_index_atomic"
                                                 : "write_tsv_atomic");
                write_strict_index_output(context, index);
            }
            return;
        }

        CompactEvidence evidence;
        if (context.inputFormat == Context::InputFormat::SpqrIndex)
        {
            ScopedHaplobubbleTimer timer("load_spqri_compact_evidence");
            verify_direct_input_identity(context, "before compact output");
            evidence = compact_evidence_from_spqri(*context.spqrIndex);
            std::cerr << "Note: direct .spqri compact output uses its embedded "
                         "physical path universe ("
                      << evidence.paths.size() << " records).\n";
        }
        else
        {
            ScopedHaplobubbleTimer timer("take_prepared_direct_compact_evidence");
            evidence = take_prepared_direct_compact_evidence(context);
        }
        const bool had_candidates =
            !candidates.snarls.empty() || !candidates.explicit_pairs.empty();
        if (evidence.paths.empty() && had_candidates)
        {
            std::cerr << "Warning: input has no embedded physical path evidence; "
                         "all deferred classifications are unknown.\n";
        }
        {
            ScopedHaplobubbleTimer timer("release_direct_solve_state_after_extraction");
            release_direct_solve_state_after_extraction(context);
        }
        if (bfcore::haplobubble::maybe_run_pair_export(context, evidence, candidates))
            return;
        {
            ScopedHaplobubbleTimer timer(strict_binary_cache_requested(context)
                                             ? "write_compact_index_atomic"
                                             : "write_tsv_atomic");
            if (strict_binary_cache_requested(context))
            {
                atomic_output::write_file(
                    context.outputPath, "haplobubble compact cache output",
                    [&](std::FILE *output)
                    {
                        write_compact_index(output, evidence, candidates,
                                            compact_selection(context.strictBubbleMode),
                                            context.includeTrivial, context.allIncludeSuperbubbles,
                                            context.allIncludeUltrabubbles);
                    });
            }
            else
            {
                const CompactIndex index = build_compact_index(
                    evidence, candidates, compact_selection(context.strictBubbleMode),
                    context.includeTrivial, context.allIncludeSuperbubbles,
                    context.allIncludeUltrabubbles);
                write_strict_index_output(context, index);
            }
        }
    }

}

// Rules that decide the class of a bubble pair from its endpoint haplotypes.
namespace bfcore::haplobubble
{
    namespace
    {

        std::uint64_t intersection_size(const std::vector<std::uint64_t> &first,
                                        const std::vector<std::uint64_t> &second)
        {
            std::uint64_t count = 0;
            auto first_it = first.begin();
            auto second_it = second.begin();
            while (first_it != first.end() && second_it != second.end())
            {
                if (*first_it < *second_it)
                {
                    ++first_it;
                }
                else if (*second_it < *first_it)
                {
                    ++second_it;
                }
                else
                {
                    ++count;
                    ++first_it;
                    ++second_it;
                }
            }
            return count;
        }

        void require_set(const std::vector<std::uint64_t> &values, const std::string &label)
        {
            if (!std::is_sorted(values.begin(), values.end()) ||
                std::adjacent_find(values.begin(), values.end()) != values.end())
            {
                throw std::invalid_argument(label + " must be sorted and duplicate-free");
            }
        }

    }

    void validate_endpoint_evidence(const EndpointEvidence &endpoint)
    {
        if (endpoint.name.empty())
        {
            throw std::invalid_argument("haplobubble endpoint name must not be empty");
        }
        require_set(endpoint.single_visit_paths, endpoint.name + ".single_visit_paths");
        require_set(endpoint.multi_visit_paths, endpoint.name + ".multi_visit_paths");
        if (intersection_size(endpoint.single_visit_paths, endpoint.multi_visit_paths) != 0)
        {
            throw std::invalid_argument(
                "single-visit and multi-visit evidence overlap for endpoint " + endpoint.name);
        }
    }

    PairSemantics classify_native(const EndpointEvidence &first, const EndpointEvidence &second)
    {
        validate_endpoint_evidence(first);
        validate_endpoint_evidence(second);

        const auto n11 = intersection_size(first.single_visit_paths, second.single_visit_paths);
        const auto n12 = intersection_size(first.single_visit_paths, second.multi_visit_paths);
        const auto n21 = intersection_size(first.multi_visit_paths, second.single_visit_paths);
        const auto n22 = intersection_size(first.multi_visit_paths, second.multi_visit_paths);

        PairSemantics result;
        const std::uint64_t first_total =
            static_cast<std::uint64_t>(first.single_visit_paths.size()) +
            static_cast<std::uint64_t>(first.multi_visit_paths.size());
        const std::uint64_t second_total =
            static_cast<std::uint64_t>(second.single_visit_paths.size()) +
            static_cast<std::uint64_t>(second.multi_visit_paths.size());
        const std::uint64_t shared_total = n11 + n12 + n21 + n22;
        result.ambiguous = static_cast<std::uint64_t>(first.multi_visit_paths.size()) +
                           static_cast<std::uint64_t>(second.multi_visit_paths.size()) - n22;
        result.h_first = first_total;
        result.h_second = second_total;
        result.shared = shared_total;
        result.first_only = first_total - shared_total;
        result.second_only = second_total - shared_total;

        result.native_class =
            classify_native(result.h_first, result.h_second, result.first_only, result.second_only);
        return result;
    }

    NativeClass classify_native(std::uint64_t h_first, std::uint64_t h_second,
                                std::uint64_t first_only, std::uint64_t second_only) noexcept
    {
        if (h_first == 0 || h_second == 0)
        {
            return NativeClass::Unknown;
        }
        if (first_only == 0 && second_only == 0)
        {
            return NativeClass::Iso;
        }
        return NativeClass::Allo;
    }

    std::string_view native_class_name(NativeClass value) noexcept
    {
        switch (value)
        {
        case NativeClass::Iso:
            return "Isobubble";
        case NativeClass::Allo:
            return "Allobubble";
        case NativeClass::Unknown:
            return "Unknown";
        }
        return "Unknown";
    }

    // Writes the haplotype pairs to a file in a standard form, without duplicates.
    namespace
    {

        constexpr std::string_view kSchema = "bubblefinder-haplobubble-pairs/1.0.0";

        std::string csv_field(std::string_view value)
        {
            std::string output = "\"";
            for (const char character : value)
            {
                if (character == '"')
                {
                    output += "\"\"";
                }
                else
                {
                    output.push_back(character);
                }
            }
            output.push_back('"');
            return output;
        }

        std::string json_string(std::string_view value)
        {
            std::ostringstream output;
            output << '"';
            for (const unsigned char character : value)
            {
                switch (character)
                {
                case '"':
                    output << "\\\"";
                    break;
                case '\\':
                    output << "\\\\";
                    break;
                case '\n':
                    output << "\\n";
                    break;
                case '\r':
                    output << "\\r";
                    break;
                case '\t':
                    output << "\\t";
                    break;
                default:
                    if (character < 0x20U)
                    {
                        output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                               << static_cast<unsigned int>(character) << std::dec;
                    }
                    else
                    {
                        output << static_cast<char>(character);
                    }
                }
            }
            output << '"';
            return output.str();
        }

        std::filesystem::path temporary_path(const std::filesystem::path &target)
        {
            return target.string() + ".tmp";
        }

        void ensure_new_target(const std::filesystem::path &target)
        {
            std::error_code error;
            if (std::filesystem::exists(target, error))
            {
                throw std::runtime_error("refusing to replace existing output: " + target.string());
            }
            if (error)
            {
                throw std::runtime_error("cannot inspect output path: " + target.string() + ": " +
                                         error.message());
            }
        }

        void rename_new(const std::filesystem::path &temporary, const std::filesystem::path &target)
        {
            std::error_code error;
            std::filesystem::rename(temporary, target, error);
            if (error)
            {
                std::filesystem::remove(temporary);
                throw std::runtime_error("cannot publish output " + target.string() + ": " +
                                         error.message());
            }
        }

        std::runtime_error system_error(const std::string &action,
                                        const std::filesystem::path &path, int error)
        {
            return std::runtime_error(action + " '" + path.string() + "': " + std::strerror(error));
        }

        class FdOutputBuffer final : public std::streambuf
        {
          public:
            explicit FdOutputBuffer(int fd) : fd_(fd)
            {
                setp(buffer_.data(), buffer_.data() + buffer_.size());
            }

            int error_number() const noexcept { return error_number_; }

          protected:
            int sync() override { return flush_buffer() ? 0 : -1; }

            int_type overflow(int_type character) override
            {
                if (!flush_buffer())
                    return traits_type::eof();
                if (!traits_type::eq_int_type(character, traits_type::eof()))
                {
                    *pptr() = traits_type::to_char_type(character);
                    pbump(1);
                }
                return traits_type::not_eof(character);
            }

          private:
            bool flush_buffer()
            {
                const char *current = pbase();
                std::size_t remaining = static_cast<std::size_t>(pptr() - pbase());
                while (remaining != 0u)
                {
                    const ssize_t written = ::write(fd_, current, remaining);
                    if (written > 0)
                    {
                        current += written;
                        remaining -= static_cast<std::size_t>(written);
                        continue;
                    }
                    if (written < 0 && errno == EINTR)
                        continue;
                    error_number_ = written == 0 ? EIO : errno;
                    return false;
                }
                setp(buffer_.data(), buffer_.data() + buffer_.size());
                return true;
            }

            int fd_ = -1;
            int error_number_ = 0;
            std::array<char, 64u * 1024u> buffer_{};
        };

        class AtomicNoReplaceOutput final
        {
          public:
            explicit AtomicNoReplaceOutput(const std::filesystem::path &target)
                : target_(target),
                  directory_(target.parent_path().empty() ? std::string(".")
                                                          : target.parent_path().string(),
                             "canonical pair stream output"),
                  target_name_(target.filename().string()),
                  created_(create_temporary(directory_, target_name_)), fd_(created_.fd),
                  buffer_(fd_), output_(&buffer_)
            {
                created_.fd = -1;
            }

            ~AtomicNoReplaceOutput()
            {
                if (fd_ >= 0)
                    ::close(fd_);
                if (!created_.name.empty())
                {
                    if (::unlinkat(directory_.fd(), created_.name.c_str(), 0) == 0)
                    {
                        ::fsync(directory_.fd());
                    }
                }
            }

            AtomicNoReplaceOutput(const AtomicNoReplaceOutput &) = delete;
            AtomicNoReplaceOutput &operator=(const AtomicNoReplaceOutput &) = delete;

            std::ostream &stream() { return output_; }

            void finish()
            {
                if (finished_ || fd_ < 0)
                {
                    throw std::logic_error("canonical pair temporary output already finished");
                }
                output_.flush();
                if (!output_)
                {
                    const int error = buffer_.error_number() == 0 ? EIO : buffer_.error_number();
                    throw system_error("cannot write canonical pair temporary output", target_,
                                       error);
                }
                if (::fsync(fd_) != 0)
                {
                    throw system_error("cannot fsync canonical pair temporary output", target_,
                                       errno);
                }
                struct stat status
                {
                };
                if (::fstat(fd_, &status) != 0)
                {
                    throw system_error("cannot inspect canonical pair temporary output", target_,
                                       errno);
                }
                if (!S_ISREG(status.st_mode) || status.st_nlink != 1)
                {
                    throw std::runtime_error("unsafe canonical pair temporary output: " +
                                             target_.string());
                }
                const int closing = fd_;
                fd_ = -1;
                if (::close(closing) != 0)
                {
                    throw system_error("cannot close canonical pair temporary output", target_,
                                       errno);
                }
                finished_ = true;
            }

            void publish()
            {
                if (!finished_ || committed_)
                {
                    throw std::logic_error("canonical pair output is not ready for publication");
                }
                if (::linkat(directory_.fd(), created_.name.c_str(), directory_.fd(),
                             target_name_.c_str(), 0) != 0)
                {
                    const int error = errno;
                    const std::string action =
                        error == EEXIST ? "refusing to replace existing canonical pair output"
                                        : "cannot publish canonical pair output";
                    throw system_error(action, target_, error);
                }
                target_linked_ = true;
                if (::unlinkat(directory_.fd(), created_.name.c_str(), 0) != 0)
                {
                    const int error = errno;
                    rollback_link_noexcept();
                    throw system_error("cannot remove canonical pair temporary link", target_,
                                       error);
                }
                created_.name.clear();
                if (::fsync(directory_.fd()) != 0)
                {
                    const int error = errno;
                    rollback_link_noexcept();
                    throw system_error("cannot fsync canonical pair output directory", target_,
                                       error);
                }
                target_linked_ = false;
                committed_ = true;
            }

            void remove_published()
            {
                if (!committed_)
                    return;
                if (::unlinkat(directory_.fd(), target_name_.c_str(), 0) != 0)
                {
                    throw system_error("cannot roll back canonical pair output", target_, errno);
                }
                if (::fsync(directory_.fd()) != 0)
                {
                    throw system_error("cannot fsync rolled-back canonical pair output directory",
                                       target_, errno);
                }
                committed_ = false;
            }

          private:
            static secure_temp::CreatedFile
            create_temporary(const secure_temp::PrivateDirectory &directory,
                             const std::string &target_name)
            {
                if (target_name.empty() || target_name == "." || target_name == "..")
                {
                    throw std::invalid_argument("canonical pair output requires a file name");
                }
                return directory.create_temp("." + target_name + ".partial-", "");
            }

            void rollback_link_noexcept() noexcept
            {
                if (!target_linked_)
                    return;
                if (::unlinkat(directory_.fd(), target_name_.c_str(), 0) == 0)
                {
                    ::fsync(directory_.fd());
                }
                target_linked_ = false;
            }

            std::filesystem::path target_;
            secure_temp::PrivateDirectory directory_;
            std::string target_name_;
            secure_temp::CreatedFile created_;
            int fd_ = -1;
            FdOutputBuffer buffer_;
            std::ostream output_;
            bool finished_ = false;
            bool target_linked_ = false;
            bool committed_ = false;
        };

        struct Accumulator
        {
            std::set<std::string> orientations;
            std::uint8_t topology_mask = 0;
            bool observed_trivial = false;
            bool observed_nontrivial = false;
        };

        std::string semantic_record(const CanonicalPair &pair)
        {
            std::string record;
            append_framed(record, pair.first);
            append_framed(record, pair.second);
            append_framed(record, native_class_name(pair.semantics.native_class));
            append_framed(record, std::to_string(pair.semantics.h_first));
            append_framed(record, std::to_string(pair.semantics.h_second));
            append_framed(record, std::to_string(pair.semantics.shared));
            append_framed(record, std::to_string(pair.semantics.first_only));
            append_framed(record, std::to_string(pair.semantics.second_only));
            append_framed(record, std::to_string(pair.semantics.ambiguous));
            append_framed(record, std::to_string(pair.topology_mask));
            append_framed(record, pair.observed_trivial ? "1" : "0");
            append_framed(record, pair.observed_nontrivial ? "1" : "0");
            for (const auto &orientation : pair.orientations)
            {
                append_framed(record, orientation);
            }
            return record;
        }

        std::string semantic_record(const PairDatasetRow &row)
        {
            std::string record;
            append_framed(record, row.first);
            append_framed(record, row.second);
            append_framed(record, native_class_name(row.semantics.native_class));
            append_framed(record, std::to_string(row.semantics.h_first));
            append_framed(record, std::to_string(row.semantics.h_second));
            append_framed(record, std::to_string(row.semantics.shared));
            append_framed(record, std::to_string(row.semantics.first_only));
            append_framed(record, std::to_string(row.semantics.second_only));
            append_framed(record, std::to_string(row.semantics.ambiguous));
            append_framed(record, std::to_string(row.topology_mask));
            append_framed(record, row.observed_trivial ? "1" : "0");
            append_framed(record, row.observed_nontrivial ? "1" : "0");
            if (row.orientation_count == 1u)
            {
                append_framed(record, row.orientation);
            }
            return record;
        }

        void add_one(std::uint64_t &value, const char *detail)
        {
            if (value == std::numeric_limits<std::uint64_t>::max())
            {
                throw std::overflow_error(detail);
            }
            ++value;
        }

        void write_csv_row(std::ostream &output, std::string_view pair_id, std::string_view first,
                           std::string_view second, const PairSemantics &semantics,
                           std::uint8_t topology_mask, bool observed_trivial,
                           bool observed_nontrivial, std::string_view orientations)
        {
            output << csv_field(kSchema) << ',' << csv_field(pair_id) << ',' << csv_field(first)
                   << ',' << csv_field(second) << ','
                   << csv_field(native_class_name(semantics.native_class)) << ','
                   << semantics.h_first << ',' << semantics.h_second << ',' << semantics.shared
                   << ',' << semantics.first_only << ',' << semantics.second_only << ','
                   << semantics.ambiguous << ',' << static_cast<unsigned int>(topology_mask) << ','
                   << (observed_trivial ? 1 : 0) << ',' << (observed_nontrivial ? 1 : 0) << ','
                   << csv_field(orientations) << '\n';
        }

        void write_summary(std::ostream &output, const CanonicalPairSummary &summary,
                           std::string_view input_mode)
        {
            output << "{\"schema\":" << json_string(kSchema)
                   << ",\"input_mode\":" << json_string(input_mode)
                   << ",\"pair_count\":" << summary.pair_count
                   << ",\"native_counts\":{\"Isobubble\":" << summary.iso_count
                   << ",\"Allobubble\":" << summary.allo_count
                   << ",\"Unknown\":" << summary.unknown_count
                   << "},\"semantic_sha256\":" << json_string(summary.semantic_sha256)
                   << ",\"completed\":true"
                   << ",\"durability\":\"rename-without-fsync\""
                   << ",\"allobubble_mapping\":null"
                   << ",\"parasnarl_mapping\":null}\n";
        }

        void validate_stream_row(const PairDatasetRow &row, std::string_view previous_first,
                                 std::string_view previous_second, bool have_previous)
        {
            if (row.first.empty() || row.second.empty() || row.first >= row.second ||
                row.topology_mask == 0u || row.semantics.shared > row.semantics.h_first ||
                row.semantics.shared > row.semantics.h_second ||
                row.semantics.first_only != row.semantics.h_first - row.semantics.shared ||
                row.semantics.second_only != row.semantics.h_second - row.semantics.shared ||
                row.semantics.native_class !=
                    classify_native(row.semantics.h_first, row.semantics.h_second,
                                    row.semantics.first_only, row.semantics.second_only) ||
                (!row.observed_trivial && !row.observed_nontrivial))
            {
                throw std::invalid_argument("invalid canonical pair stream row");
            }
            if (row.orientation_count > 1u ||
                (row.orientation_count == 0u) != row.orientation.empty())
            {
                throw std::invalid_argument("invalid canonical pair stream row");
            }
            if (have_previous && (previous_first > row.first ||
                                  (previous_first == row.first && previous_second >= row.second)))
            {
                throw std::invalid_argument("canonical pair stream rows are not strictly ordered");
            }
        }

    }

    std::vector<CanonicalPair> canonicalize_pairs(const PairDataset &input)
    {
        std::map<std::string, const EndpointEvidence *> endpoints;
        for (const auto &endpoint : input.endpoints)
        {
            validate_endpoint_evidence(endpoint);
            if (!endpoints.emplace(endpoint.name, &endpoint).second)
            {
                throw std::invalid_argument("duplicate endpoint profile: " + endpoint.name);
            }
        }

        using Key = std::pair<std::string, std::string>;
        std::map<Key, Accumulator> merged;
        for (const auto &occurrence : input.occurrences)
        {
            if (occurrence.first.empty() || occurrence.second.empty() ||
                occurrence.first == occurrence.second)
            {
                throw std::invalid_argument(
                    "haplobubble pair boundaries must be distinct non-empty names");
            }
            if (endpoints.count(occurrence.first) == 0 || endpoints.count(occurrence.second) == 0)
            {
                throw std::invalid_argument(
                    "haplobubble pair references an endpoint without evidence");
            }
            Key key = occurrence.first < occurrence.second
                          ? Key{occurrence.first, occurrence.second}
                          : Key{occurrence.second, occurrence.first};
            auto &accumulator = merged[key];
            if (!occurrence.orientation.empty())
            {
                accumulator.orientations.insert(occurrence.orientation);
            }
            accumulator.topology_mask =
                static_cast<std::uint8_t>(accumulator.topology_mask | occurrence.topology_mask);
            accumulator.observed_trivial = accumulator.observed_trivial || occurrence.trivial;
            accumulator.observed_nontrivial =
                accumulator.observed_nontrivial || !occurrence.trivial;
        }

        std::vector<CanonicalPair> output;
        output.reserve(merged.size());
        for (const auto &[key, accumulator] : merged)
        {
            CanonicalPair pair;
            pair.first = key.first;
            pair.second = key.second;
            pair.semantics = classify_native(*endpoints.at(key.first), *endpoints.at(key.second));
            pair.orientations.assign(accumulator.orientations.begin(),
                                     accumulator.orientations.end());
            pair.topology_mask = accumulator.topology_mask;
            pair.observed_trivial = accumulator.observed_trivial;
            pair.observed_nontrivial = accumulator.observed_nontrivial;
            pair.pair_id = sha256_hex(semantic_record(pair));
            output.push_back(std::move(pair));
        }
        return output;
    }

    CanonicalPairSummary write_canonical_pairs(const std::filesystem::path &pairs_csv,
                                               const std::filesystem::path &summary_json,
                                               const PairDataset &input,
                                               std::string_view input_mode)
    {
        if (pairs_csv == summary_json)
        {
            throw std::invalid_argument("pair and summary outputs must be different paths");
        }
        ensure_new_target(pairs_csv);
        ensure_new_target(summary_json);

        const auto pairs = canonicalize_pairs(input);
        CanonicalPairSummary summary;
        summary.pair_count = static_cast<std::uint64_t>(pairs.size());
        summary.endpoint_profile_count = input.endpoints.size();
        summary.pair_occurrence_count = input.occurrences.size();
        summary.evidence_semantics = "physical_path_visits";

        std::string corpus;
        for (const auto &pair : pairs)
        {
            append_framed(corpus, semantic_record(pair));
            switch (pair.semantics.native_class)
            {
            case NativeClass::Iso:
                ++summary.iso_count;
                break;
            case NativeClass::Allo:
                ++summary.allo_count;
                break;
            case NativeClass::Unknown:
                ++summary.unknown_count;
                break;
            }
        }
        summary.semantic_sha256 = sha256_hex(corpus);

        const auto csv_temporary = temporary_path(pairs_csv);
        const auto json_temporary = temporary_path(summary_json);
        std::filesystem::remove(csv_temporary);
        std::filesystem::remove(json_temporary);

        bool csv_published = false;
        try
        {
            {
                std::ofstream output(csv_temporary, std::ios::out | std::ios::trunc);
                if (!output)
                {
                    throw std::runtime_error("cannot create pair output: " +
                                             csv_temporary.string());
                }
                output << "schema,pair_id,first,second,native_class,h_first,h_second,"
                          "shared,first_only,second_only,ambiguous,topology_mask,"
                          "observed_trivial,observed_nontrivial,orientations\n";
                for (const auto &pair : pairs)
                {
                    std::ostringstream orientations;
                    for (std::size_t index = 0; index < pair.orientations.size(); ++index)
                    {
                        if (index != 0)
                        {
                            orientations << ';';
                        }
                        orientations << pair.orientations[index];
                    }
                    write_csv_row(output, pair.pair_id, pair.first, pair.second, pair.semantics,
                                  pair.topology_mask, pair.observed_trivial,
                                  pair.observed_nontrivial, orientations.str());
                }
                output.flush();
                if (!output)
                {
                    throw std::runtime_error("pair output write/flush failed");
                }
            }
            {
                std::ofstream output(json_temporary, std::ios::out | std::ios::trunc);
                if (!output)
                {
                    throw std::runtime_error("cannot create pair summary: " +
                                             json_temporary.string());
                }
                write_summary(output, summary, input_mode);
                output.flush();
                if (!output)
                {
                    throw std::runtime_error("pair summary write/flush failed");
                }
            }
            rename_new(csv_temporary, pairs_csv);
            csv_published = true;
            rename_new(json_temporary, summary_json);
        }
        catch (...)
        {
            std::filesystem::remove(csv_temporary);
            std::filesystem::remove(json_temporary);
            if (csv_published)
            {
                std::error_code cleanup_error;
                std::filesystem::remove(pairs_csv, cleanup_error);
            }
            throw;
        }
        return summary;
    }

    CanonicalPairSummary write_canonical_pair_stream(const std::filesystem::path &pairs_csv,
                                                     const std::filesystem::path &summary_json,
                                                     std::string_view input_mode,
                                                     const PairDatasetRowStream &producer)
    {
        if (!producer)
        {
            throw std::invalid_argument("canonical pair stream requires a producer");
        }
        if (pairs_csv == summary_json)
        {
            throw std::invalid_argument("pair and summary outputs must be different paths");
        }
        AtomicNoReplaceOutput csv_output(pairs_csv);
        AtomicNoReplaceOutput json_output(summary_json);

        class StreamSink final : public PairDatasetRowSink
        {
          public:
            explicit StreamSink(std::ostream &output) : output_(output) {}
            void push(const PairDatasetRow &row) override
            {
                validate_stream_row(row, previous_first_, previous_second_, have_previous_);
                const std::string record = semantic_record(row);
                const std::string pair_id = sha256_hex(record);
                semantic_.update_framed(record);
                write_csv_row(output_, pair_id, row.first, row.second, row.semantics,
                              row.topology_mask, row.observed_trivial, row.observed_nontrivial,
                              row.orientation);
                if (!output_)
                {
                    throw std::runtime_error("pair stream write failed");
                }
                add_one(summary_.pair_count, "pair stream count overflow");
                switch (row.semantics.native_class)
                {
                case NativeClass::Iso:
                    add_one(summary_.iso_count, "isobubble stream count overflow");
                    break;
                case NativeClass::Allo:
                    add_one(summary_.allo_count, "allobubble stream count overflow");
                    break;
                case NativeClass::Unknown:
                    add_one(summary_.unknown_count, "unknown stream count overflow");
                    break;
                }
                saw_ambiguous_ = saw_ambiguous_ || row.semantics.ambiguous != 0u;
                previous_first_.assign(row.first.data(), row.first.size());
                previous_second_.assign(row.second.data(), row.second.size());
                have_previous_ = true;
            }
            CanonicalPairSummary finish(const PairDatasetStreamCertificate &certificate)
            {
                if (certificate.stream_version != 1u || certificate.evidence_semantics.empty() ||
                    certificate.pair_occurrences != summary_.pair_count ||
                    (summary_.pair_count != 0u && certificate.endpoint_profiles < 2u) ||
                    (certificate.evidence_semantics == logical_haplotype_presence_semantics &&
                     saw_ambiguous_))
                {
                    throw std::runtime_error("canonical pair stream certificate mismatch");
                }
                summary_.endpoint_profile_count = certificate.endpoint_profiles;
                summary_.pair_occurrence_count = certificate.pair_occurrences;
                summary_.evidence_semantics = certificate.evidence_semantics;
                summary_.semantic_sha256 = semantic_.finish_hex();
                return summary_;
            }

          private:
            std::ostream &output_;
            Sha256 semantic_;
            CanonicalPairSummary summary_{};
            std::string previous_first_;
            std::string previous_second_;
            bool have_previous_ = false;
            bool saw_ambiguous_ = false;
        };

        CanonicalPairSummary summary;
        try
        {
            auto &csv = csv_output.stream();
            csv << "schema,pair_id,first,second,native_class,h_first,h_second,"
                   "shared,first_only,second_only,ambiguous,topology_mask,"
                   "observed_trivial,observed_nontrivial,orientations\n";
            StreamSink sink(csv);
            summary = sink.finish(producer(sink));
            csv_output.finish();

            write_summary(json_output.stream(), summary, input_mode);
            json_output.finish();

            csv_output.publish();
            json_output.publish();
        }
        catch (...)
        {
            const std::exception_ptr original = std::current_exception();
            try
            {
                csv_output.remove_published();
            }
            catch (...)
            {
                std::throw_with_nested(
                    std::runtime_error("cannot roll back canonical pair CSV after stream failure"));
            }
            std::rethrow_exception(original);
        }
        return summary;
    }

}

// Reads haplotype paths and edge data from a SPQR index file.
namespace haplobubble
{
    namespace
    {

        std::string metadata_name(const spqr_index::IndexedSpqrTree &index, std::uint32_t id,
                                  const char *field, std::size_t ordinal)
        {
            if (id == spqr_index::invalid_id)
                return {};
            try
            {
                return index.name(id);
            }
            catch (const std::exception &error)
            {
                std::ostringstream message;
                message << "invalid SPQRI haplotype " << field << " string at record " << ordinal
                        << ": " << error.what();
                throw std::runtime_error(message.str());
            }
        }

        std::vector<std::uint32_t>
        make_sparse_string_name_lookup(const spqr_index::IndexedSpqrTree &index,
                                       std::size_t step_count, bool force_linear = false)
        {
            const std::uint32_t node_count = index.graph_node_count();
            const auto &string_names = index.graph_node_string_names;
            if (!index.has_compact_numeric_graph_node_names() || node_count == 0u ||
                string_names.empty() || step_count == 0u ||
                string_names.size() >
                    static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
            {
                return {};
            }

            std::size_t search_steps = 0u;
            for (std::size_t count = string_names.size(); count != 0u; count >>= 1u)
            {
                ++search_steps;
            }
            const std::size_t steps_needed =
                static_cast<std::size_t>(node_count) / search_steps +
                (static_cast<std::size_t>(node_count) % search_steps == 0u ? 0u : 1u);
            if (!force_linear && step_count < steps_needed)
                return {};

            std::vector<std::uint32_t> result(static_cast<std::size_t>(node_count),
                                              spqr_index::invalid_id);
            std::uint32_t previous = 0u;
            for (std::size_t i = 0; i < string_names.size(); ++i)
            {
                const std::uint32_t ordinal = string_names[i].first;
                if (ordinal >= node_count || (i != 0u && ordinal <= previous))
                {
                    // On a bad table, fall back to binary search, which reports the errors
                    return {};
                }
                result[ordinal] = static_cast<std::uint32_t>(i);
                previous = ordinal;
            }
            return result;
        }

        std::string graph_node_name(const spqr_index::IndexedSpqrTree &index, std::uint32_t ordinal,
                                    std::size_t path_ordinal, std::size_t step_ordinal,
                                    const std::vector<std::uint32_t> &sparse_string_name_lookup)
        {
            const std::uint32_t node_count = index.graph_node_count();
            if (ordinal >= node_count)
            {
                std::ostringstream message;
                message << "SPQRI haplotype record " << path_ordinal << " step " << step_ordinal
                        << " references graph node " << ordinal << " outside [0," << node_count
                        << ')';
                throw std::runtime_error(message.str());
            }

            // Names come in two forms, a full table when the index was built in memory,
            // or a shorter form when it was read from a file
            if (index.node_names.size() == node_count)
            {
                const std::uint32_t name_id = index.node_names[ordinal];
                if (name_id == spqr_index::invalid_id || name_id >= index.strings.size())
                {
                    std::ostringstream message;
                    message << "SPQRI graph node-name table is invalid at ordinal " << ordinal;
                    throw std::runtime_error(message.str());
                }
                return index.name(name_id);
            }

            if (index.has_compact_numeric_graph_node_names())
            {
                bool numeric_name_valid = true;
                if (index.graph_node_string_names.size() == node_count)
                {
                    const auto &string_name = index.graph_node_string_names[ordinal];
                    if (string_name.first == ordinal)
                    {
                        return string_name.second;
                    }
                    std::ostringstream message;
                    message << "SPQRI graph node-name table is absent or incomplete at ordinal "
                            << ordinal << " (path " << path_ordinal << ", step " << step_ordinal
                            << ')';
                    throw std::runtime_error(message.str());
                }
                else if (!sparse_string_name_lookup.empty())
                {
                    const std::uint32_t string_index = sparse_string_name_lookup[ordinal];
                    if (string_index != spqr_index::invalid_id)
                    {
                        return index.graph_node_string_names[string_index].second;
                    }
                }
                else
                {
                    const auto string_it = std::lower_bound(
                        index.graph_node_string_names.begin(), index.graph_node_string_names.end(),
                        ordinal,
                        [](const auto &item, std::uint32_t value) { return item.first < value; });
                    if (string_it != index.graph_node_string_names.end() &&
                        string_it->first == ordinal)
                    {
                        return string_it->second;
                    }
                    if (index.graph_node_numeric_name_valid.empty() &&
                        !index.graph_node_string_names.empty())
                    {
                        numeric_name_valid = string_it == index.graph_node_string_names.end() ||
                                             string_it->first != ordinal;
                    }
                }
                if (!index.graph_node_numeric_name_valid.empty())
                {
                    if (ordinal >= index.graph_node_numeric_name_valid.size())
                    {
                        throw std::runtime_error(
                            "SPQRI numeric graph node validity table is truncated");
                    }
                    numeric_name_valid = index.graph_node_numeric_name_valid[ordinal] != 0;
                }
                if (numeric_name_valid)
                {
                    return std::to_string(index.graph_node_numeric_name_at(ordinal));
                }
            }

            if (index.graph_node_string_names.size() == node_count)
            {
                const auto &string_name = index.graph_node_string_names[ordinal];
                if (string_name.first == ordinal)
                {
                    return string_name.second;
                }
            }

            std::ostringstream message;
            message << "SPQRI graph node-name table is absent or incomplete at ordinal " << ordinal
                    << " (path " << path_ordinal << ", step " << step_ordinal << ')';
            throw std::runtime_error(message.str());
        }

        struct EndpointSide
        {
            std::uint32_t node = 0;
            std::uint8_t side = 0;

            bool operator==(const EndpointSide &other) const noexcept
            {
                return node == other.node && side == other.side;
            }
        };

        struct PhysicalEdgeKey
        {
            EndpointSide first;
            EndpointSide second;

            bool operator==(const PhysicalEdgeKey &other) const noexcept
            {
                return first == other.first && second == other.second;
            }
        };

        PhysicalEdgeKey canonical_physical_edge(EndpointSide first, EndpointSide second) noexcept
        {
            if (second.node < first.node || (second.node == first.node && second.side < first.side))
            {
                std::swap(first, second);
            }
            return {first, second};
        }

        bool valid_endpoint_side(std::uint8_t side) noexcept
        {
            return side == 1u || side == 2u;
        }

        std::uint8_t flip_endpoint_side(std::uint8_t side) noexcept
        {
            return side == 1u ? 2u : 1u;
        }

        bool physical_edge_less(const PhysicalEdgeKey &left, const PhysicalEdgeKey &right) noexcept
        {
            if (left.first.node != right.first.node)
            {
                return left.first.node < right.first.node;
            }
            if (left.first.side != right.first.side)
            {
                return left.first.side < right.first.side;
            }
            if (left.second.node != right.second.node)
            {
                return left.second.node < right.second.node;
            }
            return left.second.side < right.second.side;
        }

        std::uint8_t physical_edge_key_byte(const PhysicalEdgeKey &key, unsigned pass) noexcept
        {
            if (pass == 0u)
                return key.second.side;
            if (pass <= 4u)
            {
                return static_cast<std::uint8_t>(key.second.node >> ((pass - 1u) * 8u));
            }
            if (pass == 5u)
                return key.first.side;
            return static_cast<std::uint8_t>(key.first.node >> ((pass - 6u) * 8u));
        }

        template <class Value, class KeyOf>
        void radix_sort_physical_keys(std::vector<Value> &values, const KeyOf &key_of)
        {
            if (values.size() < 2u)
                return;
            constexpr std::size_t radix_size = 256u;
            std::vector<Value> scratch(values.size());
            std::array<std::size_t, radix_size> counts{};
            std::array<std::size_t, radix_size> offsets{};
            for (unsigned pass = 0u; pass < 10u; ++pass)
            {
                counts.fill(0u);
                for (const Value &value : values)
                {
                    ++counts[physical_edge_key_byte(key_of(value), pass)];
                }
                std::size_t next = 0u;
                for (std::size_t byte = 0u; byte < radix_size; ++byte)
                {
                    offsets[byte] = next;
                    next += counts[byte];
                }
                for (const Value &value : values)
                {
                    const std::uint8_t byte = physical_edge_key_byte(key_of(value), pass);
                    scratch[offsets[byte]++] = value;
                }
                values.swap(scratch);
            }
        }

        struct IndexedPhysicalEdgeKey
        {
            PhysicalEdgeKey key;
            std::size_t original_index = 0u;
        };

        void validate_haplotype_path_record(const spqr_index::HaplotypePathRecord &record,
                                            std::uint64_t path_ordinal, std::uint64_t step_count)
        {
            if (path_ordinal == 0u)
            {
                throw std::overflow_error("SPQRI haplotype record ordinal overflow");
            }
            if (record.step_begin >= record.step_end || record.step_end > step_count ||
                record.sense > 2u || (record.flags & ~spqr_index::haplotype_path_known_flags) != 0u)
            {
                std::ostringstream message;
                message << "invalid SPQRI haplotype path range/orientation at record "
                        << path_ordinal;
                throw std::runtime_error(message.str());
            }
        }

        std::size_t count_haplotype_transitions(const spqr_index::IndexedSpqrTree &index,
                                                std::uint64_t step_count)
        {
            std::size_t count = 0u;
            for (std::size_t path_index = 0; path_index < index.haplotype_paths.size();
                 ++path_index)
            {
                const std::uint64_t path_ordinal = static_cast<std::uint64_t>(path_index) + 1u;
                const auto &record = index.haplotype_paths[path_index];
                validate_haplotype_path_record(record, path_ordinal, step_count);
                const std::size_t begin = static_cast<std::size_t>(record.step_begin);
                const std::size_t end = static_cast<std::size_t>(record.step_end);
                const std::size_t transition_count = end - begin - 1u;
                if (count > std::numeric_limits<std::size_t>::max() - transition_count)
                {
                    throw std::length_error(
                        "too many SPQRI haplotype transitions for topology validation");
                }
                count += transition_count;
            }
            return count;
        }

        template <class Visit>
        void for_each_haplotype_transition(const spqr_index::IndexedSpqrTree &index,
                                           std::uint32_t node_count, std::uint64_t step_count,
                                           Visit &&visit)
        {
            for (std::size_t path_index = 0; path_index < index.haplotype_paths.size();
                 ++path_index)
            {
                const std::uint64_t path_ordinal = static_cast<std::uint64_t>(path_index) + 1u;
                const auto &record = index.haplotype_paths[path_index];
                validate_haplotype_path_record(record, path_ordinal, step_count);
                const std::size_t begin = static_cast<std::size_t>(record.step_begin);
                const std::size_t end = static_cast<std::size_t>(record.step_end);

                EndpointSide previous;
                for (std::size_t step_index = begin; step_index < end; ++step_index)
                {
                    const auto &step = index.haplotype_steps[step_index];
                    const std::uint64_t step_ordinal =
                        static_cast<std::uint64_t>(step_index - begin) + 1u;
                    if (step.node >= node_count || step.is_reverse > 1u)
                    {
                        std::ostringstream message;
                        message << "invalid SPQRI haplotype step at record " << path_ordinal
                                << " step " << step_ordinal;
                        throw std::runtime_error(message.str());
                    }
                    const EndpointSide current{
                        step.node, static_cast<std::uint8_t>(step.is_reverse == 0u ? 1u : 2u)};
                    if (step_index != begin)
                    {
                        visit(canonical_physical_edge(
                                  previous, {current.node, flip_endpoint_side(current.side)}),
                              path_ordinal, step_ordinal - 1u, step_index);
                    }
                    previous = current;
                }
            }
        }

        void require_complete_raw_graph_edge_table(const spqr_index::IndexedSpqrTree &index)
        {
            if (index.graph_edges.empty() ||
                index.graph_edge_type_pairs.size() != index.graph_edges.size())
            {
                throw std::runtime_error(
                    "haplobubble direct SPQRI path validation requires complete raw graph-edge tables");
            }
        }

        PhysicalEdgeKey checked_graph_edge_key(const spqr_index::IndexedSpqrTree &index,
                                               std::size_t edge_index, std::uint32_t node_count)
        {
            const auto &edge = index.graph_edges[edge_index];
            const std::uint8_t packed = index.graph_edge_type_pairs[edge_index];
            const std::uint8_t source_side = static_cast<std::uint8_t>((packed >> 4u) & 0x0fu);
            const std::uint8_t target_side = static_cast<std::uint8_t>(packed & 0x0fu);
            if (edge.src >= node_count || edge.dst >= node_count ||
                !valid_endpoint_side(source_side) || !valid_endpoint_side(target_side))
            {
                throw std::runtime_error(
                    "haplobubble direct SPQRI path validation found an invalid raw graph edge");
            }
            return canonical_physical_edge({edge.src, source_side}, {edge.dst, target_side});
        }

    }

    void validate_spqri_haplotype_topology(const spqr_index::IndexedSpqrTree &index)
    {
        // Like the CLI, treat missing path data as unknown, and do not reject `all`
        const bool has_paths = !index.haplotype_paths.empty();
        const bool has_steps = !index.haplotype_steps.empty();
        if (has_paths != has_steps)
        {
            throw std::runtime_error("SPQRI haplotype path section is incomplete: paths and steps "
                                     "must be present together");
        }
        if (!has_paths)
            return;

        const std::string profile = spqr_index::canonical_graph_profile(index.graph_view);
        if (!spqr_index::graph_profile_is_raw(profile))
        {
            throw std::invalid_argument(
                "haplobubble direct SPQRI path validation requires graph profile 'raw'; "
                "received '" +
                profile + "'");
        }

        const std::uint64_t step_count = static_cast<std::uint64_t>(index.haplotype_steps.size());
        const std::uint32_t node_count = index.graph_node_count();
        const std::size_t transition_count = count_haplotype_transitions(index, step_count);

        // One step paths have no transition to check, but their steps are still checked
        if (transition_count == 0u)
        {
            for_each_haplotype_transition(
                index, node_count, step_count,
                [](const PhysicalEdgeKey &, std::uint64_t, std::uint64_t, std::size_t) {});
            return;
        }

        require_complete_raw_graph_edge_table(index);
        const std::size_t edge_count = index.graph_edges.size();
        std::vector<PhysicalEdgeKey> edges;
        std::vector<IndexedPhysicalEdgeKey> transitions;
        edges.reserve(edge_count);
        transitions.reserve(transition_count);

        const auto collect_edges = [&]()
        {
            for (std::size_t edge_index = 0; edge_index < edge_count; ++edge_index)
            {
                edges.push_back(checked_graph_edge_key(index, edge_index, node_count));
            }
        };
        const auto collect_transitions = [&]()
        {
            for_each_haplotype_transition(
                index, node_count, step_count,
                [&](const PhysicalEdgeKey &key, std::uint64_t, std::uint64_t, std::size_t)
                { transitions.push_back({key, transitions.size()}); });
            if (transitions.size() != transition_count)
            {
                throw std::logic_error(
                    "SPQRI topology validation transition count changed while scanning");
            }
        };

        // Order matters. It decides which error is reported when there are several
        if (edge_count <= transition_count)
        {
            collect_edges();
            collect_transitions();
        }
        else
        {
            collect_transitions();
            collect_edges();
        }

        radix_sort_physical_keys(edges, [](const PhysicalEdgeKey &key) -> const PhysicalEdgeKey &
                                 { return key; });
        radix_sort_physical_keys(
            transitions, [](const IndexedPhysicalEdgeKey &transition) -> const PhysicalEdgeKey &
            { return transition.key; });

        std::vector<std::uint8_t> matched(transition_count, 0u);
        std::size_t edge_position = 0u;
        bool has_unmatched = false;
        for (const IndexedPhysicalEdgeKey &transition : transitions)
        {
            while (edge_position < edges.size() &&
                   physical_edge_less(edges[edge_position], transition.key))
            {
                ++edge_position;
            }
            const bool found =
                edge_position < edges.size() && edges[edge_position] == transition.key;
            matched[transition.original_index] = static_cast<std::uint8_t>(found);
            has_unmatched = has_unmatched || !found;
        }
        if (!has_unmatched)
            return;

        // Report the first bad step to step link in path order, not in sorted order
        std::size_t original_index = 0u;
        for_each_haplotype_transition(
            index, node_count, step_count,
            [&](const PhysicalEdgeKey &, std::uint64_t path_ordinal,
                std::uint64_t first_step_ordinal, std::size_t)
            {
                if (original_index >= matched.size())
                {
                    throw std::logic_error(
                        "SPQRI topology validation transition order changed while reporting");
                }
                if (matched[original_index++] != 0u)
                    return;
                std::ostringstream message;
                message << "SPQRI haplotype path " << path_ordinal << " transition "
                        << first_step_ordinal << "->" << (first_step_ordinal + 1u)
                        << " is absent from the raw graph-edge table";
                throw std::runtime_error(message.str());
            });
        throw std::logic_error("SPQRI topology validation lost an unmatched haplotype transition");
    }

    std::vector<Path> paths_from_spqri(const spqr_index::IndexedSpqrTree &index)
    {
        const std::string profile = spqr_index::canonical_graph_profile(index.graph_view);
        if (!spqr_index::graph_profile_is_raw(profile))
        {
            throw std::invalid_argument(
                "haplobubble direct SPQRI path extraction requires graph profile 'raw'; "
                "received '" +
                profile + "'");
        }

        if (index.haplotype_paths.empty() || index.haplotype_steps.empty())
        {
            throw std::runtime_error(
                "SPQRI has no haplotype path section/evidence; "
                "haplobubble isobubbles/allobubbles classification is unavailable");
        }

        const std::uint64_t step_count = static_cast<std::uint64_t>(index.haplotype_steps.size());
        const std::vector<std::uint32_t> sparse_string_name_lookup =
            make_sparse_string_name_lookup(index, index.haplotype_steps.size());
        std::vector<Path> result;
        result.reserve(index.haplotype_paths.size());

        for (std::size_t path_index = 0; path_index < index.haplotype_paths.size(); ++path_index)
        {
            const auto &record = index.haplotype_paths[path_index];
            const std::uint64_t ordinal64 = static_cast<std::uint64_t>(path_index) + 1u;
            validate_haplotype_path_record(record, ordinal64, step_count);

            Path path;
            path.source_record_ordinal = ordinal64;
            path.source_thread_id = "spqri:" + std::to_string(ordinal64);
            path.name = metadata_name(index, record.name, "name", ordinal64);
            path.sample = metadata_name(index, record.sample, "sample", ordinal64);
            path.contig = metadata_name(index, record.locus, "locus", ordinal64);
            if (record.haplotype != spqr_index::invalid_u64)
            {
                path.haplotype = std::to_string(record.haplotype);
            }

            const std::size_t begin = static_cast<std::size_t>(record.step_begin);
            const std::size_t end = static_cast<std::size_t>(record.step_end);
            path.endpoints.reserve(end - begin);
            for (std::size_t step_index = begin; step_index < end; ++step_index)
            {
                const auto &step = index.haplotype_steps[step_index];
                if (step.is_reverse > 1u)
                {
                    std::ostringstream message;
                    message << "invalid SPQRI haplotype step orientation at record " << ordinal64
                            << " step " << (step_index - begin + 1u);
                    throw std::runtime_error(message.str());
                }
                Endpoint endpoint;
                endpoint.name = graph_node_name(index, step.node, ordinal64,
                                                step_index - begin + 1u, sparse_string_name_lookup);
                if (endpoint.name == "_trash" ||
                    spqr_generated_name::is_trash_name(endpoint.name, step.node))
                {
                    std::ostringstream message;
                    message << "SPQRI haplotype record " << ordinal64 << " step "
                            << (step_index - begin + 1u) << " references a generated graph node";
                    throw std::runtime_error(message.str());
                }
                endpoint.reverse = step.is_reverse != 0u;
                path.endpoints.push_back(std::move(endpoint));
            }
            result.push_back(std::move(path));
        }

        return result;
    }

    namespace
    {
        // Groups and visits paths the same way for single file and split index files
        template <class PathAt, class StepAt>
        CompactEvidence finish_native_compact_evidence(CompactEvidence result,
                                                       const std::vector<NameId> &node_name_ids,
                                                       const std::vector<std::uint8_t> &generated,
                                                       std::uint32_t node_count,
                                                       std::size_t path_count,
                                                       std::uint64_t source_step_count,
                                                       const PathAt &path_at, const StepAt &step_at)
        {
            struct LogicalPathKey
            {
                std::uint32_t sample = spqr_index::invalid_id;
                std::uint64_t haplotype = spqr_index::invalid_u64;

                bool operator==(const LogicalPathKey &other) const noexcept
                {
                    return sample == other.sample && haplotype == other.haplotype;
                }
            };
            struct LogicalPathKeyHash
            {
                std::size_t operator()(const LogicalPathKey &key) const noexcept
                {
                    std::uint64_t hash = 1469598103934665603ull;
                    hash ^= static_cast<std::uint64_t>(key.sample);
                    hash *= 1099511628211ull;
                    hash ^= key.haplotype + 0x9e3779b97f4a7c15ull;
                    hash *= 1099511628211ull;
                    return static_cast<std::size_t>(hash);
                }
            };
            struct LogicalPathGroup
            {
                std::vector<std::size_t> records;
                std::size_t output_step_count = 0u;
                bool eligible = true;
            };

            std::unordered_map<LogicalPathKey, std::size_t, LogicalPathKeyHash>
                logical_groups_by_key;
            logical_groups_by_key.reserve(path_count);
            std::vector<LogicalPathGroup> logical_groups;
            logical_groups.reserve(path_count);

            std::size_t output_step_count = 0u;
            for (std::size_t path_index = 0u; path_index < path_count; ++path_index)
            {
                const std::uint64_t path_ordinal = static_cast<std::uint64_t>(path_index) + 1u;
                const auto &path = path_at(path_index);
                validate_haplotype_path_record(path, path_ordinal, source_step_count);
                const std::size_t begin = static_cast<std::size_t>(path.step_begin);
                const std::size_t end = static_cast<std::size_t>(path.step_end);
                const std::size_t record_step_count = end - begin;
                if (output_step_count > std::numeric_limits<std::size_t>::max() - record_step_count)
                {
                    throw std::length_error("too many SPQRI haplotype steps");
                }
                output_step_count += record_step_count;

                std::size_t group_id = logical_groups.size();
                if (path.sample != spqr_index::invalid_id &&
                    path.haplotype != spqr_index::invalid_u64)
                {
                    const LogicalPathKey key{path.sample, path.haplotype};
                    const auto inserted = logical_groups_by_key.emplace(key, group_id);
                    if (!inserted.second)
                    {
                        group_id = inserted.first->second;
                    }
                    else
                    {
                        logical_groups.push_back({});
                    }
                }
                else
                {
                    logical_groups.push_back({});
                }

                LogicalPathGroup &group = logical_groups[group_id];
                group.records.push_back(path_index);
                if (group.output_step_count >
                    std::numeric_limits<std::size_t>::max() - record_step_count)
                {
                    throw std::length_error("too many SPQRI haplotype steps in a logical path");
                }
                group.output_step_count += record_step_count;
                group.eligible = group.eligible &&
                                 ((path.flags & spqr_index::haplotype_path_ineligible_flag) == 0u);
            }

            result.paths.reserve(logical_groups.size());
            result.steps.reserve(output_step_count);
            for (const LogicalPathGroup &group : logical_groups)
            {
                const std::uint64_t output_begin = static_cast<std::uint64_t>(result.steps.size());
                for (const std::size_t path_index : group.records)
                {
                    const auto &path = path_at(path_index);
                    const std::uint64_t path_ordinal = static_cast<std::uint64_t>(path_index) + 1u;
                    const std::size_t begin = static_cast<std::size_t>(path.step_begin);
                    const std::size_t end = static_cast<std::size_t>(path.step_end);
                    for (std::size_t step_index = begin; step_index < end; ++step_index)
                    {
                        const auto &step = step_at(step_index);
                        if (step.node >= node_count || step.is_reverse > 1u)
                        {
                            std::ostringstream message;
                            message << "invalid SPQRI haplotype step at record " << path_ordinal
                                    << " step " << (step_index - begin + 1u);
                            throw std::runtime_error(message.str());
                        }
                        if (generated[step.node] != 0u)
                        {
                            std::ostringstream message;
                            message << "SPQRI haplotype record " << path_ordinal << " step "
                                    << (step_index - begin + 1u)
                                    << " references a generated graph node";
                            throw std::runtime_error(message.str());
                        }
                        result.steps.push_back(node_name_ids[step.node]);
                    }
                }
                result.paths.push_back({output_begin,
                                        static_cast<std::uint64_t>(result.steps.size()),
                                        group.eligible});
            }
            return result;
        }

    }

    CompactEvidence compact_evidence_from_spqri(const spqr_index::IndexedSpqrTree &index)
    {
        const std::string profile = spqr_index::canonical_graph_profile(index.graph_view);
        if (!spqr_index::graph_profile_is_raw(profile))
        {
            throw std::invalid_argument(
                "haplobubble direct SPQRI path extraction requires graph profile 'raw'; "
                "received '" +
                profile + "'");
        }

        const bool has_paths = !index.haplotype_paths.empty();
        const bool has_steps = !index.haplotype_steps.empty();
        if (has_paths != has_steps)
        {
            throw std::runtime_error("SPQRI haplotype path section is incomplete: paths and steps "
                                     "must be present together");
        }
        if (!has_paths)
        {
            return {};
        }

        const std::uint32_t node_count = index.graph_node_count();
        const std::vector<std::uint32_t> sparse_string_name_lookup =
            make_sparse_string_name_lookup(index, std::numeric_limits<std::size_t>::max(), true);
        CompactEvidence result;
        std::vector<NameId> node_name_ids(node_count, 0u);
        std::vector<std::uint8_t> generated(node_count, 0u);
        if (index.node_names.size() == node_count)
        {
            std::vector<NameId> local_by_string(index.strings.size(),
                                                std::numeric_limits<NameId>::max());
            for (std::uint32_t node = 0u; node < node_count; ++node)
            {
                const std::uint32_t string_id = index.node_names[node];
                if (string_id == spqr_index::invalid_id || string_id >= index.strings.size())
                {
                    throw std::runtime_error("SPQRI graph node-name table is invalid at ordinal " +
                                             std::to_string(node));
                }
                NameId &local = local_by_string[string_id];
                if (local == std::numeric_limits<NameId>::max())
                {
                    if (result.names.size() >=
                        static_cast<std::size_t>(std::numeric_limits<NameId>::max()))
                    {
                        throw std::length_error("too many SPQRI graph node names");
                    }
                    local = static_cast<NameId>(result.names.size());
                    result.names.push_back(index.name(string_id));
                }
                node_name_ids[node] = local;
                const std::string &name = result.names[local];
                generated[node] = static_cast<std::uint8_t>(
                    name == "_trash" || spqr_generated_name::is_trash_name(name, node));
            }
        }
        else
        {
            result.names.reserve(node_count);
            for (std::uint32_t node = 0u; node < node_count; ++node)
            {
                std::string name =
                    graph_node_name(index, node, 0u, static_cast<std::size_t>(node) + 1u,
                                    sparse_string_name_lookup);
                generated[node] = static_cast<std::uint8_t>(
                    name == "_trash" || spqr_generated_name::is_trash_name(name, node));
                node_name_ids[node] = static_cast<NameId>(result.names.size());
                result.names.push_back(std::move(name));
            }
        }

        return finish_native_compact_evidence(
            std::move(result), node_name_ids, generated, node_count, index.haplotype_paths.size(),
            static_cast<std::uint64_t>(index.haplotype_steps.size()),
            [&](std::size_t i) -> const auto & { return index.haplotype_paths[i]; },
            [&](std::size_t i) -> const auto & { return index.haplotype_steps[i]; });
    }

    CompactEvidence compact_evidence_from_native_records(
        CompactEvidence names, const std::vector<NameId> &node_name_ids,
        const std::vector<std::uint8_t> &generated,
        const std::vector<spqr_index::HaplotypePathRecord> &records,
        std::uint64_t source_step_count,
        const std::function<spqr_index::HaplotypeStepRecord(std::size_t)> &step_at)
    {
        if (node_name_ids.size() != generated.size() ||
            node_name_ids.size() > std::numeric_limits<std::uint32_t>::max() || !step_at)
            throw std::invalid_argument("native evidence record adapter domain");
        return finish_native_compact_evidence(
            std::move(names), node_name_ids, generated,
            static_cast<std::uint32_t>(node_name_ids.size()), records.size(), source_step_count,
            [&](std::size_t i) -> const auto & { return records[i]; }, step_at);
    }

    namespace
    {

        void gfa_write(std::FILE *out, std::string_view text)
        {
            if (!text.empty() && std::fwrite(text.data(), 1u, text.size(), out) != text.size())
            {
                throw std::runtime_error("could not write the GFA reconstructed from a .spqri");
            }
        }

        void require_gfa_token(const std::string &value, const char *what)
        {
            if (value.empty())
            {
                throw std::runtime_error(std::string("a .spqri ") + what +
                                         " name is empty and cannot be written as GFA");
            }
            for (const char c : value)
            {
                const auto byte = static_cast<unsigned char>(c);
                if (byte <= 0x20u || byte == 0x7fu || c == ',')
                {
                    throw std::runtime_error(
                        std::string("a .spqri ") + what + " name ('" + value +
                        "') contains whitespace, a control byte or ',' and cannot be "
                        "written as GFA for the isobubbles/allobubbles/all route");
                }
            }
        }

    }

    void write_raw_spqri_as_gfa(const spqr_index::IndexedSpqrTree &index, std::FILE *out)
    {
        if (out == nullptr)
            throw std::invalid_argument("null GFA output stream");
        const std::string profile = spqr_index::canonical_graph_profile(index.graph_view);
        if (!spqr_index::graph_profile_is_raw(profile))
        {
            throw std::runtime_error(
                "isobubbles, allobubbles and all require direct SPQRI input with the "
                "raw graph profile; this index uses profile '" +
                profile + "'");
        }
        const std::uint32_t node_count = index.graph_node_count();
        const std::uint64_t edge_count = index.graph_edge_count();
        if (index.graph_edges.size() != edge_count ||
            index.graph_edge_type_pairs.size() != index.graph_edges.size())
        {
            throw std::runtime_error(
                "isobubbles, allobubbles and all require a .spqri with complete raw graph-edge "
                "and endpoint-type tables; rebuild it with spqr-tree or spqri-create");
        }
        if (!index.haplotype_paths.empty() || !index.haplotype_steps.empty())
        {
            validate_spqri_haplotype_topology(index);
        }

        // Node names, plus the midpoints buildSnarlGraph adds on repeated links
        const std::vector<std::uint32_t> lookup =
            make_sparse_string_name_lookup(index, std::numeric_limits<std::size_t>::max(), true);
        std::vector<std::string> names(node_count);
        std::vector<std::uint8_t> generated(node_count, 0u);
        for (std::uint32_t node = 0u; node < node_count; ++node)
        {
            names[node] =
                graph_node_name(index, node, 0u, static_cast<std::size_t>(node) + 1u, lookup);
            generated[node] = static_cast<std::uint8_t>(
                names[node] == "_trash" || spqr_generated_name::is_trash_name(names[node], node));
            if (generated[node] == 0u)
                require_gfa_token(names[node], "segment");
        }

        gfa_write(out, "H\tVN:Z:1.0\n");
        std::string line;
        for (std::uint32_t node = 0u; node < node_count; ++node)
        {
            if (generated[node] != 0u)
                continue;
            line.assign("S\t").append(names[node]).append("\t*\n");
            gfa_write(out, line);
        }

        // Side types are 1 for '+' (segment end) and 2 for '-' (segment start)
        const auto write_link = [&](std::uint32_t first, std::uint8_t first_side,
                                    std::uint32_t second, std::uint8_t second_side)
        {
            line.assign("L\t").append(names[first]).push_back('\t');
            line.push_back(first_side == 1u ? '+' : '-');
            line.append("\t").append(names[second]).push_back('\t');
            line.push_back(second_side == 1u ? '-' : '+');
            line.append("\t0M\n");
            gfa_write(out, line);
        };
        struct MidpointIncidence
        {
            std::uint32_t other = 0u;
            std::uint8_t other_side = 0u;
            std::uint8_t own_side = 0u;
        };
        std::unordered_map<std::uint32_t, std::vector<MidpointIncidence>> midpoints;
        for (std::size_t edge = 0u; edge < index.graph_edges.size(); ++edge)
        {
            const auto &record = index.graph_edges[edge];
            const std::uint8_t packed = index.graph_edge_type_pairs[edge];
            const auto source_side = static_cast<std::uint8_t>((packed >> 4u) & 0x0fu);
            const auto target_side = static_cast<std::uint8_t>(packed & 0x0fu);
            if (record.src >= node_count || record.dst >= node_count ||
                !valid_endpoint_side(source_side) || !valid_endpoint_side(target_side))
            {
                throw std::runtime_error(".spqri contains an invalid raw graph edge");
            }
            const bool source_generated = generated[record.src] != 0u;
            const bool target_generated = generated[record.dst] != 0u;
            if (source_generated && target_generated)
            {
                throw std::runtime_error(
                    ".spqri joins two generated midpoints; it cannot be written as GFA");
            }
            if (!source_generated && !target_generated)
            {
                write_link(record.src, source_side, record.dst, target_side);
            }
            else if (source_generated)
            {
                midpoints[record.src].push_back({record.dst, target_side, source_side});
            }
            else
            {
                midpoints[record.dst].push_back({record.src, source_side, target_side});
            }
        }
        // A midpoint node added earlier splits one edge in two, so merge the two halves back
        std::vector<std::uint32_t> midpoint_order;
        midpoint_order.reserve(midpoints.size());
        for (const auto &entry : midpoints)
            midpoint_order.push_back(entry.first);
        std::sort(midpoint_order.begin(), midpoint_order.end());
        std::uint64_t contracted = 0u;
        for (const std::uint32_t midpoint : midpoint_order)
        {
            const auto &incidences = midpoints.at(midpoint);
            if (incidences.size() != 2u || incidences[0].own_side != 1u ||
                incidences[1].own_side != 1u)
            {
                throw std::runtime_error(
                    ".spqri generated midpoint is not a subdivided physical link; "
                    "it cannot be written as GFA");
            }
            write_link(incidences[0].other, incidences[0].other_side, incidences[1].other,
                       incidences[1].other_side);
            ++contracted;
        }
        for (std::uint32_t node = 0u; node < node_count; ++node)
        {
            if (generated[node] != 0u && midpoints.find(node) == midpoints.end())
            {
                throw std::runtime_error(
                    ".spqri has an isolated generated midpoint; it cannot be written as GFA");
            }
        }
        (void)contracted;

        // Write W lines for sample/haplotype paths, P lines otherwise
        for (std::size_t path = 0u; path < index.haplotype_paths.size(); ++path)
        {
            const auto &record = index.haplotype_paths[path];
            validate_haplotype_path_record(
                record, static_cast<std::uint64_t>(path) + 1u,
                static_cast<std::uint64_t>(index.haplotype_steps.size()));
            std::string steps;
            for (std::uint64_t step = record.step_begin; step < record.step_end; ++step)
            {
                const auto &value = index.haplotype_steps[static_cast<std::size_t>(step)];
                if (value.node >= node_count || value.is_reverse > 1u ||
                    generated[value.node] != 0u)
                {
                    throw std::runtime_error(".spqri haplotype step is not a GFA segment");
                }
                if (!steps.empty())
                    steps.push_back(',');
                steps.append(names[value.node]).push_back(value.is_reverse ? '-' : '+');
            }
            const auto optional_string = [&](std::uint32_t id) -> std::string
            {
                if (id == spqr_index::invalid_id)
                    return {};
                if (id >= index.strings.size())
                    throw std::runtime_error(".spqri haplotype string id is invalid");
                return index.name(id);
            };
            const std::string sample = optional_string(record.sample);
            if (!sample.empty())
            {
                std::string locus = optional_string(record.locus);
                if (locus.empty())
                    locus = "*";
                require_gfa_token(sample, "path sample");
                require_gfa_token(locus, "path locus");
                line.assign("W\t").append(sample).push_back('\t');
                line.append(record.haplotype == spqr_index::invalid_u64
                                ? std::string("*")
                                : std::to_string(record.haplotype));
                line.append("\t").append(locus).append("\t*\t*\t").append(steps);
            }
            else
            {
                std::string name = optional_string(record.name);
                if (name.empty())
                    name = "spqri_path_" + std::to_string(path + 1u);
                require_gfa_token(name, "path");
                line.assign("P\t").append(name).append("\t").append(steps).append("\t*");
            }
            if ((record.flags & spqr_index::haplotype_path_ineligible_flag) != 0u)
                line.append("\tHC:Z:incomplete");
            line.push_back('\n');
            gfa_write(out, line);
        }
    }

    std::string materialize_raw_spqri_as_gfa(const std::string &spqri_path)
    {
        struct stat before
        {
        };
        if (::stat(spqri_path.c_str(), &before) != 0)
            throw std::runtime_error("cannot stat .spqri input: " + spqri_path);
        spqr_index::LoadOptions options;
        options.load_haplotypes = true;
        options.strict_linear_direct = true;
        const auto index = spqr_index::IndexedSpqrTree::load_binary(spqri_path, options);

        std::error_code error;
        std::filesystem::path directory = std::filesystem::temp_directory_path(error);
        if (error)
            throw std::runtime_error("no temporary directory for the .spqri GFA replay");
        std::string pattern = (directory / "bubblefinder-spqri-replay-XXXXXX.gfa").string();
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        const int descriptor = ::mkstemps(buffer.data(), 4);
        if (descriptor < 0)
            throw std::runtime_error(std::string("cannot create the .spqri GFA replay: ") +
                                     std::strerror(errno));
        const std::string path(buffer.data());
        std::FILE *out = ::fdopen(descriptor, "wb");
        if (out == nullptr)
        {
            ::close(descriptor);
            std::remove(path.c_str());
            throw std::runtime_error("cannot open the .spqri GFA replay");
        }
        try
        {
            write_raw_spqri_as_gfa(index, out);
            if (std::fflush(out) != 0 || std::ferror(out) != 0)
                throw std::runtime_error("cannot flush the .spqri GFA replay");
        }
        catch (...)
        {
            std::fclose(out);
            std::remove(path.c_str());
            throw;
        }
        if (std::fclose(out) != 0)
        {
            std::remove(path.c_str());
            throw std::runtime_error("cannot close the .spqri GFA replay");
        }
        struct stat after
        {
        };
        if (::stat(spqri_path.c_str(), &after) != 0 || after.st_size != before.st_size ||
            after.st_mtim.tv_sec != before.st_mtim.tv_sec ||
            after.st_mtim.tv_nsec != before.st_mtim.tv_nsec || after.st_ino != before.st_ino)
        {
            std::remove(path.c_str());
            throw std::runtime_error(".spqri input changed while it was being read: " + spqri_path);
        }
        return path;
    }

}

// Writes the bubble pair export straight from a mapped partitioned .spqri index.
namespace bfcore::haplobubble
{
    namespace
    {

        struct OccurrenceCount
        {
            std::uint64_t count = 0;
        };

        template <class T, class = void> struct HasStepBegin : std::false_type
        {
        };

        template <class T>
        struct HasStepBegin<T, std::void_t<decltype(std::declval<T>().step_begin)>> : std::true_type
        {
        };

        template <class T, class = void> struct HasStepEnd : std::false_type
        {
        };

        template <class T>
        struct HasStepEnd<T, std::void_t<decltype(std::declval<T>().step_end)>> : std::true_type
        {
        };

        template <class Range> std::uint64_t range_begin(const Range &range)
        {
            if constexpr (HasStepBegin<Range>::value)
            {
                return range.step_begin;
            }
            else
            {
                return range.begin;
            }
        }

        template <class Range> std::uint64_t range_end(const Range &range)
        {
            if constexpr (HasStepEnd<Range>::value)
            {
                return range.step_end;
            }
            else
            {
                return range.end;
            }
        }

        void add_path_counts(std::map<std::string, EndpointEvidence> &endpoints,
                             const std::unordered_map<std::string, OccurrenceCount> &counts,
                             std::uint64_t path_id)
        {
            for (const auto &[name, count] : counts)
            {
                auto &endpoint = endpoints[name];
                endpoint.name = name;
                if (count.count == 1)
                {
                    endpoint.single_visit_paths.push_back(path_id);
                }
                else if (count.count > 1)
                {
                    endpoint.multi_visit_paths.push_back(path_id);
                }
            }
        }

        std::string orientation(const std::string &first, bool first_reverse,
                                const std::string &second, bool second_reverse)
        {
            return first + (first_reverse ? "-" : "+") + ">" + second +
                   (second_reverse ? "-" : "+");
        }

        std::uint64_t popcount64(std::uint64_t value) noexcept
        {
            std::uint64_t count = 0;
            while (value != 0u)
            {
                value &= value - 1u;
                ++count;
            }
            return count;
        }

        NativeClass native_class(::haplobubble::StrengthClass strength)
        {
            switch (strength)
            {
            case ::haplobubble::StrengthClass::Iso:
                return NativeClass::Iso;
            case ::haplobubble::StrengthClass::Allo:
                return NativeClass::Allo;
            case ::haplobubble::StrengthClass::Unknown:
                return NativeClass::Unknown;
            }
            throw std::logic_error("invalid mapped pair export strength class");
        }

        void require_mapped_input_identity(const std::filesystem::path &requested,
                                           const std::filesystem::path &selected)
        {
            std::error_code requested_error;
            std::error_code selected_error;
            const std::filesystem::path requested_canonical =
                std::filesystem::canonical(requested, requested_error);
            const std::filesystem::path selected_canonical =
                std::filesystem::canonical(selected, selected_error);
            if (requested_error || selected_error || requested_canonical != selected_canonical)
            {
                throw std::invalid_argument(
                    "mapped pair export request input is not the selected SPQRI path");
            }

            int flags = O_RDONLY;
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
            flags |= O_NOFOLLOW;
#endif
            const int requested_fd = ::open(requested_canonical.c_str(), flags);
            if (requested_fd < 0)
            {
                throw std::runtime_error("cannot open canonical mapped pair export request input");
            }
            const int selected_fd = ::open(selected_canonical.c_str(), flags);
            if (selected_fd < 0)
            {
                ::close(requested_fd);
                throw std::runtime_error("cannot open canonical selected SPQRI input");
            }
            struct stat requested_status
            {
            };
            struct stat selected_status
            {
            };
            const bool requested_ok = ::fstat(requested_fd, &requested_status) == 0;
            const bool selected_ok = ::fstat(selected_fd, &selected_status) == 0;
            const int requested_close = ::close(requested_fd);
            const int selected_close = ::close(selected_fd);
            if (!requested_ok || !selected_ok || requested_close != 0 || selected_close != 0 ||
                !S_ISREG(requested_status.st_mode) || !S_ISREG(selected_status.st_mode) ||
                requested_status.st_dev != selected_status.st_dev ||
                requested_status.st_ino != selected_status.st_ino ||
                requested_status.st_size != selected_status.st_size)
            {
                throw std::invalid_argument(
                    "mapped pair export request and selected SPQRI inode identities differ");
            }
        }

        class MappedPairExportRowSink final : public ::haplobubble::PartitionAllRowSink
        {
          public:
            MappedPairExportRowSink(const std::vector<std::string> &names,
                                    const spqr_partition_index::haplotype_postings::View &postings,
                                    bool include_trivial, PairDatasetRowSink &output)
                : names_(names), include_trivial_(include_trivial), output_(output)
            {
                const std::uint64_t profile_count = postings.counts().profile_count;
                if (profile_count == 0u ||
                    profile_count >
                        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) +
                            1u ||
                    profile_count >
                        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
                {
                    throw std::runtime_error(
                        "mapped pair export haplotype postings profile count is invalid");
                }
                profiles_.reserve(static_cast<std::size_t>(profile_count));
                for (std::uint64_t profile = 0u; profile != profile_count; ++profile)
                {
                    profiles_.push_back(
                        postings.profile_presence(static_cast<std::uint32_t>(profile)));
                }
            }

            void push(const ::haplobubble::PartitionAllRow &row) override
            {
                if (row.first >= row.second || row.second >= names_.size() ||
                    row.first_profile == ::haplobubble::invalid_partition_profile_id ||
                    row.second_profile == ::haplobubble::invalid_partition_profile_id ||
                    row.first_profile >= profiles_.size() ||
                    row.second_profile >= profiles_.size() || row.topology_mask == 0u ||
                    (row.nontrivial_topology_mask & ~row.topology_mask) != 0u)
                {
                    throw std::runtime_error("invalid mapped pair export classifier row");
                }

                const std::uint8_t output_mask =
                    include_trivial_ ? row.topology_mask : row.nontrivial_topology_mask;
                if (output_mask == 0u)
                    return;

                const auto &first =
                    profiles_[static_cast<std::size_t>(row.first_profile)].present_paths;
                const auto &second =
                    profiles_[static_cast<std::size_t>(row.second_profile)].present_paths;
                if (first.word_count != second.word_count || first.path_count != second.path_count)
                {
                    throw std::runtime_error("mapped pair export profile bitmap dimensions differ");
                }

                std::uint64_t shared = 0u;
                for (std::uint64_t word = 0u; word != first.word_count; ++word)
                {
                    shared += popcount64(first.word_at(word) & second.word_at(word));
                }
                if (shared > first.size || shared > second.size)
                {
                    throw std::runtime_error(
                        "mapped pair export profile intersection is inconsistent");
                }
                const std::uint64_t first_only = first.size - shared;
                const std::uint64_t second_only = second.size - shared;
                const NativeClass derived =
                    classify_native(first.size, second.size, first_only, second_only);
                if (derived != native_class(row.strength))
                {
                    throw std::runtime_error(
                        "mapped pair export haplotype postings classification parity mismatch");
                }

                PairSemantics semantics;
                semantics.native_class = derived;
                semantics.h_first = first.size;
                semantics.h_second = second.size;
                semantics.shared = shared;
                semantics.first_only = first_only;
                semantics.second_only = second_only;
                // Presence is per haplotype. Repeat visits don't count, so ambiguous is always 0
                semantics.ambiguous = 0u;

                const std::string &first_name = names_[row.first];
                const std::string &second_name = names_[row.second];
                const std::string oriented = orientation(first_name, false, second_name, false);
                output_.push({first_name, second_name, 1u, oriented, semantics, output_mask,
                              include_trivial_ &&
                                  (row.topology_mask &
                                   static_cast<std::uint8_t>(~row.nontrivial_topology_mask)) != 0u,
                              row.nontrivial_topology_mask != 0u});
                if (emitted_ == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error("mapped pair export row counter overflow");
                }
                ++emitted_;
            }

            std::uint64_t emitted() const noexcept { return emitted_; }

          private:
            const std::vector<std::string> &names_;
            bool include_trivial_ = false;
            PairDatasetRowSink &output_;
            std::vector<spqr_partition_index::haplotype_postings::ProfilePresenceView> profiles_;
            std::uint64_t emitted_ = 0u;
        };

        // Writes the final pairs when the `all` results are loaded again,
        // keeping only the chosen topology types
        class PresencePairExportRowSink final : public ::haplobubble::PartitionPresencePairConsumer
        {
          public:
            PresencePairExportRowSink(bool include_trivial, std::uint8_t allowed,
                                      PairDatasetRowSink &output)
                : include_trivial_(include_trivial), allowed_(allowed), output_(output)
            {
            }

            void push(const ::haplobubble::PartitionPresencePair &pair) override
            {
                const auto topology = static_cast<std::uint8_t>(pair.topology_mask & allowed_);
                const auto nontrivial =
                    static_cast<std::uint8_t>(pair.nontrivial_topology_mask & topology);
                if ((pair.nontrivial_topology_mask & ~pair.topology_mask) != 0u ||
                    pair.shared > pair.h_first || pair.shared > pair.h_second ||
                    pair.first.empty() || !(pair.first < pair.second))
                {
                    throw std::runtime_error("invalid mapped pair export reload pair");
                }
                const std::uint8_t output_mask = include_trivial_ ? topology : nontrivial;
                if (output_mask == 0u)
                    return;
                PairSemantics semantics;
                semantics.h_first = pair.h_first;
                semantics.h_second = pair.h_second;
                semantics.shared = pair.shared;
                semantics.first_only = pair.h_first - pair.shared;
                semantics.second_only = pair.h_second - pair.shared;
                semantics.ambiguous = 0u; // presence is per haplotype
                semantics.native_class =
                    classify_native(semantics.h_first, semantics.h_second, semantics.first_only,
                                    semantics.second_only);
                if (semantics.native_class != native_class(pair.strength))
                {
                    throw std::runtime_error(
                        "mapped pair export haplotype postings classification parity mismatch");
                }
                const std::string first(pair.first);
                const std::string second(pair.second);
                const std::string oriented = orientation(first, false, second, false);
                output_.push(
                    {first, second, 1u, oriented, semantics, output_mask,
                     include_trivial_ && (topology & static_cast<std::uint8_t>(~nontrivial)) != 0u,
                     nontrivial != 0u});
                endpoints_.insert(first);
                endpoints_.insert(second);
                if (emitted_ == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error("mapped pair export row counter overflow");
                }
                ++emitted_;
            }

            std::uint64_t emitted() const noexcept { return emitted_; }
            std::uint64_t endpoints() const noexcept { return endpoints_.size(); }

          private:
            bool include_trivial_ = false;
            std::uint8_t allowed_ = 0u;
            PairDatasetRowSink &output_;
            std::unordered_set<std::string> endpoints_;
            std::uint64_t emitted_ = 0u;
        };

        template <class Endpoint, class Resolver>
        std::string endpoint_name(const Endpoint &endpoint, const Resolver &resolve)
        {
            return resolve(endpoint.name);
        }

        template <class Candidates, class Resolver>
        void append_candidates(PairDataset &dataset, const Candidates &candidates,
                               const Resolver &resolve, bool include_trivial,
                               bool include_superbubbles, bool include_ultrabubbles)
        {
            std::uint8_t allowed = static_cast<std::uint8_t>(::haplobubble::TopologySnarl |
                                                             ::haplobubble::TopologyTwoSep);
            if (include_superbubbles)
            {
                allowed = static_cast<std::uint8_t>(allowed | ::haplobubble::TopologySuperbubble);
            }
            if (include_ultrabubbles)
            {
                allowed = static_cast<std::uint8_t>(allowed | ::haplobubble::TopologyUltrabubble);
            }

            for (const auto &clique : candidates.snarls)
            {
                for (std::size_t left = 0; left < clique.endpoints.size(); ++left)
                {
                    const auto first = endpoint_name(clique.endpoints[left], resolve);
                    for (std::size_t right = left + 1; right < clique.endpoints.size(); ++right)
                    {
                        const auto second = endpoint_name(clique.endpoints[right], resolve);
                        if (first == second)
                        {
                            continue;
                        }
                        bool listed_trivial = false;
                        for (const auto &pair : clique.trivial_pairs)
                        {
                            if ((pair.first == left && pair.second == right) ||
                                (pair.first == right && pair.second == left))
                            {
                                listed_trivial = true;
                                break;
                            }
                        }
                        const bool trivial = !clique.default_nontrivial || listed_trivial;
                        if (!include_trivial && trivial)
                        {
                            continue;
                        }
                        dataset.occurrences.push_back(
                            {first, second,
                             orientation(first, clique.endpoints[left].reverse, second,
                                         clique.endpoints[right].reverse),
                             ::haplobubble::TopologySnarl, trivial});
                    }
                }
            }

            for (const auto &pair : candidates.explicit_pairs)
            {
                const auto first = endpoint_name(pair.first, resolve);
                const auto second = endpoint_name(pair.second, resolve);
                const auto topology = static_cast<std::uint8_t>(pair.topology_mask & allowed);
                const auto nontrivial =
                    static_cast<std::uint8_t>(pair.nontrivial_topology_mask & topology);
                const auto trivial = static_cast<std::uint8_t>(topology & ~nontrivial);
                const auto oriented =
                    orientation(first, pair.first.reverse, second, pair.second.reverse);
                if (nontrivial != 0)
                {
                    dataset.occurrences.push_back({first, second, oriented, nontrivial, false});
                }
                if (include_trivial && trivial != 0)
                {
                    dataset.occurrences.push_back({first, second, oriented, trivial, true});
                }
            }
        }

        PairDataset from_paths(const std::vector<::haplobubble::EvidencePath> &paths,
                               const ::haplobubble::CompactCandidates &candidates,
                               const Context &context)
        {
            std::map<std::string, EndpointEvidence> endpoints;
            for (std::size_t path_id = 0; path_id < paths.size(); ++path_id)
            {
                const auto &path = paths[path_id];
                if (!path.eligible)
                {
                    continue;
                }
                std::unordered_map<std::string, OccurrenceCount> counts;
                for (const auto &endpoint : path.endpoints)
                {
                    ++counts[endpoint.name].count;
                }
                add_path_counts(endpoints, counts, static_cast<std::uint64_t>(path_id));
            }
            const auto resolve = [](const std::string &name) { return name; };
            for (const auto &clique : candidates.snarls)
            {
                for (const auto &endpoint : clique.endpoints)
                {
                    const auto name = resolve(endpoint.name);
                    endpoints[name].name = name;
                }
            }
            for (const auto &pair : candidates.explicit_pairs)
            {
                endpoints[pair.first.name].name = pair.first.name;
                endpoints[pair.second.name].name = pair.second.name;
            }

            PairDataset dataset;
            for (auto &[name, endpoint] : endpoints)
            {
                dataset.endpoints.push_back(std::move(endpoint));
            }
            append_candidates(dataset, candidates, resolve, context.includeTrivial,
                              context.allIncludeSuperbubbles, context.allIncludeUltrabubbles);
            return dataset;
        }

        PairDataset from_compact(const ::haplobubble::CompactEvidence &evidence,
                                 const ::haplobubble::CompactIdCandidates &candidates,
                                 const Context &context)
        {
            std::map<std::string, EndpointEvidence> endpoints;
            for (const auto &name : evidence.names)
            {
                if (name.empty() || !endpoints.emplace(name, EndpointEvidence{name}).second)
                {
                    throw std::invalid_argument(
                        "compact haplobubble evidence has empty or duplicate names");
                }
            }
            for (std::size_t path_id = 0; path_id < evidence.paths.size(); ++path_id)
            {
                const auto &path = evidence.paths[path_id];
                if (!path.eligible)
                {
                    continue;
                }
                const auto begin = range_begin(path);
                const auto end = range_end(path);
                if (begin > end || end > evidence.steps.size())
                {
                    throw std::invalid_argument("compact haplobubble path range is out of bounds");
                }
                std::unordered_map<std::string, OccurrenceCount> counts;
                for (std::uint64_t offset = begin; offset < end; ++offset)
                {
                    const auto name_id = evidence.steps[static_cast<std::size_t>(offset)];
                    if (name_id >= evidence.names.size())
                    {
                        throw std::invalid_argument(
                            "compact haplobubble step references an unknown name");
                    }
                    ++counts[evidence.names[name_id]].count;
                }
                add_path_counts(endpoints, counts, static_cast<std::uint64_t>(path_id));
            }

            const auto resolve = [&](auto id) -> std::string
            {
                const auto index = static_cast<std::size_t>(id);
                if (index >= candidates.names.size())
                {
                    throw std::invalid_argument(
                        "compact haplobubble candidate references an unknown name");
                }
                const auto &name = candidates.names[index];
                if (name.empty())
                {
                    throw std::invalid_argument("compact haplobubble candidate has an empty name");
                }
                endpoints[name].name = name;
                return name;
            };

            PairDataset dataset;
            append_candidates(dataset, candidates, resolve, context.includeTrivial,
                              context.allIncludeSuperbubbles, context.allIncludeUltrabubbles);
            for (auto &[name, endpoint] : endpoints)
            {
                dataset.endpoints.push_back(std::move(endpoint));
            }
            return dataset;
        }

        template <class Builder> bool run_if_requested(const Context &context, Builder &&builder)
        {
            if (!pair_export_requested())
            {
                return false;
            }
            const auto request = current_pair_export_request();
            run_pair_export(request, [&](const PairExportRequest &, BenchmarkSidecar *)
                            { return builder(); });
            return true;
        }

    }

    bool maybe_run_pair_export(const Context &context,
                               const std::vector<::haplobubble::EvidencePath> &paths,
                               const ::haplobubble::CompactCandidates &candidates)
    {
        return run_if_requested(context, [&] { return from_paths(paths, candidates, context); });
    }

    bool maybe_run_pair_export(const Context &context,
                               const ::haplobubble::CompactEvidence &evidence,
                               const ::haplobubble::CompactIdCandidates &candidates)
    {
        return run_if_requested(context,
                                [&] { return from_compact(evidence, candidates, context); });
    }

    CanonicalPairSummary
    run_mapped_partition_pair_export(const Context &context,
                                     const spqr_partition_index::Reader &reader,
                                     const std::string &index_path, std::uint32_t workers)
    {
        if (!pair_export_requested())
        {
            throw std::logic_error("mapped pair export route requires an active request");
        }
        const PairExportRequest &request = current_pair_export_request();
        // An index given by the user gets full checks. A temporary index built by this run only checks each part
        std::error_code same_error;
        const bool user_index =
            request.input_mode == InputMode::Spqri &&
            std::filesystem::equivalent(request.input, index_path, same_error) && !same_error;
        if (user_index)
            require_mapped_input_identity(request.input, index_path);

        // Use the normal `all` reload, after the input checks above
        spqr_partition_index::MappedPartitionViews mapped(index_path);
        ::haplobubble::spqr_topology::validate_mapped_shard_bindings(mapped, user_index);
        (void)reader;
        std::uint8_t allowed =
            static_cast<std::uint8_t>(::haplobubble::TopologySnarl | ::haplobubble::TopologyTwoSep);
        if (context.allIncludeSuperbubbles)
            allowed = static_cast<std::uint8_t>(allowed | ::haplobubble::TopologySuperbubble);
        if (context.allIncludeUltrabubbles)
            allowed = static_cast<std::uint8_t>(allowed | ::haplobubble::TopologyUltrabubble);

        return run_pair_export_stream(
            request,
            [&](PairDatasetRowSink &output,
                BenchmarkSidecar *sidecar) -> PairDatasetStreamCertificate
            {
                PairDatasetStreamCertificate stream;
                stream.stream_version = 1u;
                stream.evidence_semantics = std::string(logical_haplotype_presence_semantics);
                PresencePairExportRowSink sink(context.includeTrivial, allowed, output);
                std::uint64_t delivered = 0u;
                {
                    ::haplobubble::ScopedPartitionPresencePairCapture capture(sink);
                    (void)::haplobubble::compute_partition_spqr_to_tsv(
                        mapped, index_path + ".d1-capture-never-written",
                        ::haplobubble::CompactSelection::All, context.includeTrivial, workers);
                    if (!capture.completed())
                    {
                        throw std::runtime_error(
                            "mapped pair export reload did not reach its final pair stream");
                    }
                    delivered = capture.delivered();
                }
                stream.endpoint_profiles = sink.endpoints();
                stream.pair_occurrences = sink.emitted();
                if (sidecar != nullptr)
                {
                    sidecar->counter("partition_workers_requested", workers);
                    sidecar->counter("partition_workers_effective", workers);
                    sidecar->counter("mapped_classifier_pairs", delivered);
                }
                return stream;
            });
    }

    // Writes the haplotype pair export file and handles its options after the command line is parsed.
    namespace
    {

        std::optional<PairExportRequest> active_request;
        std::string all_command = "all";

        std::string take_value(int &position, int argc, char **argv, std::string_view option)
        {
            if (position + 1 >= argc)
            {
                throw std::invalid_argument(std::string(option) + " requires a value");
            }
            return argv[++position];
        }

        InputMode parse_input_mode(std::string_view value)
        {
            if (value == "graph-off")
            {
                return InputMode::GraphOff;
            }
            if (value == "graph-on")
            {
                return InputMode::GraphOn;
            }
            if (value == "spqri")
            {
                return InputMode::Spqri;
            }
            throw std::invalid_argument("--input-mode must be graph-off, graph-on, or spqri");
        }

        bool spqri_suffix(const std::filesystem::path &path)
        {
            return path.extension() == ".spqri";
        }

        [[noreturn]] void system_fail(const char *operation, const std::filesystem::path &path,
                                      int error)
        {
            throw std::runtime_error(std::string(operation) + " '" + path.string() +
                                     "': " + std::strerror(error));
        }

        class ScopedFd final
        {
          public:
            explicit ScopedFd(int fd = -1) noexcept : fd_(fd) {}
            ~ScopedFd()
            {
                if (fd_ >= 0)
                    ::close(fd_);
            }
            ScopedFd(const ScopedFd &) = delete;
            ScopedFd &operator=(const ScopedFd &) = delete;
            ScopedFd(ScopedFd &&other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
            ScopedFd &operator=(ScopedFd &&other) noexcept
            {
                if (this == &other)
                    return *this;
                if (fd_ >= 0)
                    ::close(fd_);
                fd_ = other.fd_;
                other.fd_ = -1;
                return *this;
            }
            int get() const noexcept { return fd_; }

          private:
            int fd_ = -1;
        };

        int open_directory_anchored(const std::filesystem::path &path)
        {
            const std::string direct = path.empty() ? "." : path.string();
            struct stat named
            {
            };
            if (::lstat(direct.c_str(), &named) != 0)
            {
                system_fail("cannot inspect pair export output directory", direct, errno);
            }
            if (!S_ISDIR(named.st_mode) || S_ISLNK(named.st_mode))
            {
                throw std::runtime_error("pair export output parent is not a direct directory: " +
                                         direct);
            }
            int flags = O_RDONLY;
#ifdef O_DIRECTORY
            flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
            flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
            flags |= O_NOFOLLOW;
#endif
            const int fd = ::open(direct.c_str(), flags);
            if (fd < 0)
            {
                system_fail("cannot open pair export output directory", direct, errno);
            }
            struct stat opened
            {
            };
            if (::fstat(fd, &opened) != 0)
            {
                const int error = errno;
                ::close(fd);
                system_fail("cannot inspect opened pair export output directory", direct, error);
            }
            if (!S_ISDIR(opened.st_mode) || opened.st_dev != named.st_dev ||
                opened.st_ino != named.st_ino)
            {
                ::close(fd);
                throw std::runtime_error(
                    "pair export output directory changed while being opened: " + direct);
            }
            return fd;
        }

        std::string unique_stage_name(std::string_view tag, std::uint64_t attempt)
        {
            static std::atomic<std::uint64_t> sequence{0u};
            const std::uint64_t tick = static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const std::uint64_t ticket = sequence.fetch_add(1u, std::memory_order_relaxed);
            std::ostringstream name;
            name << ".bf-haplobubble-d1-" << tag << '-' << std::hex
                 << static_cast<std::uint64_t>(::getpid()) << '-' << tick << '-' << ticket << '-'
                 << attempt;
            return name.str();
        }

        bool write_all(int fd, std::string_view bytes)
        {
            std::size_t offset = 0u;
            while (offset != bytes.size())
            {
                const ssize_t written = ::write(fd, bytes.data() + offset, bytes.size() - offset);
                if (written > 0)
                {
                    offset += static_cast<std::size_t>(written);
                    continue;
                }
                if (written < 0 && errno == EINTR)
                    continue;
                return false;
            }
            return true;
        }

        class StagedTarget final
        {
          public:
            StagedTarget(const std::filesystem::path &target, std::string_view tag)
                : target_(target),
                  parent_path_(target.parent_path().empty() ? std::filesystem::path(".")
                                                            : target.parent_path()),
                  target_name_(target.filename().string()),
                  parent_fd_(open_directory_anchored(parent_path_))
            {
                if (target_name_.empty() || target_name_ == "." || target_name_ == ".." ||
                    target_name_.find('/') != std::string::npos)
                {
                    throw std::invalid_argument("pair export output requires a file name");
                }
                for (std::uint64_t attempt = 0u; attempt != 256u; ++attempt)
                {
                    const std::string candidate = unique_stage_name(tag, attempt);
                    if (::mkdirat(parent_fd_.get(), candidate.c_str(), 0700) == 0)
                    {
                        stage_name_ = candidate;
                        break;
                    }
                    if (errno != EEXIST)
                    {
                        system_fail("cannot create private pair export staging directory",
                                    parent_path_ / candidate, errno);
                    }
                }
                if (stage_name_.empty())
                {
                    throw std::runtime_error(
                        "cannot allocate private pair export staging directory");
                }
                int flags = O_RDONLY;
#ifdef O_DIRECTORY
                flags |= O_DIRECTORY;
#endif
#ifdef O_CLOEXEC
                flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
                flags |= O_NOFOLLOW;
#endif
                const int opened = ::openat(parent_fd_.get(), stage_name_.c_str(), flags);
                if (opened < 0)
                {
                    const int error = errno;
                    ::unlinkat(parent_fd_.get(), stage_name_.c_str(), AT_REMOVEDIR);
                    system_fail("cannot open private pair export staging directory",
                                parent_path_ / stage_name_, error);
                }
                stage_fd_ = ScopedFd(opened);
                struct stat status
                {
                };
                if (::fstat(stage_fd_.get(), &status) != 0 || !S_ISDIR(status.st_mode) ||
                    status.st_uid != ::geteuid() || (status.st_mode & (S_IRWXG | S_IRWXO)) != 0u)
                {
                    stage_fd_ = ScopedFd();
                    ::unlinkat(parent_fd_.get(), stage_name_.c_str(), AT_REMOVEDIR);
                    throw std::runtime_error(
                        "private pair export staging directory failed its ownership/mode gate");
                }
                stage_path_ = parent_path_ / stage_name_;
            }

            ~StagedTarget()
            {
                if (stage_fd_.get() >= 0)
                {
                    ::unlinkat(stage_fd_.get(), payload_name(), 0);
                    stage_fd_ = ScopedFd();
                }
                if (parent_fd_.get() >= 0 && !stage_name_.empty())
                {
                    ::unlinkat(parent_fd_.get(), stage_name_.c_str(), AT_REMOVEDIR);
                }
            }
            StagedTarget(const StagedTarget &) = delete;
            StagedTarget &operator=(const StagedTarget &) = delete;

            std::filesystem::path payload_path() const { return stage_path_ / payload_name(); }

            void write_payload(std::string_view contents)
            {
                int flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
                flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
                flags |= O_NOFOLLOW;
#endif
                ScopedFd output(::openat(stage_fd_.get(), payload_name(), flags, 0600));
                if (output.get() < 0)
                {
                    system_fail("cannot create staged pair export receipt", payload_path(), errno);
                }
                if (!write_all(output.get(), contents))
                {
                    system_fail("cannot write staged pair export receipt", payload_path(), EIO);
                }
                if (::fsync(output.get()) != 0)
                {
                    system_fail("cannot fsync staged pair export receipt", payload_path(), errno);
                }
            }

            std::string sync_and_hash() const
            {
                int flags = O_RDWR;
#ifdef O_CLOEXEC
                flags |= O_CLOEXEC;
#endif
#ifdef O_NOFOLLOW
                flags |= O_NOFOLLOW;
#endif
                ScopedFd input(::openat(stage_fd_.get(), payload_name(), flags));
                if (input.get() < 0)
                {
                    system_fail("cannot open staged pair export output", payload_path(), errno);
                }
                struct stat before
                {
                };
                if (::fstat(input.get(), &before) != 0 || !S_ISREG(before.st_mode) ||
                    before.st_nlink != 1 || before.st_size < 0)
                {
                    throw std::runtime_error(
                        "staged pair export output failed its regular-file/link gate: " +
                        payload_path().string());
                }
                if (::fsync(input.get()) != 0)
                {
                    system_fail("cannot fsync staged pair export output", payload_path(), errno);
                }
                Sha256 digest;
                std::uint64_t bytes = 0u;
                char buffer[65536];
                for (;;)
                {
                    const ssize_t count = ::read(input.get(), buffer, sizeof(buffer));
                    if (count > 0)
                    {
                        const auto amount = static_cast<std::uint64_t>(count);
                        if (amount > std::numeric_limits<std::uint64_t>::max() - bytes)
                        {
                            throw std::overflow_error("pair export output byte count overflow");
                        }
                        bytes += amount;
                        digest.update(std::string_view(buffer, static_cast<std::size_t>(count)));
                        continue;
                    }
                    if (count == 0)
                        break;
                    if (errno == EINTR)
                        continue;
                    system_fail("cannot hash staged pair export output", payload_path(), errno);
                }
                struct stat after
                {
                };
                if (::fstat(input.get(), &after) != 0 || before.st_dev != after.st_dev ||
                    before.st_ino != after.st_ino || before.st_size != after.st_size ||
                    bytes != static_cast<std::uint64_t>(before.st_size))
                {
                    throw std::runtime_error(
                        "staged pair export output changed while being hashed: " +
                        payload_path().string());
                }
                return digest.finish_hex();
            }

            void publish()
            {
                if (target_linked_)
                {
                    throw std::logic_error("pair export staged output was published twice");
                }
                if (::linkat(stage_fd_.get(), payload_name(), parent_fd_.get(),
                             target_name_.c_str(), 0) != 0)
                {
                    system_fail("cannot publish pair export output without clobbering", target_,
                                errno);
                }
                target_linked_ = true;
                if (::fsync(parent_fd_.get()) != 0)
                {
                    system_fail("cannot fsync published pair export output directory", target_,
                                errno);
                }
                if (::unlinkat(stage_fd_.get(), payload_name(), 0) == 0)
                {
                    (void)::fsync(stage_fd_.get());
                }
            }

            bool rollback_noexcept() noexcept
            {
                if (!target_linked_)
                    return true;
                const bool removed = ::unlinkat(parent_fd_.get(), target_name_.c_str(), 0) == 0;
                const bool synced = ::fsync(parent_fd_.get()) == 0;
                if (removed && synced)
                    target_linked_ = false;
                return removed && synced;
            }

          private:
            static const char *payload_name() noexcept { return "payload"; }
            std::filesystem::path target_;
            std::filesystem::path parent_path_;
            std::string target_name_;
            ScopedFd parent_fd_;
            ScopedFd stage_fd_;
            std::string stage_name_;
            std::filesystem::path stage_path_;
            bool target_linked_ = false;
        };

        std::string commit_receipt(std::string_view sidecar_sha, std::string_view csv_sha,
                                   std::string_view json_sha)
        {
            std::ostringstream out;
            out << "{\"schema\":\"bubblefinder-haplobubble-pairs-commit/1.0.0\""
                << ",\"status\":\"complete\""
                << ",\"benchmark_sidecar_sha256\":\"" << sidecar_sha << "\""
                << ",\"pairs_csv_sha256\":\"" << csv_sha << "\""
                << ",\"summary_json_sha256\":\"" << json_sha << "\""
                << ",\"evidence_semantics\":\"" << logical_haplotype_presence_semantics
                << "\",\"completed\":true}\n";
            return out.str();
        }

    }

    std::string_view input_mode_name(InputMode mode) noexcept
    {
        switch (mode)
        {
        case InputMode::GraphOff:
            return "graph-off";
        case InputMode::GraphOn:
            return "graph-on";
        case InputMode::Spqri:
            return "spqri";
        }
        return "invalid";
    }

    CanonicalPairSummary run_pair_export(const PairExportRequest &request,
                                         const DatasetProducer &producer)
    {
        if (!producer)
        {
            throw std::invalid_argument("pair-export requires an explicit native dataset producer");
        }
        if (request.input.empty() || request.pairs_csv.empty() || request.summary_json.empty())
        {
            throw std::invalid_argument(
                "pair-export requires input, pair output, and summary output");
        }
        if (request.benchmark_sidecar.empty())
        {
            throw std::invalid_argument("pair-export requires --benchmark-sidecar (fail-closed)");
        }
        if (std::filesystem::exists(request.benchmark_sidecar))
        {
            throw std::invalid_argument("refusing to replace existing benchmark sidecar: " +
                                        request.benchmark_sidecar.string());
        }

        BenchmarkSidecar sidecar(request.benchmark_sidecar,
                                 BenchmarkRun{request.run_id, "pair-export",
                                              std::string(input_mode_name(request.input_mode))});
        auto extraction = sidecar.begin_phase("candidate_extraction");
        PairDataset dataset = producer(request, &sidecar);
        extraction.finish();
        sidecar.counter("endpoint_profiles", dataset.endpoints.size());
        sidecar.counter("pair_occurrences", dataset.occurrences.size());

        auto materialization = sidecar.begin_phase("pair_materialization");
        auto summary = write_canonical_pairs(request.pairs_csv, request.summary_json, dataset,
                                             input_mode_name(request.input_mode));
        materialization.finish();
        sidecar.counter("canonical_pairs", summary.pair_count);
        sidecar.counter("native_isobubbles", summary.iso_count);
        sidecar.counter("native_allobubbles", summary.allo_count);
        sidecar.counter("native_unknown", summary.unknown_count);
        sidecar.unavailable(
            "allobubble_mapping",
            "no correspondence is defined by the native haplobubble implementation");
        sidecar.unavailable(
            "parasnarl_mapping",
            "no correspondence is defined by the native haplobubble implementation");
        sidecar.unavailable("durability",
                            "outputs are flushed and atomically renamed but not fsync'd");
        sidecar.finish();
        return summary;
    }

    std::filesystem::path pair_export_commit_marker_path(const PairExportRequest &request)
    {
        return std::filesystem::path(request.benchmark_sidecar.string() + ".commit.json");
    }

    CanonicalPairSummary run_pair_export_stream(const PairExportRequest &request,
                                                const DatasetStreamProducer &producer)
    {
        if (!producer)
        {
            throw std::invalid_argument("mapped pair-export requires an explicit stream producer");
        }
        if (request.input.empty() || request.pairs_csv.empty() || request.summary_json.empty() ||
            request.benchmark_sidecar.empty())
        {
            throw std::invalid_argument(
                "mapped pair-export requires an input and all output paths");
        }
        const std::filesystem::path marker = pair_export_commit_marker_path(request);
        if (request.pairs_csv == request.summary_json ||
            request.pairs_csv == request.benchmark_sidecar ||
            request.summary_json == request.benchmark_sidecar || marker == request.pairs_csv ||
            marker == request.summary_json || marker == request.benchmark_sidecar)
        {
            throw std::invalid_argument("mapped pair-export output and commit paths must differ");
        }

        StagedTarget sidecar_stage(request.benchmark_sidecar, "sidecar");
        StagedTarget csv_stage(request.pairs_csv, "pairs");
        StagedTarget json_stage(request.summary_json, "summary");
        StagedTarget marker_stage(marker, "commit");

        CanonicalPairSummary summary;
        try
        {
            {
                BenchmarkSidecar sidecar(
                    sidecar_stage.payload_path(),
                    BenchmarkRun{request.run_id, "pair-export",
                                 std::string(input_mode_name(request.input_mode))});
                auto stream_phase = sidecar.begin_phase("mapped_pair_stream");
                summary = write_canonical_pair_stream(
                    csv_stage.payload_path(), json_stage.payload_path(),
                    input_mode_name(request.input_mode),
                    [&](PairDatasetRowSink &sink) { return producer(sink, &sidecar); });
                stream_phase.finish();
                sidecar.counter("canonical_endpoint_profiles", summary.endpoint_profile_count);
                sidecar.counter("pair_occurrences", summary.pair_occurrence_count);
                sidecar.counter("canonical_pairs", summary.pair_count);
                sidecar.counter("native_isobubbles", summary.iso_count);
                sidecar.counter("native_allobubbles", summary.allo_count);
                sidecar.counter("native_unknown", summary.unknown_count);
                sidecar.unavailable(
                    "allobubble_mapping",
                    "no correspondence is defined by the native haplobubble implementation");
                sidecar.unavailable(
                    "parasnarl_mapping",
                    "no correspondence is defined by the native haplobubble implementation");
                sidecar.finish();
            }

            if (summary.evidence_semantics != logical_haplotype_presence_semantics)
            {
                throw std::runtime_error(
                    "mapped pair export evidence-semantics certificate mismatch");
            }
            const std::string sidecar_sha = sidecar_stage.sync_and_hash();
            const std::string csv_sha = csv_stage.sync_and_hash();
            const std::string json_sha = json_stage.sync_and_hash();
            marker_stage.write_payload(commit_receipt(sidecar_sha, csv_sha, json_sha));
            (void)marker_stage.sync_and_hash();

            // The marker file is published last and marks the export as done.
            // Files found without it are leftovers and are never used
            sidecar_stage.publish();
            csv_stage.publish();
            json_stage.publish();
            marker_stage.publish();
        }
        catch (...)
        {
            const bool marker_removed = marker_stage.rollback_noexcept();
            const bool json_removed = json_stage.rollback_noexcept();
            const bool csv_removed = csv_stage.rollback_noexcept();
            const bool sidecar_removed = sidecar_stage.rollback_noexcept();
            if (!marker_removed || !json_removed || !csv_removed || !sidecar_removed)
            {
                throw std::runtime_error(
                    "mapped pair export rollback incomplete; absent commit marker is required");
            }
            throw;
        }
        return summary;
    }

    void preprocess_haplobubble_pairs_cli(int &argc, char **argv)
    {
        active_request.reset();
        if (argc < 2 || std::string_view(argv[1]) != "pair-export")
        {
            return;
        }

        PairExportRequest request;
        bool have_mode = false;
        std::vector<char *> retained;
        retained.reserve(static_cast<std::size_t>(argc));
        retained.push_back(argv[0]);
        retained.push_back(all_command.data());

        for (int position = 2; position < argc; ++position)
        {
            const std::string_view argument(argv[position]);
            if (argument == "--input-mode")
            {
                request.input_mode = parse_input_mode(take_value(position, argc, argv, argument));
                have_mode = true;
                continue;
            }
            if (argument.rfind("--input-mode=", 0) == 0)
            {
                request.input_mode =
                    parse_input_mode(argument.substr(std::string_view("--input-mode=").size()));
                have_mode = true;
                continue;
            }
            if (argument == "--summary-json")
            {
                request.summary_json = take_value(position, argc, argv, argument);
                continue;
            }
            if (argument == "--benchmark-sidecar")
            {
                request.benchmark_sidecar = take_value(position, argc, argv, argument);
                continue;
            }
            if (argument == "--run-id")
            {
                request.run_id = take_value(position, argc, argv, argument);
                continue;
            }
            if (argument == "-g")
            {
                retained.push_back(argv[position]);
                request.input = take_value(position, argc, argv, argument);
                retained.push_back(argv[position]);
                continue;
            }
            if (argument == "-o")
            {
                retained.push_back(argv[position]);
                request.pairs_csv = take_value(position, argc, argv, argument);
                retained.push_back(argv[position]);
                continue;
            }
            retained.push_back(argv[position]);
        }

        if (!have_mode)
        {
            throw std::invalid_argument("pair-export requires --input-mode");
        }
        if (request.input.empty() || request.pairs_csv.empty() || request.summary_json.empty() ||
            request.benchmark_sidecar.empty())
        {
            throw std::invalid_argument("pair-export requires -g, -o, --summary-json, and "
                                        "--benchmark-sidecar");
        }
        if (request.pairs_csv == request.summary_json ||
            request.pairs_csv == request.benchmark_sidecar ||
            request.summary_json == request.benchmark_sidecar)
        {
            throw std::invalid_argument(
                "pair-export output, summary, and sidecar paths must differ");
        }
        if (request.input_mode == InputMode::Spqri)
        {
            if (!spqri_suffix(request.input))
            {
                throw std::invalid_argument("--input-mode spqri requires a .spqri input");
            }
        }
        else if (spqri_suffix(request.input))
        {
            throw std::invalid_argument("graph input modes reject .spqri input");
        }
        if (request.run_id.empty())
        {
            request.run_id = "pair-export:" + std::string(input_mode_name(request.input_mode));
        }

        for (std::size_t index = 0; index < retained.size(); ++index)
        {
            argv[index] = retained[index];
        }
        argc = static_cast<int>(retained.size());
        argv[argc] = nullptr;
        active_request = std::move(request);
    }

    void configure_haplobubble_pairs_after_parse(Context &context)
    {
        if (!active_request.has_value())
        {
            return;
        }
        // The graph input modes only turn SP compression off or on. The output pairs are the same as with .spqri input
        if (active_request->input_mode == InputMode::GraphOff)
        {
            context.spCompressMode = Context::SpCompressMode::Off;
            context.forcePartitionedSpqri = true;
        }
        else if (active_request->input_mode == InputMode::GraphOn)
        {
            context.spCompressMode = Context::SpCompressMode::On;
            context.forcePartitionedSpqri = true;
        }
    }

    bool pair_export_requested() noexcept
    {
        return active_request.has_value();
    }

    const PairExportRequest &current_pair_export_request()
    {
        if (!active_request.has_value())
        {
            throw std::logic_error("pair-export request is not active");
        }
        return *active_request;
    }

}
