// Finds the haplobubble candidate pairs, sorts them with the haplotype paths that visit their ends, and writes
// the pair files.

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <istream>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <utility>
#include <vector>

#include "util/haplobubble.hpp"
#include "io/graph_io.hpp"
#include "util/safe_files.hpp"
#include "util/context.hpp"
#include "util/haplobubble_spqri_paths.hpp"
#include "util/spqr_generated_name.hpp"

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
                TopologySnarl | TopologySuperbubble | TopologyUltrabubble;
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
            const auto validate_list =
                [&](const std::vector<std::uint64_t> &postings, const char *kind)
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
                value > static_cast<std::uint8_t>(CompactSelection::All))
            {
                throw std::runtime_error("invalid haplobubble compact selection");
            }
        }

        void validate_pair_record(const CompactPairRecord &pair, std::size_t endpoint_count)
        {
            constexpr std::uint8_t known_topologies =
                TopologySnarl | TopologySuperbubble | TopologyUltrabubble;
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

        void write_byte(std::FILE *output, std::uint8_t value)
        {
            write_all(output, &value, 1);
        }

        void write_varuint(std::FILE *output, std::uint64_t value)
        {
            while (value >= 0x80u)
            {
                write_byte(output, static_cast<std::uint8_t>(value) | 0x80u);
                value >>= 7u;
            }
            write_byte(output, static_cast<std::uint8_t>(value));
        }

        void write_string(std::FILE *output, const std::string &value)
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

        void write_path_list(std::FILE *output, const std::vector<std::uint64_t> &paths)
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

        std::vector<std::uint64_t> read_path_list(std::istream &input, std::uint64_t path_count,
                                                  const char *what)
        {
            const std::size_t count = read_size(input, what);
            std::vector<std::uint64_t> result;
            result.reserve(count);
            std::uint64_t previous = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                const std::uint64_t delta = read_varuint(input, what);
                if ((i != 0 && delta == 0) ||
                    (i != 0 && previous > std::numeric_limits<std::uint64_t>::max() - delta))
                {
                    throw std::runtime_error(std::string("invalid haplobubble compact ") + what);
                }
                const std::uint64_t path = i == 0 ? delta : previous + delta;
                if (path >= path_count)
                {
                    throw std::runtime_error(std::string("haplobubble compact ") + what +
                                             " references an unknown path");
                }
                result.push_back(path);
                previous = path;
            }
            return result;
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
                result.explicit_pairs.push_back(
                    {pack_side(first.first, first.second), pack_side(second.first, second.second),
                     source.topology_mask, source.nontrivial_topology_mask});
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
                if (touched.capacity() < steps)
                    touched.reserve(steps);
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
            TopologySnarl | TopologySuperbubble | TopologyUltrabubble;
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
        };

        // Kept here as a static, so Context does not need a new field
        PreparedEvidenceCache &prepared_evidence_cache()
        {
            static PreparedEvidenceCache cache;
            return cache;
        }

        [[noreturn]] void fail_source_changed(const std::string &path, const char *phase)
        {
            throw std::runtime_error("direct path evidence source changed " + std::string(phase) +
                                     " loading: '" + path + "'");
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
            case Context::StrictBubbleMode::None:
                break;
            }
            throw std::logic_error("haplobubble compact output requested without a command mode");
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
            return;
        }

        MaterializedInput input(context);
        CompactEvidence evidence = read_gfa_compact_evidence(input.path());
        SourceIdentity after;
        try
        {
            after = source_identity(context.graphPath);
        }
        catch (const std::exception &)
        {
            fail_source_changed(context.graphPath, "after");
        }
        if (!(before == after))
        {
            fail_source_changed(context.graphPath, "during");
        }

        cache.source_path = context.graphPath;
        cache.source = after;
        cache.evidence = std::move(evidence);
        cache.evidence_ready = true;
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
        verify_prepared_source(cache, context, "before");
        if (!cache.evidence_ready)
        {
            throw std::runtime_error(
                "direct compact path evidence was not supplied by the graph reader");
        }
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

    CompactEvidence take_prepared_direct_compact_evidence(const Context &context)
    {
        PreparedEvidenceCache &cache = prepared_evidence_cache();
        verify_prepared_source(cache, context, "before");
        if (!cache.evidence_ready)
        {
            throw std::runtime_error(
                "direct compact path evidence was not supplied by the graph reader");
        }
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
        const CompactIndex index = build_compact_index(
            paths, candidates, compact_selection(context.strictBubbleMode), context.includeTrivial,
            context.allIncludeSuperbubbles, context.allIncludeUltrabubbles);

        atomic_output::write_file(context.outputPath, "haplobubble compact output",
                                  [&](std::FILE *output) { write_compact_index(output, index); });
    }

    void write_direct_snarl_output(const Context &context, CompactCandidates additional)
    {
        if (!additional.snarls.empty() || !additional.explicit_pairs.empty())
        {
            throw std::logic_error(
                "haplobubble strict ID-only output received legacy string factors");
        }
        CompactIdCandidates candidates = extract_snarl_factors_id(context);
        CompactEvidence evidence;
        if (context.inputFormat == Context::InputFormat::SpqrIndex)
        {
            verify_direct_input_identity(context, "before compact output");
            evidence = compact_evidence_from_spqri(*context.spqrIndex);
            std::cerr << "Note: direct .spqri compact output uses its embedded "
                         "physical path universe ("
                      << evidence.paths.size() << " records).\n";
        }
        else
        {
            evidence = take_prepared_direct_compact_evidence(context);
        }
        const bool had_candidates =
            !candidates.snarls.empty() || !candidates.explicit_pairs.empty();
        if (evidence.paths.empty() && had_candidates)
        {
            std::cerr << "Warning: input has no embedded physical path evidence; "
                         "all deferred classifications are unknown.\n";
        }
        const CompactIndex index = build_compact_index(
            evidence, candidates, compact_selection(context.strictBubbleMode),
            context.includeTrivial, context.allIncludeSuperbubbles, context.allIncludeUltrabubbles);
        atomic_output::write_file(context.outputPath, "haplobubble compact output",
                                  [&](std::FILE *output) { write_compact_index(output, index); });
    }

    // Reads haplotype paths and edge data from a SPQR index file.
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
                record.sense > 2u)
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
            return {};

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

        const std::uint64_t source_step_count =
            static_cast<std::uint64_t>(index.haplotype_steps.size());
        result.paths.reserve(index.haplotype_paths.size());
        std::size_t output_step_count = 0u;
        for (std::size_t path_index = 0u; path_index < index.haplotype_paths.size(); ++path_index)
        {
            const std::uint64_t path_ordinal = static_cast<std::uint64_t>(path_index) + 1u;
            const auto &path = index.haplotype_paths[path_index];
            validate_haplotype_path_record(path, path_ordinal, source_step_count);
            const std::size_t begin = static_cast<std::size_t>(path.step_begin);
            const std::size_t end = static_cast<std::size_t>(path.step_end);
            if (output_step_count > std::numeric_limits<std::size_t>::max() - (end - begin))
            {
                throw std::length_error("too many SPQRI haplotype steps");
            }
            output_step_count += end - begin;
        }
        result.steps.reserve(output_step_count);
        for (std::size_t path_index = 0u; path_index < index.haplotype_paths.size(); ++path_index)
        {
            const auto &path = index.haplotype_paths[path_index];
            const std::uint64_t path_ordinal = static_cast<std::uint64_t>(path_index) + 1u;
            const std::size_t begin = static_cast<std::size_t>(path.step_begin);
            const std::size_t end = static_cast<std::size_t>(path.step_end);
            const std::uint64_t output_begin = static_cast<std::uint64_t>(result.steps.size());
            for (std::size_t step_index = begin; step_index < end; ++step_index)
            {
                const auto &step = index.haplotype_steps[step_index];
                if (step.node >= node_count || step.is_reverse > 1u)
                {
                    std::ostringstream message;
                    message << "invalid SPQRI haplotype step at record " << path_ordinal << " step "
                            << (step_index - begin + 1u);
                    throw std::runtime_error(message.str());
                }
                if (generated[step.node] != 0u)
                {
                    std::ostringstream message;
                    message << "SPQRI haplotype record " << path_ordinal << " step "
                            << (step_index - begin + 1u) << " references a generated graph node";
                    throw std::runtime_error(message.str());
                }
                result.steps.push_back(node_name_ids[step.node]);
            }
            result.paths.push_back(
                {output_begin, static_cast<std::uint64_t>(result.steps.size()), true});
        }
        return result;
    }

}
