// Fills the top view, the table of bubble results of one query, from the SPQR trees of an index.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <numeric>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "util/top_view.hpp"
#include "util/all_topology.hpp"
#include "util/haplobubble.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/minimality.hpp"

// Reads and checks the in memory table of bubble results built from the SPQR trees.
// It holds single nodes, node pairs and cliques of bubble ends.
namespace spqr_partition_index::top_view
{
    AtomRecord query_atom(const writer::CanonicalNameNamespaceStorage *owner, std::uint32_t rank)
    {
        if (!owner)
            throw std::runtime_error("missing query atom authority");
        return owner->query_singleton_atom(rank);
    }
    namespace
    {

        constexpr std::uint64_t alignment = section_alignment;

        [[noreturn]] void fail(std::string_view detail)
        {
            throw std::runtime_error(std::string("invalid TOPVIEW section: ") +
                                     std::string(detail));
        }

        bool little_endian() noexcept
        {
            const std::uint16_t value = 1u;
            return *reinterpret_cast<const std::uint8_t *>(&value) == 1u;
        }

        std::uint64_t add(std::uint64_t left, std::uint64_t right, std::string_view detail)
        {
            if (left > invalid_u64 - right)
                fail(detail);
            return left + right;
        }

        std::uint64_t multiply(std::uint64_t left, std::uint64_t right, std::string_view detail)
        {
            if (left != 0u && right > invalid_u64 / left)
                fail(detail);
            return left * right;
        }

        std::uint64_t aligned(std::uint64_t value)
        {
            const std::uint64_t rest = value % alignment;
            return rest == 0u ? value : add(value, alignment - rest, "alignment");
        }

        std::uint64_t count(std::size_t value)
        {
            if (value > static_cast<std::size_t>(invalid_u64))
                fail("host count");
            return static_cast<std::uint64_t>(value);
        }

        std::size_t native_size(std::uint64_t value)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail("host address width");
            }
            return static_cast<std::size_t>(value);
        }

        std::size_t array_index(TopViewArray array)
        {
            const auto value = static_cast<std::size_t>(array);
            if (value >= top_view_array_count)
                fail("array id");
            return value;
        }

        std::uint64_t element_size(TopViewArray array, std::uint64_t capabilities = 0)
        {
            if (array == TopViewArray::clique_exceptions &&
                (capabilities & packed_exception_blocks_capability) != 0)
                return 1u;
            switch (array)
            {
            case TopViewArray::atoms:
                return sizeof(AtomRecord);
            case TopViewArray::alias_offsets:
                return sizeof(std::uint64_t);
            case TopViewArray::alias_raws:
                return sizeof(std::uint64_t);
            case TopViewArray::pair_factors:
                return sizeof(PairFactorRecord);
            case TopViewArray::cliques:
                return sizeof(CliqueFactorRecord);
            case TopViewArray::clique_endpoints:
                return sizeof(std::uint32_t);
            case TopViewArray::clique_exceptions:
                return sizeof(CliqueExceptionRecord);
            case TopViewArray::oriented_relations:
                return sizeof(OrientedRelationRecord);
            case TopViewArray::oriented_rc_order:
                return sizeof(std::uint64_t);
            case TopViewArray::count:
                break;
            }
            fail("array element size");
        }

        std::uint64_t element_alignment(TopViewArray array)
        {
            switch (array)
            {
            case TopViewArray::atoms:
                return alignof(AtomRecord);
            case TopViewArray::alias_offsets:
                return alignof(std::uint64_t);
            case TopViewArray::alias_raws:
                return alignof(std::uint64_t);
            case TopViewArray::pair_factors:
                return alignof(PairFactorRecord);
            case TopViewArray::cliques:
                return alignof(CliqueFactorRecord);
            case TopViewArray::clique_endpoints:
                return alignof(std::uint32_t);
            case TopViewArray::clique_exceptions:
                return alignof(CliqueExceptionRecord);
            case TopViewArray::oriented_relations:
                return alignof(OrientedRelationRecord);
            case TopViewArray::oriented_rc_order:
                return alignof(std::uint64_t);
            case TopViewArray::count:
                break;
            }
            fail("array element alignment");
        }

        template <class T> void write_vector(std::ostream &out, const std::vector<T> &values)
        {
            if (values.empty())
                return;
            const std::uint64_t bytes =
                multiply(count(values.size()), sizeof(T), "column byte size");
            if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
            {
                fail("column exceeds streamsize");
            }
            out.write(reinterpret_cast<const char *>(values.data()),
                      static_cast<std::streamsize>(bytes));
            if (!out)
                fail("column write");
        }

        void write_zeroes(std::ostream &out, std::uint64_t bytes)
        {
            static constexpr std::array<char, 8> zero{};
            while (bytes != 0u)
            {
                const auto chunk =
                    static_cast<std::size_t>(std::min<std::uint64_t>(bytes, zero.size()));
                out.write(zero.data(), static_cast<std::streamsize>(chunk));
                if (!out)
                    fail("padding write");
                bytes -= chunk;
            }
        }

        auto relation_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            if (relation.first_atom >= data.endpoint_domain_size() ||
                relation.second_atom >= data.endpoint_domain_size())
            {
                fail("atom reference");
            }
            // Atoms (node names) are stored in name rank order, so atom ids sort like ranks and no AtomRecord is read
            return std::tuple<std::uint32_t, std::uint8_t, std::uint32_t, std::uint8_t>{
                relation.first_atom, relation.first_reverse, relation.second_atom,
                relation.second_reverse};
        }

        auto reverse_complement_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            if (relation.first_atom >= data.endpoint_domain_size() ||
                relation.second_atom >= data.endpoint_domain_size())
            {
                fail("atom reference");
            }
            return std::tuple<std::uint32_t, std::uint8_t, std::uint32_t, std::uint8_t>{
                relation.second_atom, static_cast<std::uint8_t>(1u - relation.second_reverse),
                relation.first_atom, static_cast<std::uint8_t>(1u - relation.first_reverse)};
        }

        auto relation_group_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            return std::min(relation_key(data, relation), reverse_complement_key(data, relation));
        }

        int compare_clique_endpoints(const TopViewData &data, const CliqueFactorRecord &left,
                                     const CliqueFactorRecord &right)
        {
            const std::uint64_t common =
                std::min<std::uint64_t>(left.endpoints_count, right.endpoints_count);
            for (std::uint64_t i = 0u; i != common; ++i)
            {
                const std::uint32_t l =
                    data.clique_endpoints.at(native_size(left.endpoints_begin + i));
                const std::uint32_t r =
                    data.clique_endpoints.at(native_size(right.endpoints_begin + i));
                if (l < r)
                    return -1;
                if (r < l)
                    return 1;
            }
            if (left.endpoints_count < right.endpoints_count)
                return -1;
            if (right.endpoints_count < left.endpoints_count)
                return 1;
            return 0;
        }

        void validate_relation(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            if (relation.first_atom >= data.endpoint_domain_size() ||
                relation.second_atom >= data.endpoint_domain_size() ||
                relation.first_atom == relation.second_atom || relation.first_reverse > 1u ||
                relation.second_reverse > 1u || relation.reserved != 0u ||
                (relation.flags & ~allowed_oriented_relation_flags) != 0u ||
                !valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
            {
                fail("oriented relation");
            }
            const bool ordered = (relation.flags & oriented_relation_ordered_flag) != 0u;
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (!ordered || (relation.topology_mask & predicate_superbubble) == 0u ||
                    (relation.topology_mask & predicate_ultrabubble) != 0u)
                {
                    fail("directed superbubble relation");
                }
            }
            else if (relation.kind == OrientedRelationKind::signed_ultrabubble)
            {
                if (ordered || (relation.topology_mask & predicate_ultrabubble) == 0u ||
                    (relation.topology_mask & predicate_snarl) == 0u ||
                    reverse_complement_key(data, relation) < relation_key(data, relation))
                {
                    fail("signed ultrabubble relation");
                }
            }
            else
            {
                fail("oriented relation kind");
            }
        }

    }

    bool fingerprint_is_nonzero(const std::array<std::uint8_t, 32> &fingerprint) noexcept
    {
        return std::any_of(fingerprint.begin(), fingerprint.end(),
                           [](std::uint8_t byte) { return byte != 0u; });
    }

    bool valid_topology_masks(std::uint8_t topology_mask, std::uint8_t nontrivial_mask) noexcept
    {
        return topology_mask != 0u &&
               (topology_mask & static_cast<std::uint8_t>(~known_predicates)) == 0u &&
               (nontrivial_mask & static_cast<std::uint8_t>(~topology_mask)) == 0u &&
               (((topology_mask & predicate_ultrabubble) == 0u) ||
                ((topology_mask & predicate_snarl) != 0u)) &&
               (((nontrivial_mask & predicate_ultrabubble) == 0u) ||
                ((nontrivial_mask & predicate_snarl) != 0u));
    }

    bool atom_semantic_less(const AtomRecord &left, const AtomRecord &right) noexcept
    {
        return left.canonical_name_rank < right.canonical_name_rank;
    }

    bool pair_factor_semantic_less(const TopViewData &data, const PairFactorRecord &left,
                                   const PairFactorRecord &right)
    {
        if (left.first_atom >= data.endpoint_domain_size() ||
            left.second_atom >= data.endpoint_domain_size() ||
            right.first_atom >= data.endpoint_domain_size() ||
            right.second_atom >= data.endpoint_domain_size())
        {
            fail("atom reference");
        }
        return std::pair<std::uint32_t, std::uint32_t>{left.first_atom, left.second_atom} <
               std::pair<std::uint32_t, std::uint32_t>{right.first_atom, right.second_atom};
    }

    bool same_pair_factor_key(const TopViewData &data, const PairFactorRecord &left,
                              const PairFactorRecord &right)
    {
        return !pair_factor_semantic_less(data, left, right) &&
               !pair_factor_semantic_less(data, right, left);
    }

    // Query only. With equal ranks, unsigned comes first, then sort by signs
    int compare_signed_clique_tail(const TopViewData &data, const CliqueFactorRecord &left,
                                   const CliqueFactorRecord &right)
    {
        // Order cliques as unsigned, then signed snarl, then 2 separation port cliques, then by signs
        const auto kind = [](const CliqueFactorRecord &clique)
        {
            return (clique.flags & clique_signed_endpoints_flag) != 0u ? 1
                   : (clique.flags & clique_two_sep_ports_flag) != 0u  ? 2
                                                                       : 0;
        };
        const int ls = kind(left), rs = kind(right);
        if (ls != rs)
            return ls < rs ? -1 : 1;
        if (!ls)
            return 0;
        for (std::uint64_t i = 0u; i != left.endpoints_count; ++i)
        {
            const auto l =
                data.query_clique_endpoint_signs.at(native_size(left.endpoints_begin + i));
            const auto r =
                data.query_clique_endpoint_signs.at(native_size(right.endpoints_begin + i));
            if (l != r)
                return l < r ? -1 : 1;
        }
        return 0;
    }

    bool clique_factor_semantic_less(const TopViewData &data, const CliqueFactorRecord &left,
                                     const CliqueFactorRecord &right)
    {
        const int order = compare_clique_endpoints(data, left, right);
        if (order != 0 || !data.signed_endpoints())
            return order < 0;
        return compare_signed_clique_tail(data, left, right) < 0;
    }

    bool same_clique_factor_key(const TopViewData &data, const CliqueFactorRecord &left,
                                const CliqueFactorRecord &right)
    {
        const int order = compare_clique_endpoints(data, left, right);
        if (order != 0 || !data.signed_endpoints())
            return order == 0;
        return compare_signed_clique_tail(data, left, right) == 0;
    }

    bool oriented_relation_semantic_less(const TopViewData &data,
                                         const OrientedRelationRecord &left,
                                         const OrientedRelationRecord &right)
    {
        return relation_key(data, left) < relation_key(data, right);
    }

    bool same_oriented_relation_key(const TopViewData &data, const OrientedRelationRecord &left,
                                    const OrientedRelationRecord &right)
    {
        return relation_key(data, left) == relation_key(data, right);
    }

    bool oriented_relation_group_less(const TopViewData &data, const OrientedRelationRecord &left,
                                      const OrientedRelationRecord &right)
    {
        return relation_group_key(data, left) < relation_group_key(data, right);
    }

    static void validate_top_view_data_binding(const TopViewData &data, bool logical_unbound)
    {
        if (!little_endian())
            fail("big-endian host");
        if (!data.pending_oriented_groups.empty())
        {
            fail("unfinalized oriented relation groups");
        }
        for (std::size_t i = 0; i < data.query_small_s3.size(); ++i)
        {
            const auto &small = data.query_small_s3[i];
            if (small.ranks[0] >= small.ranks[1] || small.ranks[1] >= small.ranks[2] ||
                small.ranks[2] >= data.canonical_name_count ||
                (i && data.query_small_s3[i - 1].ranks >= small.ranks))
                fail("query S3 rank/order");
            for (unsigned q = 0; q < 4u; ++q)
            {
                const auto packed = small.mask(q);
                if ((packed != 0u && !valid_topology_masks(packed & 15u, packed >> 4u)) ||
                    (q == 0u && (packed & predicate_two_sep) == 0u) ||
                    ((packed & 15u) & ~(small.mask(0) & 15u)))
                    fail("query S3 masks");
            }
        }
        if (data.shard_index == invalid_u64 ||
            (logical_unbound ? (data.shard_size != 0u || data.shard_offset != 0u)
                             : data.shard_size == 0u) ||
            data.global_node_count == 0u || data.shard_node_count == 0u ||
            data.shard_node_count > data.global_node_count || data.canonical_name_count == 0u ||
            !supported_capabilities(data.capabilities) ||
            !fingerprint_is_nonzero(data.node_namespace_fingerprint))
        {
            fail("header binding");
        }
        (void)add(data.global_pair_begin, count(data.pair_factors.size()), "global pair ordinal");
        (void)add(data.global_clique_begin, count(data.cliques.size()), "global clique ordinal");
        (void)add(data.global_relation_begin, count(data.oriented_relations.size()),
                  "global relation ordinal");

        if (data.query_atom_authority)
        {
            if (!data.query_rank_endpoints || !data.implicit_singleton_aliases() ||
                !data.atoms.empty() || data.canonical_name_count != data.global_node_count ||
                data.query_rank_membership.size() != (data.canonical_name_count + 63u) / 64u)
                fail("query atom authority binding");
            std::size_t ordinal = 0;
            for (std::size_t w = 0; w < data.query_rank_membership.size(); ++w)
            {
                auto bits = data.query_rank_membership[w];
                while (bits)
                {
                    const auto rank = std::uint64_t{w} * 64u + __builtin_ctzll(bits);
                    if (rank >= data.canonical_name_count ||
                        ordinal >= data.query_atom_ranks.size() ||
                        data.query_atom_ranks[ordinal++] != rank)
                        fail("query rank membership coverage");
                    bits &= bits - 1u;
                }
            }
            if (ordinal != data.query_atom_ranks.size())
                fail("query rank membership tail");
        }
        else if (!data.query_atom_ranks.empty() || !data.query_rank_membership.empty())
            fail("query atom columns lack authority");
        if (data.implicit_singleton_aliases())
        {
            if (!data.alias_offsets.empty() || !data.alias_raws.empty())
                fail("implicit aliases have physical columns");
        }
        else if (data.alias_offsets.size() != data.atoms.size() + 1u ||
                 data.alias_offsets.empty() || data.alias_offsets.front() != 0u ||
                 data.alias_offsets.back() != data.alias_raws.size())
        {
            fail("alias offsets");
        }
        for (std::size_t i = 0u; i != data.atom_count(); ++i)
        {
            const auto atom = data.atom_at(i);
            if (atom.reserved != 0u || atom.canonical_name_rank >= data.canonical_name_count ||
                atom.representative_global_raw >= data.global_node_count ||
                (i != 0u && !atom_semantic_less(data.atom_at(i - 1u), atom)))
            {
                fail("atom order or binding");
            }
            if (data.implicit_singleton_aliases())
                continue;
            const std::uint64_t begin = data.alias_offsets[i];
            const std::uint64_t end = data.alias_offsets[i + 1u];
            if (begin >= end || end > data.alias_raws.size() ||
                data.alias_raws[native_size(begin)] != atom.representative_global_raw)
            {
                fail("atom alias range");
            }
            for (std::uint64_t j = begin; j != end; ++j)
            {
                const std::uint64_t raw = data.alias_raws[native_size(j)];
                if (raw >= data.global_node_count ||
                    (j != begin && data.alias_raws[native_size(j - 1u)] >= raw))
                {
                    fail("atom aliases");
                }
            }
        }

        // Check that the ranks used are really present, with a small bitmap instead of binary searches
        std::vector<std::uint64_t> referenced_ranks;
        if (data.query_rank_endpoints && !data.query_atom_authority)
        {
            referenced_ranks.resize((data.canonical_name_count + 63u) / 64u);
            for (const auto &atom : data.atoms)
                referenced_ranks[atom.canonical_name_rank / 64u] |=
                    std::uint64_t{1} << (atom.canonical_name_rank % 64u);
        }
        const auto &membership =
            data.query_atom_authority ? data.query_rank_membership : referenced_ranks;
        const auto require_endpoint = [&](std::uint32_t endpoint)
        {
            if (endpoint >= data.endpoint_domain_size() ||
                (data.query_rank_endpoints &&
                 !(membership[endpoint / 64u] & (std::uint64_t{1} << (endpoint % 64u)))))
                fail("factor references an absent endpoint");
        };
        const bool signed_endpoints = data.signed_endpoints();
        if (signed_endpoints
                ? (!data.query_clique_endpoint_signs.empty() &&
                   data.query_clique_endpoint_signs.size() != data.clique_endpoints.size())
                : !data.query_clique_endpoint_signs.empty())
            fail("query signed clique endpoint column");
        // Sign combinations, only for snarl records
        // The low 4 bits say which are present, the high 4 bits which are non trivial
        const auto valid_signed_pair_flags = [](const PairFactorRecord &pair)
        {
            const auto present = pair.flags & 15u, nontrivial = (pair.flags >> 4u) & 15u;
            const bool snarl = (pair.topology_mask & predicate_snarl) != 0u;
            const bool snarl_nontrivial = (pair.nontrivial_mask & predicate_snarl) != 0u;
            // Separation pair combos (bits 8-11) exist only on separation pair records. None means no sides ('.')
            const auto two_sep =
                (pair.flags >> haplobubble::signed_endpoints::pair_two_sep_shift) & 15u;
            return (pair.flags & ~haplobubble::signed_endpoints::pair_flags_mask) == 0u &&
                   (nontrivial & ~present) == 0u && (present != 0u) == snarl &&
                   (nontrivial != 0u) == snarl_nontrivial &&
                   (two_sep == 0u || (pair.topology_mask & predicate_two_sep) != 0u);
        };
        for (std::size_t i = 0u; i != data.pair_factors.size(); ++i)
        {
            const PairFactorRecord &pair = data.pair_factors[i];
            require_endpoint(pair.first_atom);
            require_endpoint(pair.second_atom);
            if (pair.first_atom >= data.endpoint_domain_size() ||
                pair.second_atom >= data.endpoint_domain_size() ||
                pair.first_atom >= pair.second_atom ||
                (signed_endpoints ? !valid_signed_pair_flags(pair) : pair.flags != 0u) ||
                pair.reserved != 0u ||
                !valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                (pair.topology_mask & (predicate_two_sep | predicate_snarl)) == 0u ||
                (i != 0u && !pair_factor_semantic_less(data, data.pair_factors[i - 1u], pair)))
            {
                fail("pair factors are not sorted/reduced");
            }
        }

        std::uint64_t endpoint_cursor = 0u;
        std::uint64_t exception_cursor = 0u;
        for (std::size_t i = 0u; i != data.cliques.size(); ++i)
        {
            const CliqueFactorRecord &clique = data.cliques[i];
            if ((data.query_clique_storage_order.empty() &&
                 (clique.endpoints_begin != endpoint_cursor ||
                  clique.exceptions_begin != exception_cursor)) ||
                clique.endpoints_count < 2u ||
                (clique.flags &
                 ~(signed_endpoints ? clique_signed_endpoints_flag | clique_two_sep_ports_flag
                                    : 0u)) != 0u ||
                clique.flags == (clique_signed_endpoints_flag | clique_two_sep_ports_flag) ||
                (clique.flags != 0u && data.query_clique_endpoint_signs.empty()) ||
                ((clique.flags & clique_two_sep_ports_flag) != 0u &&
                 (clique.topology_mask != predicate_two_sep ||
                  (clique.nontrivial_mask & ~predicate_two_sep) != 0u)) ||
                clique.reserved != 0u ||
                !valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & (predicate_two_sep | predicate_snarl)) == 0u)
            {
                fail("clique header");
            }
            const bool signed_clique = (clique.flags & clique_signed_endpoints_flag) != 0u;
            const bool port_clique = (clique.flags & clique_two_sep_ports_flag) != 0u;
            endpoint_cursor = add(endpoint_cursor, clique.endpoints_count, "clique endpoint range");
            exception_cursor =
                add(exception_cursor, clique.exceptions_count, "clique exception range");
            if (endpoint_cursor > data.clique_endpoints.size() ||
                exception_cursor > data.clique_exceptions.size() ||
                clique.endpoints_begin > data.clique_endpoints.size() ||
                clique.endpoints_count > data.clique_endpoints.size() - clique.endpoints_begin ||
                clique.exceptions_begin > data.clique_exceptions.size() ||
                clique.exceptions_count > data.clique_exceptions.size() - clique.exceptions_begin)
            {
                fail("clique range");
            }
            std::uint64_t distinct_endpoints = 0u;
            for (std::uint64_t j = 0u; j != clique.endpoints_count; ++j)
            {
                const std::uint32_t atom =
                    data.clique_endpoints[native_size(clique.endpoints_begin + j)];
                require_endpoint(atom);
                const auto previous =
                    j == 0u ? 0u
                            : data.clique_endpoints[native_size(clique.endpoints_begin + j - 1u)];
                if (signed_clique)
                {
                    const auto sign =
                        data.query_clique_endpoint_signs[native_size(clique.endpoints_begin + j)];
                    const auto previous_sign = j == 0u
                                                   ? 0u
                                                   : data.query_clique_endpoint_signs[native_size(
                                                         clique.endpoints_begin + j - 1u)];
                    if (atom >= data.endpoint_domain_size() || sign > 1u ||
                        (j != 0u &&
                         (previous > atom || (previous == atom && previous_sign >= sign))))
                        fail("signed clique endpoint order");
                    distinct_endpoints += j == 0u || previous != atom;
                    continue;
                }
                ++distinct_endpoints;
                if (atom >= data.endpoint_domain_size() || (j != 0u && previous >= atom) ||
                    (port_clique &&
                     data.query_clique_endpoint_signs[native_size(clique.endpoints_begin + j)] >
                         15u))
                {
                    fail("clique endpoint order");
                }
            }
            if (distinct_endpoints < 2u)
                fail("clique has fewer than two endpoints");
            const CliqueExceptionRecord *previous = nullptr;
            for (std::uint64_t j = 0u; j != clique.exceptions_count; ++j)
            {
                const auto &exception =
                    data.clique_exceptions[native_size(clique.exceptions_begin + j)];
                const std::uint8_t effective = exception.topology_override == topology_mask_inherit
                                                   ? clique.topology_mask
                                                   : exception.topology_override;
                const bool side_only = exception.flags == exception_side_only_flag;
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count ||
                    (exception.flags != 0u && !(port_clique && side_only)) ||
                    (side_only && (exception.topology_override != topology_mask_inherit ||
                                   exception.nontrivial_mask != clique.nontrivial_mask)) ||
                    (effective & static_cast<std::uint8_t>(~clique.topology_mask)) != 0u ||
                    (exception.nontrivial_mask & static_cast<std::uint8_t>(~effective)) != 0u ||
                    (previous != nullptr &&
                     std::pair{previous->first_index, previous->second_index} >=
                         std::pair{exception.first_index, exception.second_index}))
                {
                    fail("clique exceptions");
                }
                previous = &exception;
            }
            if (i != 0u && !clique_factor_semantic_less(data, data.cliques[i - 1u], clique))
            {
                fail("cliques are not sorted/reduced");
            }
        }
        if (endpoint_cursor != data.clique_endpoints.size() ||
            exception_cursor != data.clique_exceptions.size())
        {
            fail("unowned clique columns");
        }
        if (!data.query_clique_storage_order.empty())
        {
            if (!data.query_rank_endpoints ||
                data.query_clique_storage_order.size() != data.cliques.size())
                fail("query clique storage permutation count");
            endpoint_cursor = exception_cursor = 0u;
            for (auto ordinal : data.query_clique_storage_order)
            {
                if (ordinal >= data.cliques.size())
                    fail("query clique storage ordinal");
                const auto &clique = data.cliques[ordinal];
                if (clique.endpoints_begin != endpoint_cursor ||
                    clique.exceptions_begin != exception_cursor)
                    fail("query clique storage overlap or gap");
                endpoint_cursor += clique.endpoints_count;
                exception_cursor += clique.exceptions_count;
            }
            if (endpoint_cursor != data.clique_endpoints.size() ||
                exception_cursor != data.clique_exceptions.size())
                fail("query clique storage incomplete");
        }

        if ((!data.query_relation_order.empty() &&
             (!data.query_rank_endpoints ||
              data.query_relation_order.size() != data.oriented_relations.size())) ||
            (data.query_rc_identity &&
             (!data.query_rank_endpoints || !data.oriented_rc_order.empty() ||
              !data.query_relation_order.empty())))
            fail("query relation ordering binding");
        for (std::size_t i = 0u; i != data.oriented_relations.size(); ++i)
        {
            require_endpoint(data.relation_at(i).first_atom);
            require_endpoint(data.relation_at(i).second_atom);
            validate_relation(data, data.relation_at(i));
            if (i != 0u && !oriented_relation_semantic_less(data, data.relation_at(i - 1u),
                                                            data.relation_at(i)))
            {
                fail("oriented relations are not globally reduced/output ordered");
            }
        }
        const auto rc_count =
            data.query_rc_identity ? data.oriented_relations.size() : data.oriented_rc_order.size();
        if (rc_count != data.oriented_relations.size())
        {
            fail("oriented RC permutation count");
        }
        bool group_has_directed = false;
        bool group_has_ultrabubble = false;
        for (std::size_t i = 0u; i != rc_count; ++i)
        {
            const std::uint64_t index = data.query_rc_identity ? i : data.oriented_rc_order[i];
            if (index >= data.oriented_relations.size())
            {
                fail("oriented RC permutation index");
            }
            const auto &relation = data.relation_at(native_size(index));
            const auto group = relation_group_key(data, relation);
            if (i != 0u)
            {
                const std::uint64_t previous_index =
                    data.query_rc_identity ? i - 1u : data.oriented_rc_order[i - 1u];
                const auto previous_group =
                    relation_group_key(data, data.relation_at(native_size(previous_index)));
                if (group < previous_group)
                {
                    fail("oriented RC groups are not sorted");
                }
                if (previous_group < group)
                {
                    group_has_directed = false;
                    group_has_ultrabubble = false;
                }
            }
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (group_has_directed)
                {
                    fail("oriented RC group has multiple directed relations");
                }
                group_has_directed = true;
            }
            else
            {
                if (group_has_ultrabubble)
                {
                    fail("oriented RC group has multiple ultrabubbles");
                }
                group_has_ultrabubble = true;
            }
        }
    }

    void validate_top_view_data(const TopViewData &data)
    {
        validate_top_view_data_binding(data, false);
    }

    void validate_logical_top_view_data(const TopViewData &data)
    {
        validate_top_view_data_binding(data, true);
    }

    // Keeps only a tiny block list, never a second copy of the exceptions
    static std::vector<std::uint64_t> plan_exception_blocks(const TopViewData &data)
    {
        const std::uint64_t n = data.clique_exceptions.size();
        if (n < exception_block_size)
            return {};
        const auto blocks = n / exception_block_size + (n % exception_block_size != 0);
        std::vector<std::uint64_t> directory(native_size(blocks + 1u));
        std::uint64_t offset = multiply(blocks + 1u, 8u, "exception directory bytes");
        for (std::uint64_t block = 0; block != blocks; ++block)
        {
            const auto begin = block * exception_block_size;
            const auto end = std::min(n, begin + exception_block_size);
            std::uint32_t maximum = 0;
            for (auto i = begin; i != end; ++i)
            {
                const auto &e = data.clique_exceptions[native_size(i)];
                maximum = std::max(maximum, std::max(e.first_index, e.second_index));
            }
            const std::uint64_t code = maximum <= UINT8_MAX ? 0 : maximum <= UINT16_MAX ? 1 : 2;
            if (offset > exception_offset_mask)
                return {};
            directory[native_size(block)] = offset | (code << 62);
            offset =
                add(offset, (end - begin) * (2u * (1u << code) + 4u), "exception packed bytes");
        }
        if (offset > exception_offset_mask ||
            offset >= multiply(n, sizeof(CliqueExceptionRecord), "exception wide bytes"))
            return {};
        directory.back() = offset;
        return directory;
    }

    static void write_exception_blocks(std::ostream &out, const TopViewData &data,
                                       const std::vector<std::uint64_t> &directory)
    {
        write_vector(out, directory);
        // Write through a 64 KiB buffer, not one ostream call per item
        std::array<std::uint8_t, 65536u> buffer{};
        std::size_t used = 0;
        const auto flush = [&]()
        {
            out.write(reinterpret_cast<const char *>(buffer.data()),
                      static_cast<std::streamsize>(used));
            if (!out)
                fail("packed exception write");
            used = 0;
        };
        for (std::size_t i = 0; i != data.clique_exceptions.size(); ++i)
        {
            const auto width = std::size_t(1u) << (directory[i / exception_block_size] >> 62);
            const auto stride = 2u * width + 4u;
            if (used + stride > buffer.size())
                flush();
            const auto &e = data.clique_exceptions[i];
            auto *p = buffer.data() + used;
            std::memcpy(p, &e.first_index, width);
            std::memcpy(p + width, &e.second_index, width);
            p[2u * width] = e.topology_override;
            p[2u * width + 1u] = e.nontrivial_mask;
            std::memcpy(p + 2u * width + 2u, &e.flags, 2u);
            used += stride;
        }
        if (used)
            flush();
    }

    void write_validated_top_view(std::ostream &out, const TopViewData &data)
    {
        if (data.query_rank_endpoints)
            fail("query rank endpoints must never be persisted");
        if (data.query_atom_authority || !data.query_atom_ranks.empty() ||
            !data.query_rank_membership.empty())
            fail("query atom views must never be persisted");
        if (data.query_rc_identity || !data.query_relation_order.empty())
            fail("query relation views must never be persisted");
        if (!data.query_clique_storage_order.empty())
            fail("query clique arenas must never be persisted");
        if (data.shard_size == 0u)
            fail("logical-unbound query data must never be persisted");
        if (!data.query_small_s3.empty())
            fail("query-only S3 factors must never be persisted");
        if (data.signed_endpoints() || !data.query_clique_endpoint_signs.empty())
            fail("query-only signed endpoints must never be persisted");
        const auto exception_directory = plan_exception_blocks(data);
        const bool packed_exceptions = !exception_directory.empty();
        const auto capabilities = (data.capabilities & ~packed_exception_blocks_capability) |
                                  (packed_exceptions ? packed_exception_blocks_capability : 0u);
        TopViewPreambleDisk preamble;
        preamble.magic = magic;
        preamble.version = physical_version(capabilities);
        preamble.header_offset = sizeof(TopViewPreambleDisk);

        TopViewHeaderDisk header;
        header.magic = magic;
        header.version = preamble.version;
        header.header_bytes = sizeof(TopViewHeaderDisk);
        header.shard_index = data.shard_index;
        header.shard_offset = data.shard_offset;
        header.shard_size = data.shard_size;
        header.capabilities = capabilities;
        header.semantic_version = semantic_version;
        header.predicate_schema_version = predicate_schema_version;
        header.global_node_count = data.global_node_count;
        header.shard_node_count = data.shard_node_count;
        header.canonical_name_count = data.canonical_name_count;
        header.atom_count = count(data.atoms.size());
        header.alias_raw_count = data.logical_alias_count();
        header.pair_factor_count = count(data.pair_factors.size());
        header.clique_count = count(data.cliques.size());
        header.clique_endpoint_count = count(data.clique_endpoints.size());
        header.clique_exception_count = count(data.clique_exceptions.size());
        header.oriented_relation_count = count(data.oriented_relations.size());
        header.oriented_rc_order_count = count(data.oriented_rc_order.size());
        header.global_pair_begin = data.global_pair_begin;
        header.global_clique_begin = data.global_clique_begin;
        header.global_relation_begin = data.global_relation_begin;
        header.node_namespace_fingerprint = data.node_namespace_fingerprint;

        const std::array<std::uint64_t, top_view_array_count> counts = {
            count(data.atoms.size()),
            count(data.alias_offsets.size()),
            count(data.alias_raws.size()),
            count(data.pair_factors.size()),
            count(data.cliques.size()),
            count(data.clique_endpoints.size()),
            packed_exceptions ? exception_directory.back() : count(data.clique_exceptions.size()),
            count(data.oriented_relations.size()),
            count(data.oriented_rc_order.size())};
        std::uint64_t cursor = aligned(sizeof(TopViewHeaderDisk));
        for (std::size_t i = 0u; i != top_view_array_count; ++i)
        {
            header.arrays[i] = {cursor, counts[i]};
            cursor = aligned(
                add(cursor,
                    multiply(counts[i], element_size(static_cast<TopViewArray>(i), capabilities),
                             "array bytes"),
                    "array end"));
        }
        header.total_bytes = add(preamble.header_offset, cursor, "TOPVIEW total bytes");

        out.write(reinterpret_cast<const char *>(&preamble), sizeof(preamble));
        out.write(reinterpret_cast<const char *>(&header), sizeof(header));
        if (!out)
            fail("header write");
        write_zeroes(out, aligned(sizeof(header)) - sizeof(header));

        std::uint64_t written_from_header = aligned(sizeof(header));
        const auto write_column = [&](TopViewArray id, const auto &values)
        {
            const auto &ref = header.arrays[array_index(id)];
            if (written_from_header != ref.offset)
                fail("writer column offset");
            if (id == TopViewArray::clique_exceptions && packed_exceptions)
                write_exception_blocks(out, data, exception_directory);
            else
                write_vector(out, values);
            written_from_header =
                add(written_from_header,
                    multiply(ref.count, element_size(id, capabilities), "writer column bytes"),
                    "writer column end");
            const std::uint64_t next = aligned(written_from_header);
            write_zeroes(out, next - written_from_header);
            written_from_header = next;
        };
        write_column(TopViewArray::atoms, data.atoms);
        write_column(TopViewArray::alias_offsets, data.alias_offsets);
        write_column(TopViewArray::alias_raws, data.alias_raws);
        write_column(TopViewArray::pair_factors, data.pair_factors);
        write_column(TopViewArray::cliques, data.cliques);
        write_column(TopViewArray::clique_endpoints, data.clique_endpoints);
        write_column(TopViewArray::clique_exceptions, data.clique_exceptions);
        write_column(TopViewArray::oriented_relations, data.oriented_relations);
        write_column(TopViewArray::oriented_rc_order, data.oriented_rc_order);
        if (written_from_header != cursor)
            fail("writer total bytes");
    }

    void write_top_view(std::ostream &out, const TopViewData &data)
    {
        validate_top_view_data(data);
        write_validated_top_view(out, data);
    }

    TopViewHeaderDisk peek_header(ByteSpan section_bytes)
    {
        if (!little_endian() || section_bytes.data == nullptr ||
            section_bytes.size < sizeof(TopViewPreambleDisk))
        {
            fail("mapped preamble");
        }
        TopViewPreambleDisk preamble;
        std::memcpy(&preamble, section_bytes.data, sizeof(preamble));
        if (preamble.magic != magic ||
            (preamble.version != legacy_format_version && preamble.version != format_version) ||
            preamble.header_offset < sizeof(preamble) ||
            preamble.header_offset % section_alignment != 0u ||
            add(preamble.header_offset, sizeof(TopViewHeaderDisk), "mapped header bounds") >
                section_bytes.size)
        {
            fail("mapped preamble");
        }
        TopViewHeaderDisk header;
        std::memcpy(&header, section_bytes.data + preamble.header_offset, sizeof(header));
        if (header.magic != magic || header.version != preamble.version ||
            header.version != physical_version(header.capabilities) ||
            header.header_bytes != sizeof(TopViewHeaderDisk) ||
            header.total_bytes != section_bytes.size ||
            header.semantic_version != semantic_version ||
            header.predicate_schema_version != predicate_schema_version ||
            !supported_capabilities(header.capabilities) ||
            ((header.capabilities & implicit_singleton_aliases_capability) != 0 &&
             header.alias_raw_count != header.atom_count) ||
            header.shard_index == invalid_u64 || header.shard_size == 0u ||
            header.global_node_count == 0u || header.shard_node_count == 0u ||
            header.shard_node_count > header.global_node_count ||
            header.canonical_name_count == 0u ||
            !fingerprint_is_nonzero(header.node_namespace_fingerprint))
        {
            fail("mapped header catalogue");
        }
        return header;
    }

    TopViewHeaderDisk MappedTopView::peek_header(const void *section_bytes,
                                                 std::uint64_t section_size)
    {
        return top_view::peek_header(
            {static_cast<const std::uint8_t *>(section_bytes), section_size});
    }

    MappedTopView MappedTopView::bind(ByteSpan section_bytes, const ExpectedBindings &expected)
    {
        if (expected.required_capability_mask != required_capabilities)
        {
            fail("unsupported expected capabilities");
        }
        return bind(section_bytes.data, section_bytes.size, expected.shard_index,
                    expected.shard_offset, expected.shard_size, expected.global_node_count,
                    expected.shard_node_count, expected.canonical_name_count,
                    expected.node_namespace_fingerprint);
    }

    MappedTopView
    MappedTopView::bind(const void *section_bytes, std::uint64_t section_size,
                        std::uint64_t expected_shard_index, std::uint64_t expected_shard_offset,
                        std::uint64_t expected_shard_size, std::uint64_t expected_global_node_count,
                        std::uint64_t expected_shard_node_count,
                        std::uint64_t expected_canonical_name_count,
                        const std::array<std::uint8_t, 32> &expected_namespace_fingerprint)
    {
        if (!little_endian() || section_bytes == nullptr ||
            section_size < sizeof(TopViewPreambleDisk))
        {
            fail("mapped preamble");
        }
        (void)top_view::peek_header(
            {static_cast<const std::uint8_t *>(section_bytes), section_size});
        TopViewPreambleDisk preamble;
        std::memcpy(&preamble, section_bytes, sizeof(preamble));
        if (preamble.magic != magic ||
            (preamble.version != legacy_format_version && preamble.version != format_version) ||
            preamble.header_offset < sizeof(preamble) || preamble.header_offset % alignment != 0u ||
            add(preamble.header_offset, sizeof(TopViewHeaderDisk), "mapped header bounds") >
                section_size)
        {
            fail("mapped preamble");
        }
        MappedTopView result;
        result.section_bytes_ = static_cast<const std::uint8_t *>(section_bytes);
        result.section_size_ = section_size;
        result.header_bytes_ = result.section_bytes_ + preamble.header_offset;
        std::memcpy(&result.header_, result.header_bytes_, sizeof(result.header_));
        const auto &header = result.header_;
        if (header.magic != magic || header.version != preamble.version ||
            header.version != physical_version(header.capabilities) ||
            header.header_bytes != sizeof(TopViewHeaderDisk) ||
            header.total_bytes != section_size || header.shard_index != expected_shard_index ||
            header.shard_offset != expected_shard_offset ||
            header.shard_size != expected_shard_size ||
            header.global_node_count != expected_global_node_count ||
            header.shard_node_count != expected_shard_node_count ||
            header.canonical_name_count != expected_canonical_name_count ||
            !supported_capabilities(header.capabilities) ||
            header.semantic_version != semantic_version ||
            header.predicate_schema_version != predicate_schema_version ||
            !fingerprint_is_nonzero(expected_namespace_fingerprint) ||
            header.node_namespace_fingerprint != expected_namespace_fingerprint)
        {
            fail("mapped header binding");
        }
        const bool implicit = (header.capabilities & implicit_singleton_aliases_capability) != 0;
        const bool packed = (header.capabilities & packed_exception_blocks_capability) != 0;
        const std::array<std::uint64_t, top_view_array_count> counts = {
            header.atom_count,
            implicit ? 0u : add(header.atom_count, 1u, "alias offset count"),
            implicit ? 0u : header.alias_raw_count,
            header.pair_factor_count,
            header.clique_count,
            header.clique_endpoint_count,
            packed ? header.arrays[array_index(TopViewArray::clique_exceptions)].count
                   : header.clique_exception_count,
            header.oriented_relation_count,
            header.oriented_rc_order_count};
        std::uint64_t cursor = aligned(sizeof(TopViewHeaderDisk));
        const std::uint64_t bytes_after_header = section_size - preamble.header_offset;
        for (std::size_t i = 0u; i != top_view_array_count; ++i)
        {
            const auto &ref = header.arrays[i];
            if (ref.offset != cursor || ref.count != counts[i] || ref.offset % alignment != 0u)
            {
                fail("mapped array catalogue");
            }
            if (ref.count != 0u)
            {
                const auto address =
                    reinterpret_cast<std::uintptr_t>(result.header_bytes_ + ref.offset);
                if (address % element_alignment(static_cast<TopViewArray>(i)) != 0u)
                {
                    fail("mapped array pointer alignment");
                }
            }
            const std::uint64_t end = add(
                ref.offset,
                multiply(ref.count, element_size(static_cast<TopViewArray>(i), header.capabilities),
                         "mapped array bytes"),
                "mapped array end");
            if (end > bytes_after_header)
                fail("mapped array bounds");
            cursor = aligned(end);
        }
        if (add(preamble.header_offset, cursor, "mapped total") != section_size ||
            add(header.global_pair_begin, header.pair_factor_count, "mapped pair ordinal") <
                header.global_pair_begin ||
            add(header.global_clique_begin, header.clique_count, "mapped clique ordinal") <
                header.global_clique_begin ||
            add(header.global_relation_begin, header.oriented_relation_count,
                "mapped relation ordinal") < header.global_relation_begin)
        {
            fail("mapped totals");
        }
        if (packed)
        {
            const auto &ref = header.arrays[array_index(TopViewArray::clique_exceptions)];
            const auto n = header.clique_exception_count;
            const auto blocks = n / exception_block_size + (n % exception_block_size != 0);
            if (!n || ref.count > exception_offset_mask || blocks >= ref.count / 8u)
                fail("packed exception directory bounds");
            std::uint64_t first = 0, last = 0;
            const auto *base = result.header_bytes_ + ref.offset;
            std::memcpy(&first, base, 8u);
            std::memcpy(&last, base + blocks * 8u, 8u);
            if ((first & exception_offset_mask) != (blocks + 1u) * 8u || last != ref.count)
                fail("packed exception directory endpoints");
        }
        result.valid_ = true;
        result.validate_full();
        return result;
    }

    const TopViewHeaderDisk &MappedTopView::header() const
    {
        if (!valid_)
            throw std::runtime_error("TOPVIEW is not bound");
        return header_;
    }

#define BF_TOPVIEW_COLUMN(method, type, field)                                                     \
    MappedColumn<type> MappedTopView::method() const                                               \
    {                                                                                              \
        return column<type>(TopViewArray::field);                                                  \
    }

    BF_TOPVIEW_COLUMN(atoms, AtomRecord, atoms)
    BF_TOPVIEW_COLUMN(pair_factors, PairFactorRecord, pair_factors)
    BF_TOPVIEW_COLUMN(cliques, CliqueFactorRecord, cliques)
    BF_TOPVIEW_COLUMN(clique_endpoints, std::uint32_t, clique_endpoints)
    BF_TOPVIEW_COLUMN(oriented_relations, OrientedRelationRecord, oriented_relations)
    BF_TOPVIEW_COLUMN(oriented_rc_order, std::uint64_t, oriented_rc_order)

#undef BF_TOPVIEW_COLUMN

    MappedColumn<CliqueExceptionRecord> MappedTopView::clique_exceptions() const
    {
        if ((header().capabilities & packed_exception_blocks_capability) == 0)
            return column<CliqueExceptionRecord>(TopViewArray::clique_exceptions);
        const auto &ref = header_.arrays[array_index(TopViewArray::clique_exceptions)];
        return {nullptr, header_.clique_exception_count, header_bytes_ + ref.offset, ref.count};
    }

    MappedColumn<std::uint64_t> MappedTopView::alias_offsets() const
    {
        if ((header().capabilities & implicit_singleton_aliases_capability) != 0)
            return {nullptr, header_.atom_count + 1u, nullptr, true};
        return column<std::uint64_t>(TopViewArray::alias_offsets);
    }

    MappedColumn<std::uint64_t> MappedTopView::alias_raws() const
    {
        if ((header().capabilities & implicit_singleton_aliases_capability) != 0)
            return {nullptr, header_.alias_raw_count, atoms().data, false};
        return column<std::uint64_t>(TopViewArray::alias_raws);
    }

    PairFactorCursor MappedTopView::pair_cursor() const
    {
        return {pair_factors(), header().global_pair_begin};
    }

    CliqueFactorCursor MappedTopView::clique_cursor() const
    {
        return {cliques(), header().global_clique_begin};
    }

    OrientedRelationCursor MappedTopView::oriented_relation_cursor() const
    {
        return {oriented_relations(), header().global_relation_begin};
    }

    void MappedTopView::validate_full() const
    {
        if (!valid_)
            throw std::runtime_error("TOPVIEW is not bound");
        const auto atom_column = atoms();
        const auto offset_column = alias_offsets();
        const auto alias_column = alias_raws();
        const auto pair_column = pair_factors();
        const auto clique_column = cliques();
        const auto endpoint_column = clique_endpoints();
        const auto exception_column = clique_exceptions();
        const auto relation_column = oriented_relations();
        const auto rc_order_column = oriented_rc_order();

        const auto rank = [&](std::uint32_t atom) -> std::uint64_t
        {
            if (atom >= atom_column.size)
                fail("mapped atom reference");
            return atom_column.at(atom).canonical_name_rank;
        };
        const auto relation_output_key = [&](const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                rank(relation.first_atom), relation.first_reverse, rank(relation.second_atom),
                relation.second_reverse};
        };
        const auto relation_rc_key = [&](const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                rank(relation.second_atom), static_cast<std::uint8_t>(1u - relation.second_reverse),
                rank(relation.first_atom), static_cast<std::uint8_t>(1u - relation.first_reverse)};
        };

        if (offset_column.size != atom_column.size + 1u || offset_column.at(0u) != 0u ||
            offset_column.at(offset_column.size - 1u) != alias_column.size)
        {
            fail("mapped alias offsets");
        }
        for (std::uint64_t i = 0u; i != atom_column.size; ++i)
        {
            const auto &atom = atom_column.at(i);
            if (atom.reserved != 0u || atom.canonical_name_rank >= header_.canonical_name_count ||
                atom.representative_global_raw >= header_.global_node_count ||
                (i != 0u && atom_column.at(i - 1u).canonical_name_rank >= atom.canonical_name_rank))
            {
                fail("mapped atom order or binding");
            }
            const std::uint64_t begin = offset_column.at(i);
            const std::uint64_t end = offset_column.at(i + 1u);
            if (begin >= end || end > alias_column.size ||
                alias_column.at(begin) != atom.representative_global_raw)
            {
                fail("mapped atom alias range");
            }
            for (std::uint64_t j = begin; j != end; ++j)
            {
                const std::uint64_t raw = alias_column.at(j);
                if (raw >= header_.global_node_count ||
                    (j != begin && alias_column.at(j - 1u) >= raw))
                {
                    fail("mapped atom aliases");
                }
            }
        }

        const auto pair_key = [&](const PairFactorRecord &pair) {
            return std::pair<std::uint64_t, std::uint64_t>{rank(pair.first_atom),
                                                           rank(pair.second_atom)};
        };
        for (std::uint64_t i = 0u; i != pair_column.size; ++i)
        {
            const auto &pair = pair_column.at(i);
            if (pair.first_atom >= atom_column.size || pair.second_atom >= atom_column.size ||
                pair.first_atom >= pair.second_atom || pair.flags != 0u || pair.reserved != 0u ||
                !valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                (pair.topology_mask & (predicate_two_sep | predicate_snarl)) == 0u ||
                (i != 0u && !(pair_key(pair_column.at(i - 1u)) < pair_key(pair))))
            {
                fail("mapped pair factors are not sorted/reduced");
            }
        }

        const auto compare_cliques =
            [&](const CliqueFactorRecord &left, const CliqueFactorRecord &right)
        {
            const std::uint64_t common =
                std::min<std::uint64_t>(left.endpoints_count, right.endpoints_count);
            for (std::uint64_t j = 0u; j != common; ++j)
            {
                const auto l = rank(endpoint_column.at(left.endpoints_begin + j));
                const auto r = rank(endpoint_column.at(right.endpoints_begin + j));
                if (l < r)
                    return -1;
                if (r < l)
                    return 1;
            }
            if (left.endpoints_count < right.endpoints_count)
                return -1;
            if (right.endpoints_count < left.endpoints_count)
                return 1;
            return 0;
        };
        std::uint64_t endpoint_cursor = 0u;
        std::uint64_t exception_cursor = 0u;
        for (std::uint64_t i = 0u; i != clique_column.size; ++i)
        {
            const auto &clique = clique_column.at(i);
            if (clique.endpoints_begin != endpoint_cursor ||
                clique.exceptions_begin != exception_cursor || clique.endpoints_count < 2u ||
                clique.flags != 0u || clique.reserved != 0u ||
                !valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & (predicate_two_sep | predicate_snarl)) == 0u)
            {
                fail("mapped clique header");
            }
            endpoint_cursor =
                add(endpoint_cursor, clique.endpoints_count, "mapped clique endpoint range");
            exception_cursor =
                add(exception_cursor, clique.exceptions_count, "mapped clique exception range");
            if (endpoint_cursor > endpoint_column.size || exception_cursor > exception_column.size)
            {
                fail("mapped clique range");
            }
            for (std::uint64_t j = 0u; j != clique.endpoints_count; ++j)
            {
                const std::uint32_t atom = endpoint_column.at(clique.endpoints_begin + j);
                if (atom >= atom_column.size ||
                    (j != 0u && endpoint_column.at(clique.endpoints_begin + j - 1u) >= atom))
                {
                    fail("mapped clique endpoint order");
                }
            }
            CliqueExceptionRecord previous{};
            for (std::uint64_t j = 0u; j != clique.exceptions_count; ++j)
            {
                const auto &exception = exception_column.at(clique.exceptions_begin + j);
                const std::uint8_t effective = exception.topology_override == topology_mask_inherit
                                                   ? clique.topology_mask
                                                   : exception.topology_override;
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count || exception.flags != 0u ||
                    (effective & static_cast<std::uint8_t>(~clique.topology_mask)) != 0u ||
                    (exception.nontrivial_mask & static_cast<std::uint8_t>(~effective)) != 0u ||
                    (j != 0u && std::pair{previous.first_index, previous.second_index} >=
                                    std::pair{exception.first_index, exception.second_index}))
                {
                    fail("mapped clique exceptions");
                }
                previous = exception;
            }
            if (i != 0u && compare_cliques(clique_column.at(i - 1u), clique) >= 0)
            {
                fail("mapped cliques are not sorted/reduced");
            }
        }
        if (endpoint_cursor != endpoint_column.size || exception_cursor != exception_column.size)
        {
            fail("mapped unowned clique columns");
        }

        for (std::uint64_t i = 0u; i != relation_column.size; ++i)
        {
            const auto &relation = relation_column.at(i);
            if (relation.first_atom >= atom_column.size ||
                relation.second_atom >= atom_column.size ||
                relation.first_atom == relation.second_atom || relation.first_reverse > 1u ||
                relation.second_reverse > 1u || relation.reserved != 0u ||
                (relation.flags & ~allowed_oriented_relation_flags) != 0u ||
                !valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
            {
                fail("mapped oriented relation");
            }
            const bool ordered = (relation.flags & oriented_relation_ordered_flag) != 0u;
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (!ordered || (relation.topology_mask & predicate_superbubble) == 0u ||
                    (relation.topology_mask & predicate_ultrabubble) != 0u)
                {
                    fail("mapped directed superbubble relation");
                }
            }
            else if (relation.kind == OrientedRelationKind::signed_ultrabubble)
            {
                if (ordered || (relation.topology_mask & predicate_ultrabubble) == 0u ||
                    (relation.topology_mask & predicate_snarl) == 0u ||
                    relation_rc_key(relation) < relation_output_key(relation))
                {
                    fail("mapped signed ultrabubble relation");
                }
            }
            else
            {
                fail("mapped oriented relation kind");
            }
            if (i != 0u &&
                !(relation_output_key(relation_column.at(i - 1u)) < relation_output_key(relation)))
            {
                fail("mapped oriented relations are not output ordered");
            }
        }

        // One linear scan checks that rc_order is a permutation with one relation per reverse complement group
        if (rc_order_column.size != relation_column.size)
        {
            fail("mapped oriented RC permutation count");
        }
        using RelationKey = std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>;
        RelationKey previous_group{};
        bool have_previous_group = false;
        bool group_has_directed = false;
        bool group_has_ultrabubble = false;
        for (std::uint64_t i = 0u; i != rc_order_column.size; ++i)
        {
            const std::uint64_t index = rc_order_column.at(i);
            if (index >= relation_column.size)
            {
                fail("mapped oriented RC permutation index");
            }
            const auto &relation = relation_column.at(index);
            const RelationKey group =
                std::min(relation_output_key(relation), relation_rc_key(relation));
            if (have_previous_group && group < previous_group)
            {
                fail("mapped oriented RC groups are not sorted");
            }
            if (!have_previous_group || previous_group < group)
            {
                group_has_directed = false;
                group_has_ultrabubble = false;
            }
            if (relation.kind == OrientedRelationKind::directed_superbubble)
            {
                if (group_has_directed)
                {
                    fail("mapped oriented RC group has multiple directed relations");
                }
                group_has_directed = true;
            }
            else
            {
                if (group_has_ultrabubble)
                {
                    fail("mapped oriented RC group has multiple ultrabubbles");
                }
                group_has_ultrabubble = true;
            }
            previous_group = group;
            have_previous_group = true;
        }
    }

    namespace
    {

        template <class T> MappedColumn<T> owned_column(const std::vector<T> &values) noexcept
        {
            return {values.empty() ? nullptr : values.data(),
                    static_cast<std::uint64_t>(values.size())};
        }

    }

    TopViewRef TopViewRef::borrow(const MappedTopView &view)
    {
        if (!view.valid())
            throw std::runtime_error("TOPVIEW mmap view is not bound");
        TopViewRef result;
        result.header_ = view.header();
        result.atoms_ = view.atoms();
        result.alias_offsets_ = view.alias_offsets();
        result.alias_raws_ = view.alias_raws();
        result.pair_factors_ = view.pair_factors();
        result.cliques_ = view.cliques();
        result.clique_endpoints_ = view.clique_endpoints();
        result.clique_exceptions_ = view.clique_exceptions();
        result.oriented_relations_ = view.oriented_relations();
        result.oriented_rc_order_ = view.oriented_rc_order();
        result.valid_ = true;
        return result;
    }

    TopViewRef TopViewRef::borrow(const TopViewData &data)
    {
        return borrow_owned(data, false);
    }

    TopViewRef TopViewRef::borrow_logical(const TopViewData &data)
    {
        return borrow_owned(data, true);
    }

    TopViewRef TopViewRef::borrow_owned(const TopViewData &data, bool logical_unbound)
    {
        validate_top_view_data_binding(data, logical_unbound);
        TopViewRef result;
        result.logical_unbound_ = logical_unbound;
        result.query_rank_endpoints_ = data.query_rank_endpoints;
        result.header_.magic = magic;
        result.header_.version = physical_version(data.capabilities);
        result.header_.header_bytes = sizeof(TopViewHeaderDisk);
        result.header_.shard_index = data.shard_index;
        result.header_.shard_offset = data.shard_offset;
        result.header_.shard_size = data.shard_size;
        result.header_.capabilities = data.capabilities;
        result.header_.semantic_version = semantic_version;
        result.header_.predicate_schema_version = predicate_schema_version;
        result.header_.global_node_count = data.global_node_count;
        result.header_.shard_node_count = data.shard_node_count;
        result.header_.canonical_name_count = data.canonical_name_count;
        result.header_.atom_count = data.atom_count();
        result.header_.alias_raw_count = data.logical_alias_count();
        result.header_.pair_factor_count = data.pair_factors.size();
        result.header_.clique_count = data.cliques.size();
        result.header_.clique_endpoint_count = data.clique_endpoints.size();
        result.header_.clique_exception_count = data.clique_exceptions.size();
        result.header_.oriented_relation_count = data.oriented_relations.size();
        result.header_.oriented_rc_order_count =
            data.query_rc_identity ? data.oriented_relations.size() : data.oriented_rc_order.size();
        result.header_.global_pair_begin = data.global_pair_begin;
        result.header_.global_clique_begin = data.global_clique_begin;
        result.header_.global_relation_begin = data.global_relation_begin;
        result.header_.node_namespace_fingerprint = data.node_namespace_fingerprint;
        result.atoms_ = owned_column(data.atoms);
        if (data.query_atom_authority)
            result.atoms_ = {nullptr, data.atom_count(), data.query_atom_ranks.data(),
                             data.query_atom_authority};
        result.alias_offsets_ = owned_column(data.alias_offsets);
        result.alias_raws_ = owned_column(data.alias_raws);
        if (data.implicit_singleton_aliases())
        {
            result.alias_offsets_ = {nullptr, data.atom_count() + 1u, nullptr, true};
            result.alias_raws_ = {nullptr,
                                  data.atom_count(),
                                  data.atoms.data(),
                                  false,
                                  data.query_atom_authority ? data.query_atom_ranks.data()
                                                            : nullptr,
                                  data.query_atom_authority};
        }
        result.pair_factors_ = owned_column(data.pair_factors);
        result.cliques_ = owned_column(data.cliques);
        result.clique_endpoints_ = owned_column(data.clique_endpoints);
        result.clique_exceptions_ = owned_column(data.clique_exceptions);
        result.oriented_relations_ = owned_column(data.oriented_relations);
        if (!data.query_relation_order.empty())
            result.oriented_relations_.order = data.query_relation_order.data();
        result.oriented_rc_order_ = owned_column(data.oriented_rc_order);
        if (data.query_rc_identity)
            result.oriented_rc_order_ = {nullptr, data.oriented_relations.size(), nullptr, true};
        result.query_small_s3_ = owned_column(data.query_small_s3);
        result.clique_endpoint_signs_ = owned_column(data.query_clique_endpoint_signs);
        result.valid_ = true;
        return result;
    }

    const TopViewHeaderDisk &TopViewRef::header() const
    {
        if (!valid_)
            throw std::runtime_error("TOPVIEW reference is not bound");
        return header_;
    }

    MappedColumn<AtomRecord> TopViewRef::atoms() const
    {
        return atoms_;
    }
    MappedColumn<std::uint64_t> TopViewRef::alias_offsets() const
    {
        return alias_offsets_;
    }
    MappedColumn<std::uint64_t> TopViewRef::alias_raws() const
    {
        return alias_raws_;
    }
    MappedColumn<PairFactorRecord> TopViewRef::pair_factors() const
    {
        return pair_factors_;
    }
    MappedColumn<CliqueFactorRecord> TopViewRef::cliques() const
    {
        return cliques_;
    }
    MappedColumn<std::uint32_t> TopViewRef::clique_endpoints() const
    {
        return clique_endpoints_;
    }
    MappedColumn<CliqueExceptionRecord> TopViewRef::clique_exceptions() const
    {
        return clique_exceptions_;
    }
    MappedColumn<OrientedRelationRecord> TopViewRef::oriented_relations() const
    {
        return oriented_relations_;
    }
    MappedColumn<std::uint64_t> TopViewRef::oriented_rc_order() const
    {
        return oriented_rc_order_;
    }

    PairFactorCursor TopViewRef::pair_cursor() const
    {
        return {pair_factors(), header().global_pair_begin};
    }
    CliqueFactorCursor TopViewRef::clique_cursor() const
    {
        return {cliques(), header().global_clique_begin};
    }
    OrientedRelationCursor TopViewRef::oriented_relation_cursor() const
    {
        return {oriented_relations(), header().global_relation_begin};
    }

}

// Builds the in memory table of bubble results from the SPQR trees, one part of the index
// at a time, then merges the parts.
namespace spqr_partition_index::top_view::writer
{
    namespace
    {

        thread_local const CanonicalNameNamespaceStorage *single_pair_s3_storage_authority =
            nullptr;

        static_assert(haplobubble::TopologySnarl == predicate_snarl);
        static_assert(haplobubble::TopologySuperbubble == predicate_superbubble);
        static_assert(haplobubble::TopologyUltrabubble == predicate_ultrabubble);
        static_assert(haplobubble::TopologyTwoSep == predicate_two_sep);

        [[noreturn]] void fail(const char *message)
        {
            throw std::runtime_error(std::string("cannot build TOPVIEW: ") + message);
        }

        // With signed endpoints, a separation pair key keeps its set of side combinations in the top bits of hi
        // This byte marks a clique exception that only changes sides, until finalize_shard
        constexpr std::uint8_t side_only_exception_marker = 0x80u;

        std::uint16_t clique_header_flag(std::uint8_t signed_endpoints) noexcept
        {
            return signed_endpoints == 1u   ? clique_signed_endpoints_flag
                   : signed_endpoints == 2u ? clique_two_sep_ports_flag
                                            : std::uint16_t{0u};
        }

        haplobubble::CanonicalTwoSepKey sided_universe_key(haplobubble::CanonicalTwoSepKey key,
                                                           std::uint8_t combos)
        {
            if (combos == 0u)
                return key;
            if (key.hi > haplobubble::signed_endpoints::raw_value_mask)
                throw std::runtime_error("TOPVIEW writer: signed 2sep raw ordinal exceeds 60 bits");
            key.hi |= static_cast<std::uint64_t>(combos & 15u)
                      << haplobubble::signed_endpoints::raw_side_shift;
            return key;
        }

        std::size_t native_size(std::uint64_t value)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                fail("host address width");
            }
            return static_cast<std::size_t>(value);
        }

        std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char *message)
        {
            if (left > invalid_u64 - right)
                fail(message);
            return left + right;
        }

        bool profile_topview_finalize() noexcept
        {
            return false;
        }

        double seconds_since(std::chrono::steady_clock::time_point begin)
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        }

        std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char *message)
        {
            if (left != 0u && right > invalid_u64 / left)
                fail(message);
            return left * right;
        }

        struct SignedKey
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint8_t first_reverse = 0;
            std::uint8_t second_reverse = 0;
        };

        bool operator<(const SignedKey &left, const SignedKey &right) noexcept
        {
            return std::tie(left.first, left.first_reverse, left.second, left.second_reverse) <
                   std::tie(right.first, right.first_reverse, right.second, right.second_reverse);
        }

        bool operator==(const SignedKey &left, const SignedKey &right) noexcept
        {
            return left.first == right.first && left.second == right.second &&
                   left.first_reverse == right.first_reverse &&
                   left.second_reverse == right.second_reverse;
        }

        SignedKey reverse_complement(SignedKey value) noexcept
        {
            return {value.second, value.first, static_cast<std::uint8_t>(value.second_reverse ^ 1u),
                    static_cast<std::uint8_t>(value.first_reverse ^ 1u)};
        }

        SignedKey canonical_rc(SignedKey value) noexcept
        {
            const SignedKey reverse = reverse_complement(value);
            return reverse < value ? reverse : value;
        }

        struct RawSignedKey
        {
            std::uint64_t first = 0u;
            std::uint64_t second = 0u;
            std::uint8_t first_reverse = 0u;
            std::uint8_t second_reverse = 0u;
        };

        bool operator<(const RawSignedKey &left, const RawSignedKey &right) noexcept
        {
            return std::tie(left.first, left.first_reverse, left.second, left.second_reverse) <
                   std::tie(right.first, right.first_reverse, right.second, right.second_reverse);
        }

        bool operator==(const RawSignedKey &left, const RawSignedKey &right) noexcept
        {
            return left.first == right.first && left.second == right.second &&
                   left.first_reverse == right.first_reverse &&
                   left.second_reverse == right.second_reverse;
        }

        RawSignedKey reverse_complement(RawSignedKey value) noexcept
        {
            return {value.second, value.first, static_cast<std::uint8_t>(value.second_reverse ^ 1u),
                    static_cast<std::uint8_t>(value.first_reverse ^ 1u)};
        }

        RawSignedKey canonical_rc(RawSignedKey value) noexcept
        {
            const RawSignedKey reverse = reverse_complement(value);
            return reverse < value ? reverse : value;
        }

        constexpr std::size_t pending_ultrabubble = 0u;
        constexpr std::size_t pending_canonical_directed = 1u;
        constexpr std::size_t pending_reverse_directed = 2u;

        bool four_port_directed_production_enabled() noexcept
        {

            return std::getenv("BF_TOPVIEW_DISABLE_FOUR_PORT_DIRECTED") == nullptr &&
                   std::getenv("BF_TOPVIEW_FORCE_DIRSPQR_DIRECTED_HOOK") == nullptr;
        }

        std::uint32_t four_port_rejection_mask(
            const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event) noexcept
        {
            return static_cast<std::uint32_t>(event.origin_detail0) |
                   (static_cast<std::uint32_t>(event.origin_detail1) << 8u) |
                   (static_cast<std::uint32_t>(event.origin_detail2) << 16u);
        }

        bool four_port_predicts_directed(
            const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event) noexcept
        {
            switch (event.origin)
            {
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::whole_block:
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::trivial:
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::p_node:
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::r_expansion:
                return four_port_rejection_mask(event) == 0u;
            }
            return false;
        }

        haplobubble::spqr_topology::DirectedRawSuperbubbleKind
        four_port_directed_kind(haplobubble::spqr_topology::SignedRawUltrabubbleOrigin origin)
        {
            switch (origin)
            {
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::trivial:
                return haplobubble::spqr_topology::DirectedRawSuperbubbleKind::mini;
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::whole_block:
                return haplobubble::spqr_topology::DirectedRawSuperbubbleKind::whole_block;
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::p_node:
                return haplobubble::spqr_topology::DirectedRawSuperbubbleKind::spqr_p_node;
            case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::r_expansion:
                return haplobubble::spqr_topology::DirectedRawSuperbubbleKind::spqr_edge;
            }
            fail("unknown four-port directed origin");
        }

        std::uint8_t
        four_port_directed_kind_mask(haplobubble::spqr_topology::SignedRawUltrabubbleOrigin origin)
        {
            return static_cast<std::uint8_t>(
                1u << static_cast<unsigned>(four_port_directed_kind(origin)));
        }

        std::uint8_t pack_pending_masks(std::uint8_t topology, std::uint8_t nontrivial)
        {
            if (topology == 0u || !valid_topology_masks(topology, nontrivial) ||
                (topology & static_cast<std::uint8_t>(~known_predicates)) != 0u)
            {
                fail("invalid pending oriented relation masks");
            }
            return static_cast<std::uint8_t>(topology | (nontrivial << 4u));
        }

        std::uint8_t pending_topology(std::uint8_t packed) noexcept
        {
            return static_cast<std::uint8_t>(packed & known_predicates);
        }

        std::uint8_t pending_nontrivial(std::uint8_t packed) noexcept
        {
            return static_cast<std::uint8_t>((packed >> 4u) & known_predicates);
        }

        SignedKey pending_group_key(const PendingOrientedRelationGroup &group) noexcept
        {
            return {group.first_rank, group.second_rank, group.first_reverse, group.second_reverse};
        }

        bool pending_group_less(const PendingOrientedRelationGroup &left,
                                const PendingOrientedRelationGroup &right) noexcept
        {
            return pending_group_key(left) < pending_group_key(right);
        }

        void add_pending_relation(PendingOrientedRelationGroup &group, const SignedKey &exact_key,
                                  OrientedRelationKind kind, std::uint8_t topology,
                                  std::uint8_t nontrivial, std::uint8_t origin_mask = 0u)
        {
            const SignedKey canonical = canonical_rc(exact_key);
            if (group.first_rank == invalid_id)
            {
                group.first_rank = canonical.first;
                group.second_rank = canonical.second;
                group.first_reverse = canonical.first_reverse;
                group.second_reverse = canonical.second_reverse;
            }
            else if (!(pending_group_key(group) == canonical))
            {
                fail("mixed pending oriented relation group");
            }

            std::size_t category = pending_ultrabubble;
            if (kind == OrientedRelationKind::signed_ultrabubble)
            {
                if (!(exact_key == canonical))
                {
                    fail("pending signed ultrabubble is not RC-canonical");
                }
                group.ub_origin_mask =
                    static_cast<std::uint8_t>(group.ub_origin_mask | origin_mask);
            }
            else if (kind == OrientedRelationKind::directed_superbubble)
            {
                group.directed_kind_mask =
                    static_cast<std::uint8_t>(group.directed_kind_mask | origin_mask);
                std::uint8_t directed_origin_mask = 0u;
                if ((origin_mask &
                     static_cast<std::uint8_t>(
                         1u << static_cast<unsigned>(
                             haplobubble::spqr_topology::DirectedRawSuperbubbleKind::mini))) != 0u)
                {
                    directed_origin_mask = static_cast<std::uint8_t>(
                        directed_origin_mask |
                        (1u << static_cast<unsigned>(
                             haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::mini)));
                }
                if ((origin_mask &
                     static_cast<std::uint8_t>(
                         (1u << static_cast<unsigned>(
                              haplobubble::spqr_topology::DirectedRawSuperbubbleKind::spqr_edge)) |
                         (1u << static_cast<unsigned>(
                              haplobubble::spqr_topology::DirectedRawSuperbubbleKind::
                                  spqr_p_node)))) != 0u)
                {
                    directed_origin_mask = static_cast<std::uint8_t>(
                        directed_origin_mask |
                        (1u << static_cast<unsigned>(
                             haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::spqr)));
                }
                if ((origin_mask & static_cast<std::uint8_t>(
                                       1u << static_cast<unsigned>(
                                           haplobubble::spqr_topology::DirectedRawSuperbubbleKind::
                                               whole_block))) != 0u)
                {
                    directed_origin_mask = static_cast<std::uint8_t>(
                        directed_origin_mask |
                        (1u << static_cast<unsigned>(
                             haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::
                                 whole_block)));
                }
                group.directed_origin_mask =
                    static_cast<std::uint8_t>(group.directed_origin_mask | directed_origin_mask);
                category =
                    exact_key == canonical ? pending_canonical_directed : pending_reverse_directed;
                if (category == pending_reverse_directed &&
                    !(exact_key == reverse_complement(canonical)))
                {
                    fail("pending directed relation is outside its RC group");
                }
            }
            else
            {
                fail("unknown pending oriented relation kind");
            }
            group.packed_masks[category] = static_cast<std::uint8_t>(
                group.packed_masks[category] | pack_pending_masks(topology, nontrivial));
        }

        void merge_pending_group(PendingOrientedRelationGroup &target,
                                 const PendingOrientedRelationGroup &source)
        {
            if (!(pending_group_key(target) == pending_group_key(source)))
            {
                fail("cannot merge different pending oriented relation groups");
            }
            for (std::size_t category = 0u; category != target.packed_masks.size(); ++category)
            {
                target.packed_masks[category] = static_cast<std::uint8_t>(
                    target.packed_masks[category] | source.packed_masks[category]);
            }
            target.ub_origin_mask =
                static_cast<std::uint8_t>(target.ub_origin_mask | source.ub_origin_mask);
            target.directed_origin_mask = static_cast<std::uint8_t>(target.directed_origin_mask |
                                                                    source.directed_origin_mask);
            target.directed_kind_mask =
                static_cast<std::uint8_t>(target.directed_kind_mask | source.directed_kind_mask);
        }

        void validate_pending_group(const PendingOrientedRelationGroup &group)
        {
            const SignedKey key = pending_group_key(group);
            if (group.first_rank == invalid_id || group.second_rank == invalid_id ||
                group.first_rank == group.second_rank || group.first_reverse > 1u ||
                group.second_reverse > 1u || !(canonical_rc(key) == key))
            {
                fail("invalid pending oriented relation key");
            }
            bool populated = false;
            for (const std::uint8_t packed : group.packed_masks)
            {
                if (packed == 0u)
                    continue;
                populated = true;
                const std::uint8_t topology = pending_topology(packed);
                const std::uint8_t nontrivial = pending_nontrivial(packed);
                if (topology == 0u || !valid_topology_masks(topology, nontrivial))
                {
                    fail("invalid pending oriented relation group masks");
                }
            }
            if ((group.ub_origin_mask & 0xf0u) != 0u)
            {
                fail("invalid pending ultrabubble origin mask");
            }
            if ((group.directed_origin_mask & 0xf8u) != 0u)
            {
                fail("invalid pending directed-superbubble origin mask");
            }
            if ((group.directed_kind_mask & 0xf0u) != 0u)
            {
                fail("invalid pending directed-superbubble kind mask");
            }
            if (!populated)
                fail("empty pending oriented relation group");
        }

        struct PendingException
        {
            std::uint32_t first = 0;
            std::uint32_t second = 0;
            std::uint64_t covered = 0;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
        };

        bool exception_key_less(const PendingException &left,
                                const PendingException &right) noexcept
        {
            return std::tie(left.first, left.second) < std::tie(right.first, right.second);
        }

        // One lookup per index part. Its size follows the names this part uses, not all names
        class AtomLookup
        {
          public:
            AtomLookup(const std::vector<std::uint32_t> &used, std::uint64_t canonical_name_count)
            {
                if (used.size() >= invalid_id || canonical_name_count >= invalid_id ||
                    canonical_name_count > std::numeric_limits<std::size_t>::max() ||
                    used.size() > (std::numeric_limits<std::size_t>::max() - 1u) / 2u)
                {
                    fail("atom lookup exceeds u32 or host capacity");
                }
                bool identity = used.size() == canonical_name_count;
                std::uint32_t previous = 0u;
                bool has_previous = false;
                for (std::size_t i = 0u; i != used.size(); ++i)
                {
                    const std::uint32_t rank = used[i];
                    if (rank >= canonical_name_count || (has_previous && previous >= rank))
                    {
                        fail("atom lookup ranks are not a sorted set");
                    }
                    if (identity && rank != i)
                        identity = false;
                    previous = rank;
                    has_previous = true;
                }
                if (identity)
                {
                    mode_ = Mode::Identity;
                    identity_size_ = static_cast<std::uint32_t>(used.size());
                    return;
                }
                if (!used.empty() &&
                    canonical_name_count <= static_cast<std::uint64_t>(used.size()) * 4u)
                {
                    mode_ = Mode::Dense;
                    dense_.assign(native_size(canonical_name_count), invalid_id);
                    for (std::size_t i = 0u; i != used.size(); ++i)
                    {
                        dense_[used[i]] = static_cast<std::uint32_t>(i);
                    }
                    return;
                }
                mode_ = Mode::Hash;
                std::size_t capacity = 1u;
                while (capacity < used.size() * 2u + 1u)
                {
                    if (capacity > std::numeric_limits<std::size_t>::max() / 2u)
                        fail("atom lookup capacity overflow");
                    capacity *= 2u;
                }
                // A sparse set can still be big enough that a bitmap is smaller than a hash table
                const auto words =
                    native_size(canonical_name_count / 64u + (canonical_name_count % 64u != 0u));
                if (used.size() >= 262144u && static_cast<std::uint64_t>(words) * 12u <
                                                  static_cast<std::uint64_t>(capacity) * 8u)
                {
                    mode_ = Mode::Bitmap;
                    bitmap_domain_ = static_cast<std::uint32_t>(canonical_name_count);
                    bitmap_.assign(words, 0u);
                    bitmap_prefix_.resize(words);
                    for (const auto rank : used)
                        bitmap_[rank / 64u] |= std::uint64_t{1} << (rank % 64u);
                    std::uint32_t count = 0u;
                    for (std::size_t word = 0u; word != words; ++word)
                    {
                        bitmap_prefix_[word] = count;
                        count += static_cast<std::uint32_t>(__builtin_popcountll(bitmap_[word]));
                    }
                    if (count != used.size())
                        fail("atom bitmap population mismatch");
                    return;
                }
                keys_.assign(capacity, invalid_id);
                values_.assign(capacity, invalid_id);
                mask_ = capacity - 1u;
                for (std::size_t i = 0; i != used.size(); ++i)
                {
                    std::size_t slot = hash(used[i]) & mask_;
                    while (keys_[slot] != invalid_id)
                        slot = (slot + 1u) & mask_;
                    keys_[slot] = used[i];
                    values_[slot] = static_cast<std::uint32_t>(i);
                }
            }

            std::uint32_t at(std::uint32_t rank) const
            {
                if (mode_ == Mode::Identity)
                {
                    if (rank >= identity_size_)
                        fail("unbound atom rank");
                    return rank;
                }
                if (mode_ == Mode::Dense)
                {
                    if (rank >= dense_.size() || dense_[rank] == invalid_id)
                    {
                        fail("unbound atom rank");
                    }
                    return dense_[rank];
                }
                if (mode_ == Mode::Bitmap)
                {
                    if (rank >= bitmap_domain_)
                        fail("unbound atom rank");
                    const auto word = static_cast<std::size_t>(rank / 64u);
                    const auto bit = std::uint64_t{1} << (rank % 64u);
                    const auto bits = bitmap_[word];
                    if ((bits & bit) == 0u)
                        fail("unbound atom rank");
                    return bitmap_prefix_[word] +
                           static_cast<std::uint32_t>(__builtin_popcountll(bits & (bit - 1u)));
                }
                std::size_t slot = hash(rank) & mask_;
                for (;;)
                {
                    if (keys_[slot] == rank)
                        return values_[slot];
                    if (keys_[slot] == invalid_id)
                        fail("unbound atom rank");
                    slot = (slot + 1u) & mask_;
                }
            }

          private:
            static std::size_t hash(std::uint32_t value) noexcept
            {
                std::uint64_t x = value;
                x ^= x >> 16u;
                x *= 0x7feb352dULL;
                x ^= x >> 15u;
                x *= 0x846ca68bULL;
                x ^= x >> 16u;
                return static_cast<std::size_t>(x);
            }
            enum class Mode : std::uint8_t
            {
                Identity,
                Dense,
                Bitmap,
                Hash
            };
            Mode mode_ = Mode::Hash;
            std::uint32_t identity_size_ = 0u;
            std::vector<std::uint32_t> dense_;
            std::uint32_t bitmap_domain_ = 0u;
            std::vector<std::uint64_t> bitmap_;
            std::vector<std::uint32_t> bitmap_prefix_;
            std::vector<std::uint32_t> keys_;
            std::vector<std::uint32_t> values_;
            std::size_t mask_ = 0u;
        };

    }

    ScopedSinglePairS3Storage::ScopedSinglePairS3Storage(
        const ValidatedCanonicalNameNamespaceView &names, bool enabled)
        : previous_(single_pair_s3_storage_authority)
    {
        names.require_bound();
        if (enabled && names.canonical_name_count != names.global_node_count)
            fail("single-pair S3 storage requires injective names");
        single_pair_s3_storage_authority = enabled ? names.storage_ : nullptr;
    }

    ScopedSinglePairS3Storage::~ScopedSinglePairS3Storage()
    {
        single_pair_s3_storage_authority = previous_;
    }

    struct ShardFactBuffer::RankedPair
    {
        std::uint32_t first = 0;
        std::uint32_t second = 0;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
        // Only set with signed endpoints. combos holds snarl side combinations
        // (low 4 bits present, high 4 bits nontrivial).
        // two_sep_combos holds separation pair side combinations in the low 4 bits
        std::uint8_t combos = 0;
        std::uint8_t two_sep_combos = 0;
    };

    template <class T> struct CliqueArenaRange
    {
        T *values;
        std::size_t count;
        T *begin() const noexcept { return values; }
        T *end() const noexcept { return count == 0u ? values : values + count; }
        std::size_t size() const noexcept { return count; }
        bool operator==(CliqueArenaRange other) const noexcept
        {
            return count == other.count && std::equal(begin(), end(), other.begin());
        }
    };

    // Offsets and not pointers, because the arenas may grow. Sorting moves only these headers
    struct ShardFactBuffer::RankedClique
    {
        std::size_t endpoints_begin = 0u;
        std::size_t exceptions_begin = 0u;
        std::uint32_t endpoints_count = 0u;
        std::uint32_t exceptions_count = 0u;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
        // If set, each endpoint has one sign, stored in a second array beside the endpoints
        std::uint8_t signed_endpoints = 0;
        std::uint32_t storage_ordinal = invalid_id;

        CliqueArenaRange<std::uint32_t> endpoints(std::vector<std::uint32_t> &arena) const noexcept
        {
            return {endpoints_begin == 0u ? arena.data() : arena.data() + endpoints_begin,
                    endpoints_count};
        }
        CliqueArenaRange<CliqueExceptionRecord>
        exceptions(std::vector<CliqueExceptionRecord> &arena) const noexcept
        {
            return {exceptions_begin == 0u ? arena.data() : arena.data() + exceptions_begin,
                    exceptions_count};
        }
    };

    struct ShardFactBuffer::RankedRelation
    {
        SignedKey key{};
        OrientedRelationKind kind = OrientedRelationKind::directed_superbubble;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
        std::uint8_t origin_mask = 0u;
    };

    // Keep small S/P cliques inline and use a vector for big ones
    // Exceptions are packed inline only when every field fits
    template <class T> struct TinyCliqueCodec;
    template <> struct TinyCliqueCodec<std::uint64_t>
    {
        using Word = std::uint64_t;
        static bool fits(Word) noexcept { return true; }
        static Word encode(Word value) noexcept { return value; }
        static Word decode(Word value) noexcept { return value; }
    };
    template <> struct TinyCliqueCodec<haplobubble::spqr_topology::RawTopologyCliqueException>
    {
        using T = haplobubble::spqr_topology::RawTopologyCliqueException;
        using Word = std::uint32_t;
        static bool fits(const T &value) noexcept
        {
            return value.first_index < 256u && value.second_index < 256u &&
                   haplobubble::spqr_topology::has_zero_reserved_bytes(value);
        }
        static Word encode(const T &value) noexcept
        {
            return static_cast<Word>(value.first_index) |
                   (static_cast<Word>(value.second_index) << 8u) |
                   (static_cast<Word>(value.nontrivial_topology_mask) << 16u) |
                   (static_cast<Word>(value.topology_mask_override) << 24u);
        }
        static T decode(Word word) noexcept
        {
            T value;
            value.first_index = word & 255u;
            value.second_index = (word >> 8u) & 255u;
            value.nontrivial_topology_mask = (word >> 16u) & 255u;
            value.topology_mask_override = word >> 24u;
            return value;
        }
    };

    bool inline_raw_cliques() noexcept
    {
        static const bool enabled = []
        {
            const char *value = std::getenv("BF_DISABLE_INLINE_RAW_CLIQUES");
            return !(value && value[0] == '1');
        }();
        return enabled;
    }

    template <class T> class TinyCliqueValues
    {
        using Codec = TinyCliqueCodec<T>;
        union Payload
        {
            std::array<typename Codec::Word, 3> small;
            std::vector<T> large;
            Payload() : small{} {}
            ~Payload() {}
        } payload_;
        std::size_t mode_ = 0u; // 0..3 means inline size, and 4 means it uses the vector
        void promote(std::size_t capacity)
        {
            if (mode_ == 4u)
            {
                payload_.large.reserve(capacity);
                return;
            }
            std::vector<T> values;
            values.reserve(capacity);
            for (std::size_t i = 0; i != mode_; ++i)
                values.push_back(Codec::decode(payload_.small[i]));
            new (&payload_.large) std::vector<T>(std::move(values));
            mode_ = 4u;
        }

      public:
        using value_type = T;
        TinyCliqueValues() = default;
        TinyCliqueValues(const TinyCliqueValues &) = delete;
        TinyCliqueValues &operator=(const TinyCliqueValues &) = delete;
        TinyCliqueValues(TinyCliqueValues &&other) noexcept : mode_(other.mode_)
        {
            if (mode_ == 4u)
                new (&payload_.large) std::vector<T>(std::move(other.payload_.large));
            else
                payload_.small = other.payload_.small;
        }
        TinyCliqueValues &operator=(TinyCliqueValues &&other) noexcept
        {
            if (this != &other)
            {
                this->~TinyCliqueValues();
                new (this) TinyCliqueValues(std::move(other));
            }
            return *this;
        }
        ~TinyCliqueValues()
        {
            if (mode_ == 4u)
                payload_.large.~vector();
        }
        std::size_t size() const noexcept { return mode_ == 4u ? payload_.large.size() : mode_; }
        std::size_t heap_bytes() const noexcept
        {
            return mode_ == 4u ? payload_.large.capacity() * sizeof(T) : 0u;
        }
        bool empty() const noexcept { return size() == 0u; }
        // Keep the vector memory for reuse. Inline values only reset the size
        void clear() noexcept
        {
            if (mode_ == 4u)
                payload_.large.clear();
            else
                mode_ = 0u;
        }
        T operator[](std::size_t i) const
        {
            return mode_ == 4u ? payload_.large[i] : Codec::decode(payload_.small[i]);
        }
        void push_back(const T &value)
        {
            if (mode_ < 3u && inline_raw_cliques() && Codec::fits(value))
            {
                payload_.small[mode_++] = Codec::encode(value);
                return;
            }
            if (mode_ != 4u)
                promote(4u);
            payload_.large.push_back(value);
        }
        template <class It> void assign(It first, It last)
        {
            TinyCliqueValues replacement;
            const auto count = static_cast<std::size_t>(std::distance(first, last));
            if (count > 3u || !inline_raw_cliques())
                replacement.promote(count);
            for (; first != last; ++first)
                replacement.push_back(*first);
            *this = std::move(replacement);
        }
        class const_iterator
        {
            const TinyCliqueValues *owner_ = nullptr;
            std::ptrdiff_t index_ = 0;

          public:
            using iterator_category = std::random_access_iterator_tag;
            using value_type = T;
            using difference_type = std::ptrdiff_t;
            using reference = T;
            struct Arrow
            {
                T value;
                const T *operator->() const { return &value; }
            };
            using pointer = Arrow;
            const_iterator() = default;
            const_iterator(const TinyCliqueValues *owner, difference_type index)
                : owner_(owner), index_(index)
            {
            }
            T operator*() const { return (*owner_)[static_cast<std::size_t>(index_)]; }
            Arrow operator->() const { return {**this}; }
            T operator[](difference_type i) const { return *(*this + i); }
            const_iterator &operator++()
            {
                ++index_;
                return *this;
            }
            const_iterator operator++(int)
            {
                auto old = *this;
                ++*this;
                return old;
            }
            const_iterator &operator--()
            {
                --index_;
                return *this;
            }
            const_iterator operator--(int)
            {
                auto old = *this;
                --*this;
                return old;
            }
            const_iterator &operator+=(difference_type i)
            {
                index_ += i;
                return *this;
            }
            const_iterator &operator-=(difference_type i)
            {
                index_ -= i;
                return *this;
            }
            friend const_iterator operator+(const_iterator a, difference_type i) { return a += i; }
            friend const_iterator operator+(difference_type i, const_iterator a) { return a += i; }
            friend const_iterator operator-(const_iterator a, difference_type i) { return a -= i; }
            friend difference_type operator-(const_iterator a, const_iterator b)
            {
                return a.index_ - b.index_;
            }
            friend bool operator==(const_iterator a, const_iterator b)
            {
                return a.owner_ == b.owner_ && a.index_ == b.index_;
            }
            friend bool operator!=(const_iterator a, const_iterator b) { return !(a == b); }
            friend bool operator<(const_iterator a, const_iterator b)
            {
                return a.index_ < b.index_;
            }
            friend bool operator>(const_iterator a, const_iterator b) { return b < a; }
            friend bool operator<=(const_iterator a, const_iterator b) { return !(b < a); }
            friend bool operator>=(const_iterator a, const_iterator b) { return !(a < b); }
        };
        const_iterator begin() const { return {this, 0}; }
        const_iterator end() const { return {this, static_cast<std::ptrdiff_t>(size())}; }
    };

    struct ShardFactBuffer::RawClique
    {
        TinyCliqueValues<std::uint64_t> endpoints;
        TinyCliqueValues<haplobubble::spqr_topology::RawTopologyCliqueException> exceptions;
        std::uint8_t topology = 0;
        std::uint8_t nontrivial = 0;
        // Only set when end sides are kept. Then each endpoint is id << 1 | minus,
        // and exceptions index them
        std::uint8_t signed_endpoints = 0;
        std::uint64_t factor_id = 0;
    };

    struct RawJoinedRelationGroup
    {
        RawSignedKey key{};
        std::array<std::uint8_t, 3> packed_masks{};
        std::uint8_t ub_origin_mask = 0u;
        std::uint8_t directed_origin_mask = 0u;
        std::uint8_t directed_kind_mask = 0u;
    };
    static_assert(sizeof(RawJoinedRelationGroup) == 32u,
                  "raw joined relation group must stay compact");

    struct ShardFactBuffer::DirectedJoinState
    {
        std::vector<RawJoinedRelationGroup> groups;
        // 0 = empty, else group_index + 1
        std::vector<std::uint32_t> slots;
        std::uint64_t ub_events = 0u;
        std::uint64_t directed_events = 0u;

        static std::uint64_t mix(std::uint64_t value) noexcept
        {
            value ^= value >> 30u;
            value *= 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 27u;
            value *= 0x94d049bb133111ebULL;
            value ^= value >> 31u;
            return value;
        }

        static std::uint64_t hash_key(const RawSignedKey &key) noexcept
        {
            const std::uint64_t orientation =
                static_cast<std::uint64_t>(key.first_reverse) |
                (static_cast<std::uint64_t>(key.second_reverse) << 1u);
            return mix(key.first) ^ ((mix(key.second) << 1u) | (mix(key.second) >> 63u)) ^
                   mix(orientation + 0x9e3779b97f4a7c15ULL);
        }

        void reset(std::size_t expected)
        {
            groups.clear();
            groups.reserve(expected);
            std::size_t capacity = 16u;
            const std::size_t required =
                expected > (std::numeric_limits<std::size_t>::max() - 2u) / 3u
                    ? std::numeric_limits<std::size_t>::max()
                    : expected + expected / 2u + 2u;
            while (capacity < required)
            {
                if (capacity > std::numeric_limits<std::size_t>::max() / 2u)
                {
                    fail("directed join hash capacity overflow");
                }
                capacity *= 2u;
            }
            slots.assign(capacity, 0u);
            ub_events = 0u;
            directed_events = 0u;
        }

        void rehash(std::size_t capacity)
        {
            if (capacity < 16u || (capacity & (capacity - 1u)) != 0u)
            {
                fail("directed join hash capacity is not a power of two");
            }
            std::vector<std::uint32_t> replacement(capacity, 0u);
            const std::size_t mask = capacity - 1u;
            for (std::size_t index = 0u; index != groups.size(); ++index)
            {
                std::size_t slot = static_cast<std::size_t>(hash_key(groups[index].key)) & mask;
                while (replacement[slot] != 0u)
                {
                    slot = (slot + 1u) & mask;
                }
                replacement[slot] = static_cast<std::uint32_t>(index + 1u);
            }
            slots.swap(replacement);
        }

        RawJoinedRelationGroup &find_or_insert(const RawSignedKey &key)
        {
            if (slots.empty())
                reset(0u);
            if (groups.size() >= invalid_id - 1u)
            {
                fail("directed join relation group exceeds u32 index space");
            }
            if ((groups.size() + 1u) * 10u >= slots.size() * 7u)
            {
                if (slots.size() > std::numeric_limits<std::size_t>::max() / 2u)
                {
                    fail("directed join hash growth overflow");
                }
                rehash(slots.size() * 2u);
            }
            const std::size_t mask = slots.size() - 1u;
            std::size_t slot = static_cast<std::size_t>(hash_key(key)) & mask;
            while (true)
            {
                const std::uint32_t encoded = slots[slot];
                if (encoded == 0u)
                {
                    groups.push_back({});
                    RawJoinedRelationGroup &result = groups.back();
                    result.key = key;
                    slots[slot] = static_cast<std::uint32_t>(groups.size());
                    return result;
                }
                RawJoinedRelationGroup &existing = groups[static_cast<std::size_t>(encoded - 1u)];
                if (existing.key == key)
                    return existing;
                slot = (slot + 1u) & mask;
            }
        }

        void add(const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event)
        {
            const auto orientation = haplobubble::partition_ultrabubble_sides_to_handle_orientation(
                event.first_sign, event.second_sign);
            RawSignedKey exact{event.first_raw_ordinal, event.second_raw_ordinal,
                               static_cast<std::uint8_t>(orientation.first_reverse),
                               static_cast<std::uint8_t>(orientation.second_reverse)};
            RawJoinedRelationGroup &group = find_or_insert(canonical_rc(exact));
            group.packed_masks[pending_ultrabubble] = static_cast<std::uint8_t>(
                group.packed_masks[pending_ultrabubble] |
                pack_pending_masks(static_cast<std::uint8_t>(event.topology_mask | predicate_snarl |
                                                             predicate_ultrabubble),
                                   event.nontrivial_topology_mask));
            group.ub_origin_mask = static_cast<std::uint8_t>(
                group.ub_origin_mask | (1u << static_cast<unsigned>(event.origin)));
            ++ub_events;
        }

        void
        add_four_port_directed(const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event)
        {
            if (!four_port_predicts_directed(event))
                return;
            const auto orientation = haplobubble::partition_ultrabubble_sides_to_handle_orientation(
                event.first_sign, event.second_sign);
            const RawSignedKey exact{event.first_raw_ordinal, event.second_raw_ordinal,
                                     static_cast<std::uint8_t>(orientation.first_reverse),
                                     static_cast<std::uint8_t>(orientation.second_reverse)};
            const RawSignedKey canonical = canonical_rc(exact);
            RawJoinedRelationGroup &group = find_or_insert(canonical);
            // Use the side picked by the reverse complement rule, not the local ultrabubble direction.
            // Otherwise one relation can show up as two rows
            constexpr std::size_t category = pending_canonical_directed;
            const std::uint8_t nontrivial =
                (event.nontrivial_topology_mask & predicate_ultrabubble) != 0u
                    ? predicate_superbubble
                    : static_cast<std::uint8_t>(0u);
            group.packed_masks[category] =
                static_cast<std::uint8_t>(group.packed_masks[category] |
                                          pack_pending_masks(predicate_superbubble, nontrivial));
            const std::uint8_t kind_mask = four_port_directed_kind_mask(event.origin);
            group.directed_kind_mask =
                static_cast<std::uint8_t>(group.directed_kind_mask | kind_mask);
            std::uint8_t directed_origin_mask = 0u;
            if ((kind_mask &
                 static_cast<std::uint8_t>(
                     1u << static_cast<unsigned>(
                         haplobubble::spqr_topology::DirectedRawSuperbubbleKind::mini))) != 0u)
            {
                directed_origin_mask = static_cast<std::uint8_t>(
                    directed_origin_mask |
                    (1u << static_cast<unsigned>(
                         haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::mini)));
            }
            if ((kind_mask &
                 static_cast<std::uint8_t>(
                     (1u << static_cast<unsigned>(
                          haplobubble::spqr_topology::DirectedRawSuperbubbleKind::spqr_edge)) |
                     (1u << static_cast<unsigned>(
                          haplobubble::spqr_topology::DirectedRawSuperbubbleKind::spqr_p_node)))) !=
                0u)
            {
                directed_origin_mask = static_cast<std::uint8_t>(
                    directed_origin_mask |
                    (1u << static_cast<unsigned>(
                         haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::spqr)));
            }
            if ((kind_mask &
                 static_cast<std::uint8_t>(
                     1u << static_cast<unsigned>(
                         haplobubble::spqr_topology::DirectedRawSuperbubbleKind::whole_block))) !=
                0u)
            {
                directed_origin_mask = static_cast<std::uint8_t>(
                    directed_origin_mask |
                    (1u << static_cast<unsigned>(
                         haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::whole_block)));
            }
            group.directed_origin_mask =
                static_cast<std::uint8_t>(group.directed_origin_mask | directed_origin_mask);
            ++directed_events;
        }

        void add(const haplobubble::spqr_topology::DirectedRawSuperbubbleEvent &event)
        {
            const RawSignedKey exact{event.source_global_raw_ordinal,
                                     event.target_global_raw_ordinal,
                                     static_cast<std::uint8_t>(event.source_reverse),
                                     static_cast<std::uint8_t>(event.target_reverse)};
            const RawSignedKey canonical = canonical_rc(exact);
            RawJoinedRelationGroup &group = find_or_insert(canonical);
            const std::size_t category =
                exact == canonical ? pending_canonical_directed : pending_reverse_directed;
            if (category == pending_reverse_directed && !(exact == reverse_complement(canonical)))
            {
                fail("directed join event is outside its RC group");
            }
            group.packed_masks[category] = static_cast<std::uint8_t>(
                group.packed_masks[category] |
                pack_pending_masks(predicate_superbubble, event.nontrivial
                                                              ? predicate_superbubble
                                                              : static_cast<std::uint8_t>(0u)));
            group.directed_origin_mask = static_cast<std::uint8_t>(
                group.directed_origin_mask | (1u << static_cast<unsigned>(event.origin)));
            group.directed_kind_mask = static_cast<std::uint8_t>(
                group.directed_kind_mask | (1u << static_cast<unsigned>(event.kind)));
            ++directed_events;
        }
    };

    namespace
    {
        std::atomic<bool> force_wide_owned_alias_raws{false};
        std::atomic<bool> force_eager_dense_namespace{false};
    }

    bool owned_alias_raws_are_narrow(std::uint64_t global_node_count) noexcept
    {
        // Node ids are below N <= 0xffffffff, so they fit in 32 bits and never equal invalid_id
        return global_node_count <= std::uint64_t{invalid_id} &&
               !force_wide_owned_alias_raws.load(std::memory_order_relaxed);
    }

    bool dense_namespace_deferral_enabled(std::uint64_t global_node_count) noexcept
    {
        return global_node_count != 0u && global_node_count <= dense_decimal_names::max_nodes &&
               owned_alias_raws_are_narrow(global_node_count) &&
               !force_eager_dense_namespace.load(std::memory_order_relaxed);
    }

    bool testing::set_force_wide_owned_alias_raws(bool force) noexcept
    {
        return force_wide_owned_alias_raws.exchange(force, std::memory_order_relaxed);
    }

    bool testing::set_force_eager_dense_namespace(bool force) noexcept
    {
        return force_eager_dense_namespace.exchange(force, std::memory_order_relaxed);
    }

    CanonicalNameNamespaceStorage::CanonicalNameNamespaceStorage(
        std::uint64_t global_node_count, std::uint64_t canonical_name_count,
        std::array<std::uint8_t, 32> node_namespace_fingerprint,
        std::vector<std::uint32_t> canonical_rank_by_global_raw,
        std::vector<std::uint64_t> alias_offsets, std::vector<std::uint64_t> alias_raws)
        : global_node_count_(global_node_count), canonical_name_count_(canonical_name_count),
          node_namespace_fingerprint_(node_namespace_fingerprint),
          canonical_rank_by_global_raw_(std::move(canonical_rank_by_global_raw)),
          alias_offsets_(std::move(alias_offsets)), alias_raws_(std::move(alias_raws))
    {
        validate_full();
        rank_column_.store(
            reinterpret_cast<const std::uint8_t *>(canonical_rank_by_global_raw_.data()),
            std::memory_order_relaxed);
        // Every global node id is below N, so if N fits in 32 bits, so do the ids
        if (owned_alias_raws_are_narrow(global_node_count_))
        {
            alias_raws_u32_.assign(alias_raws_.begin(), alias_raws_.end());
            std::vector<std::uint64_t>().swap(alias_raws_);
            bind_owned_alias_raws();
        }
        // With one name per node the offsets are just 0..N, so free them.
        // The node and rank arrays stay, because they can still be in any order
        mapped_singletons_ = global_node_count_ == canonical_name_count_;
        if (mapped_singletons_)
            std::vector<std::uint64_t>().swap(alias_offsets_);
    }

    void CanonicalNameNamespaceStorage::bind_owned_alias_raws() noexcept
    {
        // The object can't move and its columns never change, so this pointer stays valid
        packed_raws_.store(alias_raws_u32_.empty()
                               ? nullptr
                               : reinterpret_cast<const std::uint8_t *>(alias_raws_u32_.data()),
                           std::memory_order_relaxed);
    }

    bool CanonicalNameNamespaceStorage::dense_deferred() const noexcept
    {
        return dense_.bound() && rank_column_.load(std::memory_order_acquire) == nullptr;
    }

    void CanonicalNameNamespaceStorage::materialize() const
    {
        if (!dense_.bound())
            return;
        std::call_once(dense_materialized_, [this] { materialize_dense_columns(); });
    }

    const std::array<std::uint8_t, 32> &
    CanonicalNameNamespaceStorage::alias_certificate_digest() const
    {
        materialize();
        return alias_certificate_;
    }

    void ValidatedCanonicalNameNamespaceView::materialize() const
    {
        require_bound();
        storage_->materialize();
    }

    CanonicalNamespaceFootprint CanonicalNameNamespaceStorage::owned_footprint() const noexcept
    {
        CanonicalNamespaceFootprint result;
        if (mapped_ranks_)
            return result;
        // Deferred vectors are written before publishing. Read them only after that
        if (dense_deferred())
        {
            result.dense_deferred = true;
            return result;
        }
        const bool narrow = !alias_raws_u32_.empty();
        result.rank_bytes =
            std::uint64_t{canonical_rank_by_global_raw_.capacity()} * sizeof(std::uint32_t);
        result.raw_bytes = narrow
                               ? std::uint64_t{alias_raws_u32_.capacity()} * sizeof(std::uint32_t)
                               : std::uint64_t{alias_raws_.capacity()} * sizeof(std::uint64_t);
        result.offset_bytes = std::uint64_t{alias_offsets_.capacity()} * sizeof(std::uint64_t);
        result.raw_width = narrow ? sizeof(std::uint32_t) : sizeof(std::uint64_t);
        return result;
    }

    namespace
    {
        struct GenericNamesHeader
        {
            std::array<char, 8> magic;
            std::uint32_t version;
            std::uint32_t flags;
            std::uint64_t nodes;
            std::uint64_t canonical;
            std::array<std::uint8_t, 32> fingerprint;
            std::uint64_t bytes;
        };
        static_assert(sizeof(GenericNamesHeader) == 72u);

        std::uint32_t unaligned_u32(const std::uint8_t *column, std::uint64_t index)
        {
            std::uint32_t value;
            std::memcpy(&value, column + index * sizeof(value), sizeof(value));
            return value;
        }
    }

    std::uint64_t CanonicalAliasSpan::at(std::uint64_t index) const
    {
        if (index >= size)
            fail("canonical alias index out of range");
        if (packed_u32)
            return unaligned_u32(packed_u32, index);
        if (data)
            return data[native_size(index)];
        if (size == 1u && single_raw != invalid_u64)
            return single_raw;
        fail("unbound canonical alias span");
    }

    CanonicalNameNamespaceStorage::CanonicalNameNamespaceStorage(
        const void *payload, std::uint64_t bytes, std::uint64_t expected_nodes,
        const std::array<std::uint8_t, 32> &expected_fingerprint)
    {
        if (!payload || bytes < sizeof(GenericNamesHeader))
            fail("truncated NAMESIDX header");
        GenericNamesHeader header;
        std::memcpy(&header, payload, sizeof(header));
        if (header.magic != canonical_names_section_type || header.version != 1u ||
            (header.flags & ~1u) || header.nodes == 0u || header.nodes > invalid_id ||
            header.nodes != expected_nodes || header.canonical == 0u ||
            header.canonical > header.nodes || header.bytes != bytes ||
            header.fingerprint != expected_fingerprint ||
            !fingerprint_is_nonzero(header.fingerprint))
            fail("invalid NAMESIDX binding");
        mapped_singletons_ = (header.flags & 1u) != 0u;
        if (mapped_singletons_ && header.canonical != header.nodes)
            fail("NAMESIDX singleton coverage");
        const auto expected_bytes = sizeof(header) + 8u * header.nodes +
                                    (mapped_singletons_ ? 0u : 4u * (header.canonical + 1u));
        if (bytes != expected_bytes)
            fail("NAMESIDX column bounds");
        global_node_count_ = header.nodes;
        canonical_name_count_ = header.canonical;
        node_namespace_fingerprint_ = header.fingerprint;
        mapped_ranks_ = static_cast<const std::uint8_t *>(payload) + sizeof(header);
        rank_column_.store(mapped_ranks_, std::memory_order_relaxed);
        packed_raws_.store(mapped_ranks_ + 4u * header.nodes, std::memory_order_relaxed);
        if (!mapped_singletons_)
        {
            mapped_offsets_ = mapped_ranks_ + 8u * header.nodes;
            if (unaligned_u32(mapped_offsets_, 0u) != 0u ||
                unaligned_u32(mapped_offsets_, header.canonical) != header.nodes)
                fail("NAMESIDX alias prefix bounds");
        }
    }

    void CanonicalNameNamespaceStorage::write_generic_index(std::ostream &out) const
    {
        if (mapped_ranks_ || global_node_count_ > invalid_id)
            fail("NAMESIDX writer requires a bounded owned namespace");
        materialize();
        const bool singleton = global_node_count_ == canonical_name_count_;
        GenericNamesHeader header{canonical_names_section_type,
                                  1u,
                                  singleton ? 1u : 0u,
                                  global_node_count_,
                                  canonical_name_count_,
                                  node_namespace_fingerprint_,
                                  sizeof(GenericNamesHeader) + 8u * global_node_count_ +
                                      (singleton ? 0u : 4u * (canonical_name_count_ + 1u))};
        out.write(reinterpret_cast<const char *>(&header), sizeof(header));
        out.write(reinterpret_cast<const char *>(canonical_rank_by_global_raw_.data()),
                  static_cast<std::streamsize>(4u * global_node_count_));
        const auto write_narrow = [&](const std::vector<std::uint64_t> &values)
        {
            std::array<std::uint32_t, 16384u> buffer{};
            for (std::size_t begin = 0u; begin < values.size();)
            {
                const auto count = std::min(buffer.size(), values.size() - begin);
                for (std::size_t i = 0u; i != count; ++i)
                {
                    if (values[begin + i] > invalid_id)
                        fail("NAMESIDX u32 overflow");
                    buffer[i] = static_cast<std::uint32_t>(values[begin + i]);
                }
                out.write(reinterpret_cast<const char *>(buffer.data()),
                          static_cast<std::streamsize>(4u * count));
                begin += count;
            }
        };
        if (!alias_raws_u32_.empty())
        {
            if (alias_raws_u32_.size() != native_size(global_node_count_))
                fail("NAMESIDX raw column bounds");
            out.write(reinterpret_cast<const char *>(alias_raws_u32_.data()),
                      static_cast<std::streamsize>(4u * global_node_count_));
        }
        else
        {
            write_narrow(alias_raws_);
        }
        if (!singleton)
            write_narrow(alias_offsets_);
        if (!out)
            fail("NAMESIDX write failed");
    }

    void CanonicalNameNamespaceStorage::validate_full() const
    {
        // Only one id column is used, and its width is picked once, not per element
        const auto validate = [&](const auto &alias_raws, auto identity_offsets)
        {
            constexpr bool identity = decltype(identity_offsets)::value;
            const auto offset = [&](std::uint64_t index) -> std::uint64_t
            {
                if constexpr (identity)
                    return index;
                else
                    return alias_offsets_[native_size(index)];
            };
            const std::uint64_t offsets_size =
                identity ? canonical_name_count_ + 1u : alias_offsets_.size();
            if (global_node_count_ == 0u || canonical_name_count_ == 0u ||
                canonical_name_count_ > invalid_id ||
                canonical_rank_by_global_raw_.size() != native_size(global_node_count_) ||
                (identity &&
                 (canonical_name_count_ != global_node_count_ || !alias_offsets_.empty())) ||
                offsets_size != native_size(canonical_name_count_) + 1u || offsets_size == 0u ||
                offset(0u) != 0u || offset(offsets_size - 1u) != alias_raws.size() ||
                alias_raws.size() != native_size(global_node_count_) ||
                !fingerprint_is_nonzero(node_namespace_fingerprint_))
            {
                fail("invalid canonical name namespace header");
            }
            std::uint64_t alias_bound = 0u;
            for (std::uint64_t rank = 0; rank != canonical_name_count_; ++rank)
            {
                const std::uint64_t begin = offset(rank);
                const std::uint64_t end = offset(rank + 1u);
                if (begin >= end || end > alias_raws.size())
                {
                    fail("empty or invalid alias span");
                }
                for (std::uint64_t i = begin; i != end; ++i)
                {
                    const std::uint64_t raw = alias_raws[native_size(i)];
                    if (raw >= global_node_count_ ||
                        canonical_rank_by_global_raw_[native_size(raw)] != rank ||
                        (i != begin && alias_raws[native_size(i - 1u)] >= raw))
                    {
                        fail("invalid canonical alias binding");
                    }
                    alias_bound = checked_add(alias_bound, 1u, "canonical alias count overflow");
                }
            }
            std::uint64_t dense_bound = 0u;
            for (std::uint64_t raw = 0; raw != global_node_count_; ++raw)
            {
                const std::uint32_t rank_value = canonical_rank_by_global_raw_[native_size(raw)];
                if (rank_value == invalid_id || rank_value >= canonical_name_count_)
                {
                    fail("raw canonical rank is outside namespace");
                }
                dense_bound = checked_add(dense_bound, 1u, "raw canonical binding count overflow");
            }
            if (alias_bound != global_node_count_ || alias_bound != dense_bound ||
                alias_bound != alias_raws.size())
            {
                fail("canonical alias certificate count mismatch");
            }
        };
        if (dense_.bound())
        {
            if (!alias_raws_.empty() || global_node_count_ > invalid_id)
                fail("invalid canonical name namespace header");
            validate(alias_raws_u32_, std::true_type{});
            return;
        }
        if (alias_raws_u32_.empty())
        {
            validate(alias_raws_, std::false_type{});
            return;
        }
        if (!alias_raws_.empty() || global_node_count_ > invalid_id)
            fail("invalid canonical name namespace header");
        validate(alias_raws_u32_, std::false_type{});
    }

    ValidatedCanonicalNameNamespaceView CanonicalNameNamespaceStorage::view() const noexcept
    {
        ValidatedCanonicalNameNamespaceView result;
        result.storage_ = this;
        result.global_node_count = global_node_count_;
        result.canonical_name_count = canonical_name_count_;
        result.node_namespace_fingerprint = node_namespace_fingerprint_;
        result.alias_offsets = alias_offsets_.data();
        result.alias_raws = alias_raws_.data();
        result.alias_raw_count = global_node_count_;
        return result;
    }

    AtomRecord CanonicalNameNamespaceStorage::query_singleton_atom(std::uint32_t rank) const
    {
        if (rank >= canonical_name_count_)
            fail("query atom canonical rank out of range");
        const auto begin = mapped_singletons_ ? std::uint64_t{rank}
                           : mapped_ranks_    ? unaligned_u32(mapped_offsets_, rank)
                                              : alias_offsets_[rank];
        const auto end = mapped_singletons_ ? std::uint64_t{rank} + 1u
                         : mapped_ranks_ ? unaligned_u32(mapped_offsets_, std::uint64_t{rank} + 1u)
                                         : alias_offsets_[std::uint64_t{rank} + 1u];
        if (begin >= end || end > global_node_count_ || end - begin != 1u)
            fail("query atom requires valid singleton alias");
        const std::uint8_t *packed = packed_raws_.load(std::memory_order_acquire);
        const auto raw = packed            ? std::uint64_t{unaligned_u32(packed, begin)}
                         : !dense_.bound() ? alias_raws_[begin]
                                           : dense_.unrank(begin);
        if (raw >= global_node_count_)
            fail("query atom raw endpoint out of range");
        const std::uint8_t *ranks = rank_column_.load(std::memory_order_acquire);
        const auto inverse = ranks ? unaligned_u32(ranks, raw) : dense_.rank(raw);
        if (inverse != rank)
            fail("query atom inverse mismatch");
        return {rank, 0u, raw};
    }

    void ValidatedCanonicalNameNamespaceView::require_bound() const
    {
        if (storage_ == nullptr || global_node_count != storage_->global_node_count_ ||
            canonical_name_count != storage_->canonical_name_count_ ||
            node_namespace_fingerprint != storage_->node_namespace_fingerprint_ ||
            alias_offsets != storage_->alias_offsets_.data() ||
            alias_raws != storage_->alias_raws_.data() ||
            alias_raw_count != storage_->global_node_count_)
        {
            fail("canonical namespace view is unbound or owner changed");
        }
    }

    std::uint64_t ValidatedCanonicalNameNamespaceView::graph_nodes() const
    {
        require_bound();
        return global_node_count;
    }

    std::uint64_t ValidatedCanonicalNameNamespaceView::canonical_names() const
    {
        require_bound();
        return canonical_name_count;
    }

    std::uint32_t ValidatedCanonicalNameNamespaceView::rank(std::uint64_t global_raw) const
    {
        require_bound();
        if (global_raw >= global_node_count)
            fail("raw endpoint is out of range");
        // Null only while dense names are not built yet and ranks come from the formula
        const std::uint8_t *ranks = storage_->rank_column_.load(std::memory_order_acquire);
        const std::uint32_t result =
            ranks ? unaligned_u32(ranks, global_raw) : storage_->dense_.rank(global_raw);
        if (result == invalid_id || result >= canonical_name_count)
        {
            fail("raw endpoint has no canonical scientific name");
        }
        return result;
    }

    CanonicalAliasSpan
    ValidatedCanonicalNameNamespaceView::aliases(std::uint32_t canonical_rank) const
    {
        require_bound();
        if (canonical_rank >= canonical_name_count)
        {
            fail("canonical alias rank is out of range");
        }
        const std::uint64_t begin = storage_->mapped_singletons_ ? canonical_rank
                                    : storage_->mapped_ranks_
                                        ? unaligned_u32(storage_->mapped_offsets_, canonical_rank)
                                        : alias_offsets[canonical_rank];
        const std::uint64_t end =
            storage_->mapped_singletons_ ? std::uint64_t{canonical_rank} + 1u
            : storage_->mapped_ranks_
                ? unaligned_u32(storage_->mapped_offsets_, std::uint64_t{canonical_rank} + 1u)
                : alias_offsets[canonical_rank + 1u];
        if (begin >= end || end > alias_raw_count)
        {
            fail("canonical alias span is invalid");
        }
        const std::uint8_t *packed = storage_->packed_raws_.load(std::memory_order_acquire);
        if (packed)
            return {nullptr, end - begin, packed + 4u * begin};
        if (!storage_->dense_.bound())
            return {alias_raws + native_size(begin), end - begin, nullptr};
        const std::uint64_t raw = storage_->dense_.unrank(begin);
        if (end - begin != 1u || raw >= global_node_count)
            fail("canonical alias span is invalid");
        return {nullptr, 1u, nullptr, raw};
    }

    ShardFactBuffer::ShardFactBuffer(const ValidatedCanonicalNameNamespaceView &names)
        : names_(names)
    {
        names_.require_bound();
        sided_ = !haplobubble::signed_endpoints::bare_facts_requested();
        minimum_c0_elision_ = bf_private_minimality::source_minimum_catalogue_elision_enabled() &&
                              names_.canonical_name_count == names_.global_node_count;
    }

    ShardFactBuffer::~ShardFactBuffer() = default;
    ShardFactBuffer::ShardFactBuffer(ShardFactBuffer &&) noexcept = default;
    ShardFactBuffer &ShardFactBuffer::operator=(ShardFactBuffer &&) noexcept = default;

    bool ShardFactBuffer::empty() const noexcept
    {
        return query_small_s3_.empty() && known_p_pairs_.empty() && universe_pairs_.empty() &&
               universe_cliques_.empty() && overlay_pairs_.empty() && overlay_cliques_.empty() &&
               ultrabubble_events_.empty() && superbubble_events_.empty() &&
               (directed_join_ == nullptr || directed_join_->groups.empty());
    }

    ShardWorkerBuffers::ShardWorkerBuffers(const ValidatedCanonicalNameNamespaceView &names,
                                           std::uint32_t workers, std::uint32_t lanes)
        : lane_count_(lanes), workers_(workers)
    {
        if (workers == 0u || lanes == 0u)
            fail("worker buffer count is zero");
        buffers_.reserve(static_cast<std::size_t>(workers) * lane_count_);
        for (std::uint32_t lane = 0u; lane != lane_count_; ++lane)
        {
            for (std::uint32_t worker = 0u; worker != workers; ++worker)
            {
                buffers_.emplace_back(names);
            }
        }
    }

    ShardFactBuffer &ShardWorkerBuffers::at(std::uint32_t worker_index)
    {
        return at_lane(worker_index, 0u);
    }

    ShardFactBuffer &ShardWorkerBuffers::at_lane(std::uint32_t worker_index, std::uint32_t lane)
    {
        if (worker_index >= workers_ || lane >= lane_count_)
        {
            fail("worker/lane index is outside its shard buffer array");
        }
        return buffers_[static_cast<std::size_t>(lane) * workers_ + worker_index];
    }

    bool ShardWorkerBuffers::fits_overlap_payload(std::uint64_t limit) const noexcept
    {
        const auto consume = [&](std::uint64_t bytes)
        {
            if (bytes > limit)
                return false;
            limit -= bytes;
            return true;
        };
        const auto vector_fits = [&](const auto &values)
        {
            using Value = typename std::decay_t<decltype(values)>::value_type;
            if (values.capacity() > limit / sizeof(Value))
                return false;
            return consume(values.capacity() * sizeof(Value));
        };
        if (!vector_fits(buffers_))
            return false;
        for (const auto &b : buffers_)
        {
            if (b.known_p_ || b.directed_join_)
                return false;
            if (!vector_fits(b.universe_pairs_) || !vector_fits(b.known_p_pairs_) ||
                !vector_fits(b.query_small_s3_) || !vector_fits(b.universe_cliques_) ||
                !vector_fits(b.overlay_pairs_) || !vector_fits(b.overlay_cliques_) ||
                !vector_fits(b.ultrabubble_events_) || !vector_fits(b.superbubble_events_) ||
                !vector_fits(b.directed_candidate_probes_))
                return false;
            for (const auto *cliques : {&b.universe_cliques_, &b.overlay_cliques_})
                for (const auto &c : *cliques)
                    if (!consume(c.endpoints.heap_bytes()) || !consume(c.exceptions.heap_bytes()))
                        return false;
        }
        return true;
    }

    bool ShardWorkerBuffers::prepare_directed_join(std::uint32_t workers)
    {
        // Group ultrabubble and superbubble events in the directed pass, to avoid sorting 3 times more data
        // The env var turns it off for tests and debugging
        if (std::getenv("BF_TOPVIEW_DISABLE_ONLINE_DIRECTED_JOIN") != nullptr)
        {
            return false;
        }

        if (buffers_.empty())
            fail("online directed join has no worker buffers");
        std::size_t total_ub = 0u;
        for (const ShardFactBuffer &worker : buffers_)
        {
            if (worker.directed_join_ != nullptr || !worker.superbubble_events_.empty())
            {
                fail("online directed join prepared after directed events");
            }
            if (worker.ultrabubble_events_.size() >
                std::numeric_limits<std::size_t>::max() - total_ub)
            {
                fail("online directed join UB count overflow");
            }
            total_ub += worker.ultrabubble_events_.size();
        }

        // Optional. Split the events across threads, each joining its own share with no shared writes
        const auto lanes = static_cast<std::uint32_t>(std::min<std::size_t>(
            {workers, buffers_.size(), std::max<std::size_t>(1u, total_ub / 65536u)}));
        if (lanes > 1u)
        {
            std::vector<std::exception_ptr> errors(lanes);
            std::vector<std::thread> pool;
            const auto reduce = [&](std::uint32_t lane)
            {
                try
                {
                    const auto begin =
                        total_ub / lanes * lane + std::min<std::size_t>(lane, total_ub % lanes);
                    const auto end = total_ub / lanes * (lane + 1u) +
                                     std::min<std::size_t>(lane + 1u, total_ub % lanes);
                    auto join = std::make_unique<ShardFactBuffer::DirectedJoinState>();
                    join->reset(end - begin);
                    const bool four_port = four_port_directed_production_enabled();
                    std::size_t offset = 0u;
                    for (const auto &source : buffers_)
                    {
                        const auto next = offset + source.ultrabubble_events_.size();
                        if (begin < next && end > offset)
                        {
                            const auto lo = std::max(begin, offset) - offset;
                            const auto hi = std::min(end, next) - offset;
                            for (auto i = lo; i < hi; ++i)
                            {
                                const auto &event = source.ultrabubble_events_[i];
                                join->add(event);
                                if (four_port)
                                    join->add_four_port_directed(event);
                            }
                        }
                        offset = next;
                        if (offset >= end)
                            break;
                    }
                    // Other threads only read the event vector, which is a separate object
                    buffers_[lane].directed_join_ = std::move(join);
                }
                catch (...)
                {
                    errors[lane] = std::current_exception();
                }
            };
            try
            {
                for (std::uint32_t lane = 1u; lane < lanes; ++lane)
                    pool.emplace_back(reduce, lane);
            }
            catch (...)
            {
                for (auto &thread : pool)
                    thread.join();
                throw;
            }
            reduce(0u);
            for (auto &thread : pool)
                thread.join();
            for (const auto &error : errors)
                if (error)
                    std::rethrow_exception(error);
            for (auto &source : buffers_)
                decltype(source.ultrabubble_events_)().swap(source.ultrabubble_events_);
            return true;
        }
        ShardFactBuffer &target = buffers_.front();
        target.directed_join_ = std::make_unique<ShardFactBuffer::DirectedJoinState>();
        target.directed_join_->reset(total_ub);
        const bool four_port_directed = four_port_directed_production_enabled();
        for (ShardFactBuffer &worker : buffers_)
        {
            for (const auto &event : worker.ultrabubble_events_)
            {
                target.directed_join_->add(event);
                if (four_port_directed)
                {
                    target.directed_join_->add_four_port_directed(event);
                }
            }
            std::vector<haplobubble::spqr_topology::SignedRawUltrabubbleEvent>().swap(
                worker.ultrabubble_events_);
        }
        return true;
    }

    std::vector<ShardFactBuffer> ShardWorkerBuffers::release() &&
    {
        return std::move(buffers_);
    }

    void ShardFactBuffer::push(const haplobubble::CanonicalTwoSepOccurrence &occurrence)
    {
        if (occurrence.key.lo >= occurrence.key.hi)
        {
            fail("invalid canonical 2sep pair");
        }
        std::uint32_t owner = invalid_id;
        if (known_p_)
        {
            if (occurrence.block != known_p_->block)
                fail("known P block binding");
            if (known_p_->slot_by_tree_node.at(occurrence.child_tree_node) != invalid_id)
                owner = occurrence.child_tree_node;
            else if (known_p_->slot_by_tree_node.at(occurrence.parent_tree_node) != invalid_id)
                owner = occurrence.parent_tree_node;
        }
        const std::uint8_t combos =
            sided_ ? static_cast<std::uint8_t>(occurrence.two_sep_combos & 15u) : 0u;
        if (sided_ && !combos && !haplobubble::signed_endpoints::query64_minimum_sides() &&
            !haplobubble::signed_endpoints::narrow_minimum_sides())
            haplobubble::signed_endpoints::counters().sideless_two_sep_facts.fetch_add(
                1u, std::memory_order_relaxed);
        if (owner != invalid_id)
        {
            auto pair = haplobubble::spqr_topology::make_raw_topology_pair(
                occurrence.key.lo, occurrence.key.hi, predicate_two_sep, predicate_two_sep);
            pair.reserved[1] = combos;
            known_p_->add(owner, pair);
        }
        else if (!minimum_c0_elision_)
            universe_pairs_.push_back(sided_universe_key(occurrence.key, combos));
        if (minimum_c0_elision_)
            ++elided_c0_pairs_;
        counts_.pair_factors = checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
    }

    void prepare_known_p_pairs_into(const spqr_view::BorrowedSpqrTree &tree,
                                    const topology_view::MappedTopologyView &topology,
                                    const topology_view::TopologyBlockRecord &block,
                                    const ValidatedCanonicalNameNamespaceView &names,
                                    std::uint64_t global_block, std::uint64_t trash_begin,
                                    unsigned preparation_workers, bool concurrent, bool compact_s3,
                                    QueryKnownPPairs &result)
    {
        result.raw_poles.clear();
        result.masks.clear();
        result.signed_combos.clear();
        result.two_sep_combos.clear();
        result.eligible_s3.clear();
        result.native_s3_ranks.clear();
        result.native_s3_parents = nullptr;
        result.block = global_block;
        result.concurrent = concurrent;
        result.slot_by_tree_node.assign(tree.tree_node_count(), invalid_id);
        preparation_workers = std::max(1u, preparation_workers);
        const auto block_nodes = topology.block_nodes();
        const auto parallel_ranges = [&](auto &&visit)
        {
            if (preparation_workers == 1u)
            {
                auto reader = tree.private_reader();
                visit(reader, 0u, 0u, tree.tree_node_count());
                return;
            }
            std::vector<std::exception_ptr> failures(preparation_workers);
            const auto task = [&](unsigned lane)
            {
                try
                {
                    auto reader = tree.private_reader();
                    const std::uint64_t n = tree.tree_node_count();
                    visit(reader, lane, n * lane / preparation_workers,
                          n * (lane + 1u) / preparation_workers);
                }
                catch (...)
                {
                    failures[lane] = std::current_exception();
                }
            };
            std::vector<std::thread> threads;
            try
            {
                for (unsigned lane = 1; lane < preparation_workers; ++lane)
                    threads.emplace_back(task, lane);
                task(0u);
            }
            catch (...)
            {
                for (auto &thread : threads)
                    thread.join();
                throw;
            }
            for (auto &thread : threads)
                thread.join();
            for (const auto &failure : failures)
                if (failure)
                    std::rethrow_exception(failure);
        };
        using LocatedPole = std::pair<std::uint32_t, haplobubble::CanonicalTwoSepKey>;
        std::vector<std::vector<LocatedPole>> located(preparation_workers > 1u ? preparation_workers
                                                                               : 0u);
        result.raw_poles.reserve(tree.tree_node_count() / 3u);
        const bool admit_s3 = compact_s3 && names.canonical_names() == names.graph_nodes();
        const bool compile_s3 = admit_s3 && tree.compact_backed() && !concurrent &&
                                preparation_workers == 1u && tree.tree_node_count() >= 100000u &&
                                names.canonical_names() < QueryKnownPPairs::uncached_s3 &&
                                tree.has_transient_parent_edges() &&
                                tree.node_parents().size() == tree.tree_node_count();
        if (compile_s3)
        {
            result.native_s3_ranks.assign(tree.tree_node_count(), invalid_id);
            result.native_s3_parents = tree.node_parents().data();
        }
        else if (admit_s3)
            result.eligible_s3.resize(tree.tree_node_count());
        const auto offsets = topology.csr_offsets();
        parallel_ranges(
            [&](auto &reader, unsigned lane, std::uint64_t begin, std::uint64_t end)
            {
                auto *output = preparation_workers > 1u ? &located[lane] : nullptr;
                if (output)
                    output->reserve((end - begin) / 3u);
                for (std::uint32_t p = begin; p < end; ++p)
                {
                    if (reader.node_type(p) != 1u)
                        continue;
                    const auto poles = reader.parallel_poles(p);
                    const auto a = poles[0], b = poles[1];
                    if (a >= block.node_end - block.node_begin ||
                        b >= block.node_end - block.node_begin)
                        fail("known P block-local poles");
                    const auto na = block_nodes.at(block.node_begin + a);
                    const auto nb = block_nodes.at(block.node_begin + b);
                    auto x = topology.global_node(na), y = topology.global_node(nb);
                    if (x == y || x >= trash_begin || y >= trash_begin ||
                        (topology.nodes().at(na).flags & topology_view::node_trash_flag) ||
                        (topology.nodes().at(nb).flags & topology_view::node_trash_flag))
                        continue;
                    if (y < x)
                        std::swap(x, y);
                    if (output)
                        output->push_back({p, {x, y}});
                    else
                    {
                        if (result.raw_poles.size() >= invalid_id)
                            fail("known P count exceeds u32");
                        result.slot_by_tree_node[p] = result.raw_poles.size();
                        result.raw_poles.push_back({x, y});
                    }
                    if (!admit_s3)
                        continue;
                    // Each leaf has one parent, so threads write different bytes
                    for (auto child : reader.children(p))
                    {
                        if (reader.node_type(child) != 0u || !reader.children(child).empty())
                            continue;
                        std::array<std::uint32_t, 7> recipe;
                        if (reader.leaf_triangle(child, recipe))
                        {
                            const auto *series = recipe.data();
                            if (series[5] != p || !((series[0] == a && series[2] == b) ||
                                                    (series[0] == b && series[2] == a)))
                                fail("known P series poles");
                            const auto node = block_nodes.at(block.node_begin + series[1]);
                            if (offsets.at(node + 1u) - offsets.at(node) == 2u)
                            {
                                if (compile_s3)
                                {
                                    if (reader.transient_parent_edge(child) != 2u ||
                                        reader.transient_parent_twin_edge(child) != series[6] ||
                                        series[6] == invalid_id ||
                                        result.native_s3_parents[child] != p)
                                        fail("compiled native S3 reciprocal binding");
                                    const auto raw_middle = topology.global_node(node);
                                    if (raw_middle >= trash_begin ||
                                        (topology.nodes().at(node).flags &
                                         topology_view::node_trash_flag))
                                        fail("compiled native S3 raw interior");
                                    result.native_s3_ranks[child] = names.rank(raw_middle);
                                }
                                else
                                    result.eligible_s3[child] = 1u;
                            }
                            continue;
                        }
                        const auto leaf = reader.skeleton(child);
                        if (leaf.node_count() != 3u || leaf.edge_count() != 3u)
                            continue;
                        unsigned real = 0u, virt = 0u;
                        for (unsigned e = 0; e < 3u; ++e)
                        {
                            if (!leaf.is_virtual(e))
                                ++real;
                            else if (leaf.twin(e).tree_node == p)
                                ++virt;
                        }
                        if (real != 2u || virt != 1u)
                            continue;
                        unsigned inner = 0u;
                        bool eligible = true;
                        for (unsigned v = 0; v < 3u; ++v)
                        {
                            const auto local = leaf.original(v);
                            if (local == a || local == b)
                                continue;
                            ++inner;
                            const auto node = block_nodes.at(block.node_begin + local);
                            eligible &= offsets.at(node + 1u) - offsets.at(node) == 2u;
                        }
                        if (eligible && inner == 1u)
                        {
                            if (compile_s3)
                                result.native_s3_ranks[child] = QueryKnownPPairs::uncached_s3;
                            else
                                result.eligible_s3[child] = 1u;
                        }
                    }
                }
            });
        for (auto &chunk : located)
        {
            for (const auto &item : chunk)
            {
                if (result.raw_poles.size() >= invalid_id)
                    fail("known P count exceeds u32");
                result.slot_by_tree_node[item.first] = result.raw_poles.size();
                result.raw_poles.push_back(item.second);
            }
            std::vector<LocatedPole>().swap(chunk);
        }
        result.masks.resize(result.raw_poles.size());
        if (!haplobubble::signed_endpoints::bare_facts_requested())
        {
            result.signed_combos.resize(result.raw_poles.size());
            result.two_sep_combos.resize(result.raw_poles.size());
        }
    }

    QueryKnownPPairs prepare_known_p_pairs(const spqr_view::BorrowedSpqrTree &tree,
                                           const topology_view::MappedTopologyView &topology,
                                           const topology_view::TopologyBlockRecord &block,
                                           const ValidatedCanonicalNameNamespaceView &names,
                                           std::uint64_t global_block, std::uint64_t trash_begin,
                                           unsigned preparation_workers, bool concurrent,
                                           bool compact_s3)
    {
        QueryKnownPPairs result;
        prepare_known_p_pairs_into(tree, topology, block, names, global_block, trash_begin,
                                   preparation_workers, concurrent, compact_s3, result);
        return result;
    }

    void QueryKnownPPairs::add(std::uint32_t owner,
                               const haplobubble::spqr_topology::RawTopologyPair &pair)
    {
        haplobubble::spqr_topology::require_valid(pair);
        const auto slot = slot_by_tree_node.at(owner);
        if (slot == invalid_id ||
            raw_poles.at(slot) != haplobubble::CanonicalTwoSepKey{pair.lo, pair.hi})
            fail("known P owner/poles disagree");
        std::uint8_t topology = pair.topology_mask, nontrivial = pair.nontrivial_topology_mask;
        if (!signed_combos.empty())
        {
            // With end sides, drop plain ultrabubble and superbubble pairs,
            // because their sided relations carry the same bits
            constexpr std::uint8_t oriented =
                predicate_snarl | predicate_superbubble | predicate_ultrabubble;
            const auto code = pair.reserved[0];
            if (haplobubble::signed_endpoints::is_pair_code(code))
            {
                if (topology != predicate_snarl)
                    fail("signed known P fact is not a snarl");
                const auto bit = haplobubble::signed_endpoints::pair_code_combo(code);
                const auto combo = static_cast<std::uint8_t>(bit | (nontrivial ? bit << 4u : 0u));
                auto &signs = signed_combos.at(slot);
                if (concurrent)
                    __atomic_fetch_or(&signs, combo, __ATOMIC_RELAXED);
                else
                    signs |= combo;
            }
            else if (topology & oriented)
            {
                haplobubble::signed_endpoints::counters().unsigned_snarl_facts.fetch_add(
                    1u, std::memory_order_relaxed);
                topology &= static_cast<std::uint8_t>(~oriented);
                nontrivial &= static_cast<std::uint8_t>(~oriented);
                if (!topology)
                    return;
            }
        }
        if (!two_sep_combos.empty() && (topology & predicate_two_sep) && pair.reserved[1])
        {
            auto &sides = two_sep_combos.at(slot);
            if (concurrent)
                __atomic_fetch_or(&sides, static_cast<std::uint8_t>(pair.reserved[1] & 15u),
                                  __ATOMIC_RELAXED);
            else
                sides |= static_cast<std::uint8_t>(pair.reserved[1] & 15u);
        }
        const auto packed = static_cast<std::uint8_t>(topology | (nontrivial << 4u));
        auto &target = masks.at(slot);
        if (concurrent)
            __atomic_fetch_or(&target, packed, __ATOMIC_RELAXED);
        else
            target |= packed;
    }

    void ShardFactBuffer::push_known_p_pair(std::uint32_t owner,
                                            const haplobubble::spqr_topology::RawTopologyPair &pair)
    {
        if (!known_p_ || known_p_->slot_by_tree_node.at(owner) == invalid_id)
        {
            push_pair(pair);
            return;
        }
        known_p_->add(owner, pair);
        counts_.pair_factors = checked_add(counts_.pair_factors, 1u, "known P logical pair count");
    }

    void ShardFactBuffer::push_known_p_clique(
        std::uint32_t owner, const haplobubble::spqr_topology::RawTopologyCliqueView &clique)
    {
        if (!known_p_ || clique.endpoint_count != 2u || clique.exception_count != 0u)
        {
            push_clique(clique);
            return;
        }
        haplobubble::spqr_topology::require_valid(clique);
        if (sided_ && !haplobubble::signed_endpoints::is_pair_code(clique.endpoint_signs))
        {
            push_clique(clique);
            return;
        }
        auto pair = haplobubble::spqr_topology::make_raw_topology_pair(
            clique.endpoints[0], clique.endpoints[1], clique.topology_mask,
            clique.nontrivial_topology_mask);
        pair.reserved[0] = sided_ ? clique.endpoint_signs : std::uint8_t{0u};
        push_known_p_pair(owner, pair);
    }

    void ShardFactBuffer::finish_known_p(const QueryKnownPPairs &table)
    {
        if (table.raw_poles.size() != table.masks.size())
            fail("known P columns");
        for (std::size_t slot = 0; slot < table.raw_poles.size(); ++slot)
        {
            const auto packed = table.masks[slot];
            constexpr auto universe_mask = predicate_two_sep | (predicate_two_sep << 4u);
            if ((packed & universe_mask) != universe_mask)
                fail("known P missing computed universe factor");
            const auto &key = table.raw_poles[slot];
            if (!minimum_c0_elision_)
                universe_pairs_.push_back(sided_universe_key(
                    key,
                    table.two_sep_combos.empty() ? std::uint8_t{0u} : table.two_sep_combos[slot]));
            if ((packed & ~universe_mask) == 0u)
                continue;
            auto first = names_.rank(key.lo), second = names_.rank(key.hi);
            if (first == second)
                continue;
            std::uint8_t combos = table.signed_combos.empty() ? 0u : table.signed_combos[slot];
            if (second < first)
            {
                std::swap(first, second);
                combos = haplobubble::signed_endpoints::transpose_combos(combos);
            }
            known_p_pairs_.push_back({first, second, static_cast<std::uint8_t>(packed & 15u),
                                      static_cast<std::uint8_t>(packed >> 4u), combos, 0u});
        }
    }

    bool ShardFactBuffer::supports_native_s3() const noexcept
    {
        return !minimum_c0_elision_ && known_p_ != nullptr &&
               (!known_p_->eligible_s3.empty() || !known_p_->native_s3_ranks.empty());
    }

    bool ShardFactBuffer::supports_compiled_s3() const noexcept
    {
        return !minimum_c0_elision_ && known_p_ && known_p_->native_s3_parents &&
               !known_p_->native_s3_ranks.empty();
    }

    bool ShardFactBuffer::try_push_compiled_s3(std::uint64_t block, std::uint32_t node,
                                               std::uint32_t parent)
    {
        if (!supports_compiled_s3() || block != known_p_->block ||
            node >= known_p_->native_s3_ranks.size() ||
            parent >= known_p_->slot_by_tree_node.size())
            return false;
        const auto middle_rank = known_p_->native_s3_ranks[node];
        if (middle_rank >= QueryKnownPPairs::uncached_s3 ||
            known_p_->native_s3_parents[node] != parent)
            return false;
        const auto slot = known_p_->slot_by_tree_node[parent];
        if (slot == invalid_id)
            return false;
        push_native_s3_rank(middle_rank, parent, slot);
        return true;
    }

    bool ShardFactBuffer::try_push_native_s3(std::uint64_t middle, std::uint64_t block,
                                             std::uint32_t node, std::uint32_t parent)
    {
        if (!supports_native_s3() || block != known_p_->block || !known_p_->s3_eligible(node) ||
            parent >= known_p_->slot_by_tree_node.size())
            return false;
        const auto slot = known_p_->slot_by_tree_node[parent];
        if (slot == invalid_id)
            return false;
        if (names_.canonical_name_count != names_.global_node_count)
            fail("native S3 dictionary requires injective names");
        const auto key = known_p_->raw_poles.at(slot);
        if (key.lo >= key.hi || middle == key.lo || middle == key.hi)
            fail("native S3 dictionary endpoints not distinct");
        push_native_s3_rank(names_.rank(middle), parent, slot);
        return true;
    }

    void ShardFactBuffer::push_native_s3_rank(std::uint32_t middle_rank, std::uint32_t parent,
                                              std::uint32_t slot)
    {
        if (names_.canonical_name_count != names_.global_node_count ||
            middle_rank >= names_.canonical_name_count)
            fail("compiled S3 canonical interior binding");
        const auto key = known_p_->raw_poles.at(slot);
        if (key.lo >= key.hi)
            fail("compiled S3 raw pole order");
        std::array<std::pair<std::uint32_t, unsigned>, 3> projected{
            {{names_.rank(key.lo), 0u}, {middle_rank, 1u}, {names_.rank(key.hi), 2u}}};
        const auto order = [&](unsigned a, unsigned b)
        {
            if (projected[b].first < projected[a].first)
                std::swap(projected[a], projected[b]);
        };
        order(0u, 1u);
        order(1u, 2u);
        order(0u, 1u);
        if (projected[0].first >= projected[1].first || projected[1].first >= projected[2].first)
            fail("native S3 dictionary canonical endpoints");
        QuerySmallS3Factor small;
        unsigned inner = 3u;
        for (unsigned i = 0u; i < 3u; ++i)
        {
            small.ranks[i] = projected[i].first;
            if (projected[i].second == 1u)
                inner = i;
        }
        if (inner == 3u)
            fail("native S3 dictionary interior");
        constexpr std::uint32_t mask = predicate_two_sep | (predicate_two_sep << 4u);
        small.masks = mask | (mask << (8u * (3u - inner)));
        // Nothing can fail after this. Count every arc, even if the P mask is set
        known_p_->add(parent, haplobubble::spqr_topology::make_raw_topology_pair(
                                  key.lo, key.hi, predicate_two_sep, predicate_two_sep));
        counts_.pair_factors = checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
        query_small_s3_.push_back(small);
        counts_.clique_factors =
            checked_add(counts_.clique_factors, 1u, "clique factor count overflow");
        counts_.clique_endpoints =
            checked_add(counts_.clique_endpoints, 3u, "clique endpoint count overflow");
        counts_.clique_exceptions =
            checked_add(counts_.clique_exceptions, 2u, "clique exception count overflow");
    }

    void ShardFactBuffer::push_clique(const haplobubble::CanonicalTwoSepCliqueView &clique)
    {
        if (clique.endpoint_count >= invalid_id || clique.full_exclusion_count >= invalid_id)
        {
            fail("canonical 2sep clique exceeds u32 index space");
        }
        constexpr std::uint8_t two_sep = predicate_two_sep;
        const haplobubble::spqr_topology::RawTopologyCliqueView checked{
            clique.endpoints,       clique.endpoint_count,      two_sep, two_sep, 0u, clique.block,
            clique.full_exclusions, clique.full_exclusion_count};
        haplobubble::spqr_topology::require_valid(checked);
        for (std::uint64_t i = 0; i != clique.full_exclusion_count; ++i)
        {
            const auto &exclusion = clique.full_exclusions[i];
            if (haplobubble::spqr_topology::effective_topology_mask(exclusion, two_sep) != 0u ||
                exclusion.nontrivial_topology_mask != 0u)
            {
                fail("canonical 2sep clique exception is not a full exclusion");
            }
        }
        if (minimum_c0_elision_)
        {
            // The minimality filter gives the 2 separation pairs here. Snarl masks stay as they are
            if (clique.endpoint_count == 2u)
            {
                if (clique.full_exclusion_count == 0u)
                {
                    ++elided_c0_pairs_;
                    counts_.pair_factors =
                        checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
                }
            }
            else
            {
                ++elided_c0_cliques_;
                elided_c0_endpoints_ =
                    checked_add(elided_c0_endpoints_, clique.endpoint_count,
                                "elided initial catalogue endpoint count overflow");
                elided_c0_exclusions_ =
                    checked_add(elided_c0_exclusions_, clique.full_exclusion_count,
                                "elided initial catalogue exclusion count overflow");
                counts_.clique_factors =
                    checked_add(counts_.clique_factors, 1u, "clique factor count overflow");
                counts_.clique_endpoints =
                    checked_add(counts_.clique_endpoints, clique.endpoint_count,
                                "clique endpoint count overflow");
                counts_.clique_exceptions =
                    checked_add(counts_.clique_exceptions, clique.full_exclusion_count,
                                "clique exception count overflow");
            }
            return;
        }
        const bool sided_clique = sided_ && clique.endpoint_ports != nullptr;
        if (sided_ && !sided_clique && !haplobubble::signed_endpoints::query64_minimum_sides() &&
            !haplobubble::signed_endpoints::narrow_minimum_sides())
            haplobubble::signed_endpoints::counters().sideless_two_sep_facts.fetch_add(
                1u, std::memory_order_relaxed);
        if (clique.endpoint_count == 2u)
        {
            if (clique.full_exclusion_count != 0u)
            {
                return;
            }
            std::uint8_t combos = sided_clique && clique.side_exclusion_count == 0u
                                      ? haplobubble::signed_endpoints::port_combos(
                                            clique.endpoint_ports[0], clique.endpoint_ports[1])
                                      : 0u;
            universe_pairs_.push_back(sided_universe_key(
                haplobubble::CanonicalTwoSepKey{clique.endpoints[0], clique.endpoints[1]}, combos));
            counts_.pair_factors =
                checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
            return;
        }
        const bool compact_single_pair = single_pair_s3_storage_authority == names_.storage_;
        if ((compact_single_pair || (known_p_ && clique.block == known_p_->block &&
                                     known_p_->s3_eligible(clique.tree_node))) &&
            clique.endpoint_count == 3u && clique.full_exclusion_count == 2u)
        {
            if (names_.canonical_name_count != names_.global_node_count)
                fail("query S3 requires injective names");
            std::array<std::pair<std::uint32_t, unsigned>, 3> projected{};
            for (unsigned i = 0; i < 3u; ++i)
                projected[i] = {names_.rank(clique.endpoints[i]), i};
            std::sort(projected.begin(), projected.end());
            QuerySmallS3Factor small;
            constexpr std::uint32_t packed = two_sep | (two_sep << 4u);
            small.masks = packed * 0x01010101u;
            std::array<unsigned, 3> local{};
            for (unsigned i = 0; i < 3u; ++i)
            {
                small.ranks[i] = projected[i].first;
                local[projected[i].second] = i;
            }
            for (unsigned i = 0; i < 2u; ++i)
            {
                auto a = local[clique.full_exclusions[i].first_index];
                auto b = local[clique.full_exclusions[i].second_index];
                if (b < a)
                    std::swap(a, b);
                const auto q = a == 0u ? b - 1u : 2u;
                small.masks &= ~(255u << (8u * (q + 1u)));
            }
            query_small_s3_.push_back(small);
        }
        else if (sided_clique)
        {
            // With signed endpoints, the top bits of each endpoint id say which sides it uses on the S cycle
            // Pairs next to a P node are stored as exceptions that only change sides
            RawClique owned;
            owned.signed_endpoints = 2u;
            two_sep_scratch_.clear();
            two_sep_scratch_.reserve(native_size(clique.endpoint_count));
            for (std::uint64_t i = 0; i != clique.endpoint_count; ++i)
            {
                if (clique.endpoints[i] > haplobubble::signed_endpoints::raw_value_mask)
                    fail("signed 2sep clique endpoint exceeds 60 bits");
                two_sep_scratch_.push_back(
                    clique.endpoints[i] |
                    (static_cast<std::uint64_t>(clique.endpoint_ports[i] & 15u)
                     << haplobubble::signed_endpoints::raw_side_shift));
            }
            owned.endpoints.assign(two_sep_scratch_.begin(), two_sep_scratch_.end());
            if (clique.side_exclusion_count == 0u)
            {
                if (clique.full_exclusion_count != 0u)
                    owned.exceptions.assign(clique.full_exclusions,
                                            clique.full_exclusions + clique.full_exclusion_count);
            }
            else
            {
                two_sep_exception_scratch_.assign(
                    clique.full_exclusions, clique.full_exclusions + clique.full_exclusion_count);
                for (std::uint64_t i = 0; i != clique.side_exclusion_count; ++i)
                {
                    auto marker = clique.side_exclusions[i];
                    marker.topology_mask_override =
                        haplobubble::spqr_topology::raw_topology_mask_inherit;
                    marker.nontrivial_topology_mask = side_only_exception_marker;
                    two_sep_exception_scratch_.push_back(marker);
                }
                std::sort(
                    two_sep_exception_scratch_.begin(), two_sep_exception_scratch_.end(),
                    [](const auto &a, const auto &b)
                    {
                        return std::tie(a.first_index, a.second_index, a.topology_mask_override) <
                               std::tie(b.first_index, b.second_index, b.topology_mask_override);
                    });
                // A real edge exclusion (override 0) wins over a side only record
                std::size_t out = 0u;
                for (const auto &e : two_sep_exception_scratch_)
                    if (!out || two_sep_exception_scratch_[out - 1u].first_index != e.first_index ||
                        two_sep_exception_scratch_[out - 1u].second_index != e.second_index)
                        two_sep_exception_scratch_[out++] = e;
                two_sep_exception_scratch_.resize(out);
                owned.exceptions.assign(two_sep_exception_scratch_.begin(),
                                        two_sep_exception_scratch_.end());
            }
            owned.topology = two_sep;
            owned.nontrivial = two_sep;
            owned.factor_id = clique.block;
            universe_cliques_.push_back(std::move(owned));
        }
        else
        {
            RawClique owned;
            owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
            if (clique.full_exclusion_count != 0u)
            {
                owned.exceptions.assign(clique.full_exclusions,
                                        clique.full_exclusions + clique.full_exclusion_count);
            }
            owned.topology = two_sep;
            owned.nontrivial = two_sep;
            owned.factor_id = clique.block;
            universe_cliques_.push_back(std::move(owned));
        }
        counts_.clique_factors =
            checked_add(counts_.clique_factors, 1u, "clique factor count overflow");
        counts_.clique_endpoints = checked_add(counts_.clique_endpoints, clique.endpoint_count,
                                               "clique endpoint count overflow");
        counts_.clique_exceptions =
            checked_add(counts_.clique_exceptions, clique.full_exclusion_count,
                        "clique exception count overflow");
    }

    void ShardFactBuffer::push_pair(const haplobubble::spqr_topology::RawTopologyPair &pair)
    {
        haplobubble::spqr_topology::require_valid(pair);
        if (sided_ && !haplobubble::signed_endpoints::is_pair_code(pair.reserved[0]))
        {
            // With signed endpoints, the snarl, ultrabubble and superbubble bits move to the oriented relations
            constexpr std::uint8_t oriented =
                predicate_snarl | predicate_superbubble | predicate_ultrabubble;
            auto copy = pair;
            copy.topology_mask &= static_cast<std::uint8_t>(~oriented);
            copy.nontrivial_topology_mask &= static_cast<std::uint8_t>(~oriented);
            counts_.pair_factors =
                checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
            if (pair.topology_mask & oriented)
                haplobubble::signed_endpoints::counters().unsigned_snarl_facts.fetch_add(
                    1u, std::memory_order_relaxed);
            if (copy.topology_mask)
                overlay_pairs_.push_back(copy);
            return;
        }
        if (sided_ && pair.topology_mask != predicate_snarl)
            fail("signed raw pair is not a snarl");
        overlay_pairs_.push_back(pair);
        counts_.pair_factors = checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
    }

    void
    ShardFactBuffer::push_clique(const haplobubble::spqr_topology::RawTopologyCliqueView &clique)
    {
        haplobubble::spqr_topology::require_valid(clique);
        if (clique.endpoint_count >= invalid_id || clique.exception_count >= invalid_id)
        {
            fail("raw topology clique exceeds u32 index space");
        }
        const bool signed_raws =
            sided_ &&
            clique.endpoint_signs == haplobubble::signed_endpoints::signed_raw_clique_flag;
        if (sided_ && !signed_raws &&
            !(clique.endpoint_count == 2u &&
              haplobubble::signed_endpoints::is_pair_code(clique.endpoint_signs)))
            fail("unsigned snarl clique in a signed-endpoint query");
        if (clique.endpoint_count == 2u)
        {
            std::uint8_t topology = clique.topology_mask;
            std::uint8_t nontrivial = clique.nontrivial_topology_mask;
            if (clique.exception_count != 0u)
            {
                const auto &exception = clique.exceptions[0];
                topology = haplobubble::spqr_topology::effective_topology_mask(
                    exception, clique.topology_mask);
                nontrivial = exception.nontrivial_topology_mask;
            }
            std::uint64_t first = clique.endpoints[0], second = clique.endpoints[1];
            std::uint8_t code = sided_ ? clique.endpoint_signs : std::uint8_t{0u};
            if (signed_raws)
            {
                // Two signed sides. The two sides of the same node are not a pair
                code = haplobubble::signed_endpoints::pair_code((first & 1u) != 0u,
                                                                (second & 1u) != 0u);
                first >>= 1u;
                second >>= 1u;
                if (first == second)
                {
                    haplobubble::signed_endpoints::counters().same_raw_pairs.fetch_add(
                        1u, std::memory_order_relaxed);
                    return;
                }
            }
            if (topology != 0u)
            {
                auto pair = haplobubble::spqr_topology::make_raw_topology_pair(
                    first, second, topology, nontrivial);
                pair.reserved[0] = code;
                overlay_pairs_.push_back(pair);
                counts_.pair_factors =
                    checked_add(counts_.pair_factors, 1u, "pair factor count overflow");
            }
            return;
        }
        RawClique owned;
        owned.signed_endpoints = signed_raws ? 1u : 0u;
        owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
        if (clique.exception_count != 0u)
        {
            owned.exceptions.assign(clique.exceptions, clique.exceptions + clique.exception_count);
        }
        owned.topology = clique.topology_mask;
        owned.nontrivial = clique.nontrivial_topology_mask;
        owned.factor_id = clique.factor_id;
        overlay_cliques_.push_back(std::move(owned));
        counts_.clique_factors =
            checked_add(counts_.clique_factors, 1u, "clique factor count overflow");
        counts_.clique_endpoints = checked_add(counts_.clique_endpoints, clique.endpoint_count,
                                               "clique endpoint count overflow");
        counts_.clique_exceptions = checked_add(counts_.clique_exceptions, clique.exception_count,
                                                "clique exception count overflow");
    }

    void ShardFactBuffer::push(const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event)
    {
        if (directed_join_ != nullptr)
        {
            fail("signed ultrabubble arrived after online directed join preparation");
        }
        if (event.first_raw_ordinal == event.second_raw_ordinal || event.first_sign > 1u ||
            event.second_sign > 1u ||
            !haplobubble::spqr_topology::valid_topology_masks(event.topology_mask,
                                                              event.nontrivial_topology_mask) ||
            (event.topology_mask & predicate_ultrabubble) == 0u ||
            (event.topology_mask & predicate_snarl) == 0u ||
            event.origin > haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::r_expansion)
        {
            fail("invalid signed ultrabubble event");
        }
        ultrabubble_events_.push_back(event);
        counts_.signed_ultrabubble_events = checked_add(counts_.signed_ultrabubble_events, 1u,
                                                        "signed ultrabubble event count overflow");
    }

    void ShardFactBuffer::push(const haplobubble::spqr_topology::DirectedRawSuperbubbleEvent &event)
    {
        if (event.source_global_raw_ordinal == event.target_global_raw_ordinal ||
            event.origin > haplobubble::spqr_topology::DirectedRawSuperbubbleOrigin::whole_block ||
            event.kind > haplobubble::spqr_topology::DirectedRawSuperbubbleKind::whole_block)
        {
            fail("invalid directed superbubble event");
        }
        if (directed_join_ != nullptr)
        {
            directed_join_->add(event);
        }
        else
        {
            superbubble_events_.push_back(event);
        }
        counts_.directed_superbubble_events = checked_add(
            counts_.directed_superbubble_events, 1u, "directed superbubble event count overflow");
    }

    void ShardFactBuffer::push_probe(const DirectedCandidateProbeFact &fact)
    {
        if ((fact.flags & ~(directed_probe_source_reverse | directed_probe_target_reverse)) != 0u ||
            fact.reserved != 0u ||
            fact.kind > static_cast<std::uint8_t>(
                            haplobubble::spqr_topology::DirectedSpqrCandidateProbeKind::p_node))
        {
            fail("invalid directed candidate probe fact");
        }
        directed_candidate_probes_.push_back(fact);
    }

    TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &names,
                               const ShardBinding &binding,
                               std::vector<ShardFactBuffer> &&worker_buffers, std::uint32_t workers)
    {
        names.require_bound();
        // The final step may scan in rank order, so build the tables now
        names.storage_->materialize();
        if (binding.shard_index == invalid_u64 || binding.shard_node_count == 0u ||
            binding.shard_node_count > names.global_node_count || binding.global_pair_begin != 0u ||
            binding.global_clique_begin != 0u || binding.global_relation_begin != 0u)
        {
            fail("invalid logical shard binding");
        }

        using RawClique = ShardFactBuffer::RawClique;
        std::vector<haplobubble::CanonicalTwoSepKey> universe_pairs;
        std::vector<RawClique> universe_cliques;
        std::vector<QuerySmallS3Factor> query_small_s3;
        std::vector<haplobubble::spqr_topology::RawTopologyPair> overlay_pairs;
        std::vector<RawClique> overlay_cliques;
        std::vector<haplobubble::spqr_topology::SignedRawUltrabubbleEvent> ub_events;
        std::vector<haplobubble::spqr_topology::DirectedRawSuperbubbleEvent> sb_events;
        std::vector<DirectedCandidateProbeFact> directed_probe_facts;
        std::vector<std::unique_ptr<ShardFactBuffer::DirectedJoinState>> directed_joins;
        std::vector<ShardFactBuffer::RankedPair> pairs;
        std::vector<ShardFactBuffer::RankedClique> cliques;
        std::vector<std::uint32_t> ranked_clique_endpoints;
        std::vector<CliqueExceptionRecord> ranked_clique_exceptions;
        std::vector<ShardFactBuffer::RankedRelation> relations;
        const bool profile_finalize = profile_topview_finalize();
        const bool shadow_four_port_relations = false;
        const bool shadow_four_port_details = false;
        const bool shadow_four_port_predict = false;
        const bool shadow_four_port_detail_hist = false;
        const bool shadow_four_port_probe = false;
        const auto finalize_begin = profile_finalize ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
        auto log_finalize =
            [&](const char *phase, std::uint64_t extra_a = 0u, std::uint64_t extra_b = 0u)
        {
            if (!profile_finalize)
                return;
            const auto elapsed = seconds_since(finalize_begin);
            std::cerr << "[topview-finalize] shard=" << binding.shard_index << " phase=" << phase
                      << " seconds=" << elapsed << " universe_pairs=" << universe_pairs.size()
                      << " universe_cliques=" << universe_cliques.size()
                      << " overlay_pairs=" << overlay_pairs.size()
                      << " overlay_cliques=" << overlay_cliques.size()
                      << " ub_events=" << ub_events.size() << " sb_events=" << sb_events.size()
                      << " directed_probes=" << directed_probe_facts.size()
                      << " pairs=" << pairs.size() << " cliques=" << cliques.size()
                      << " relations=" << relations.size() << " extra_a=" << extra_a
                      << " extra_b=" << extra_b << '\n';
        };
        std::size_t universe_pair_total = 0u;
        std::size_t universe_clique_total = 0u;
        std::size_t overlay_pair_total = 0u;
        std::size_t overlay_clique_total = 0u;
        std::size_t ub_event_total = 0u;
        std::size_t sb_event_total = 0u;
        std::size_t directed_probe_total = 0u;
        const auto reserve_add = [](std::size_t &total, std::size_t value)
        {
            if (value > std::numeric_limits<std::size_t>::max() - total)
            {
                fail("TOPVIEW worker-buffer merge size overflow");
            }
            total += value;
        };
        for (const ShardFactBuffer &worker : worker_buffers)
        {
            reserve_add(universe_pair_total, worker.universe_pairs_.size());
            reserve_add(universe_clique_total, worker.universe_cliques_.size());
            reserve_add(overlay_pair_total, worker.overlay_pairs_.size());
            reserve_add(overlay_clique_total, worker.overlay_cliques_.size());
            reserve_add(ub_event_total, worker.ultrabubble_events_.size());
            reserve_add(sb_event_total, worker.superbubble_events_.size());
            reserve_add(directed_probe_total, worker.directed_candidate_probes_.size());
        }
        // With one producer, take its vector without a copy. With several, reserve the full size
        const auto reserve_merge = [&](auto &target, std::size_t total, auto member)
        {
            std::size_t contributors = 0u;
            for (const auto &worker : worker_buffers)
                contributors += !(worker.*member).empty();
            if (contributors > 1u)
                target.reserve(total);
        };
        reserve_merge(universe_pairs, universe_pair_total, &ShardFactBuffer::universe_pairs_);
        reserve_merge(universe_cliques, universe_clique_total, &ShardFactBuffer::universe_cliques_);
        reserve_merge(overlay_pairs, overlay_pair_total, &ShardFactBuffer::overlay_pairs_);
        reserve_merge(overlay_cliques, overlay_clique_total, &ShardFactBuffer::overlay_cliques_);
        reserve_merge(ub_events, ub_event_total, &ShardFactBuffer::ultrabubble_events_);
        reserve_merge(sb_events, sb_event_total, &ShardFactBuffer::superbubble_events_);
        reserve_merge(directed_probe_facts, directed_probe_total,
                      &ShardFactBuffer::directed_candidate_probes_);

        const auto append = [](auto &target, auto &source)
        {
            if (source.empty())
                return;
            if (target.capacity() == 0u)
                target.swap(source);
            else
            {
                target.insert(target.end(), std::make_move_iterator(source.begin()),
                              std::make_move_iterator(source.end()));
                // clear() alone would keep the memory (maybe several GiB) during the final sort
                std::decay_t<decltype(source)>().swap(source);
            }
        };
        static_assert(sizeof(ShardFactBuffer::RankedPair) == 12u, "ranked pairs stay 12 bytes");
        const bool signed_mode = worker_buffers.empty()
                                     ? !haplobubble::signed_endpoints::bare_facts_requested()
                                     : worker_buffers.front().sided_;
        std::vector<std::uint8_t> ranked_clique_signs;
        for (ShardFactBuffer &worker : worker_buffers)
        {
            if (worker.sided_ != signed_mode)
                fail("mixed sided and bare shard buffers");
            if (worker.known_p_ != nullptr)
                fail("known P query table still borrowed at finalization");
            worker.names_.require_bound();
            if (worker.names_.storage_ != names.storage_ ||
                worker.names_.node_namespace_fingerprint != names.node_namespace_fingerprint ||
                worker.names_.canonical_name_count != names.canonical_name_count)
            {
                fail("mixed canonical namespaces");
            }
#ifdef BF_PRIVATE_DIAGNOSTIC_SEAMS
            if (worker.minimum_c0_elision_ && std::getenv("BF_DIAGNOSTIC_QUERY_NAMESPACE"))
                std::cerr << "[diagnostic-memory] source_minimum_c0_elision=1 pairs="
                          << worker.elided_c0_pairs_ << " cliques=" << worker.elided_c0_cliques_
                          << " endpoints=" << worker.elided_c0_endpoints_
                          << " exclusions=" << worker.elided_c0_exclusions_ << '\n';
#endif
            append(universe_pairs, worker.universe_pairs_);
            append(universe_cliques, worker.universe_cliques_);
            append(overlay_pairs, worker.overlay_pairs_);
            append(overlay_cliques, worker.overlay_cliques_);
            append(ub_events, worker.ultrabubble_events_);
            append(sb_events, worker.superbubble_events_);
            append(directed_probe_facts, worker.directed_candidate_probes_);
            append(pairs, worker.known_p_pairs_);
            append(query_small_s3, worker.query_small_s3_);
            if (worker.directed_join_ != nullptr)
            {
                directed_joins.push_back(std::move(worker.directed_join_));
            }
        }
        if (!directed_joins.empty() && (!ub_events.empty() || !sb_events.empty()))
        {
            fail("mixed online and materialized directed relation paths");
        }
        log_finalize("buffers_merged", worker_buffers.size());
        // With signed endpoints, unpack the side data of each clique into one array. factor_id holds the offset into it
        std::vector<std::uint8_t> universe_ports;
        if (signed_mode)
        {
            std::vector<std::uint64_t> decoded;
            for (auto &clique : universe_cliques)
            {
                if (clique.signed_endpoints != 2u)
                    continue;
                decoded.clear();
                const auto offset = universe_ports.size();
                for (std::uint64_t value : clique.endpoints)
                {
                    universe_ports.push_back(static_cast<std::uint8_t>(
                        value >> haplobubble::signed_endpoints::raw_side_shift));
                    decoded.push_back(value & haplobubble::signed_endpoints::raw_value_mask);
                }
                clique.endpoints.assign(decoded.begin(), decoded.end());
                clique.factor_id = offset;
            }
        }
        // If no extra clique touches the inside of a small S node (3 edges), only its two poles can overlap
        // So keep that S node small and write its pole pair as one clique. Masks are ORed later
        std::vector<haplobubble::CanonicalTwoSepKey> small_s3_overlay_poles;
        // Extra cliques that reach inside a small S node take the general path below.
        // This is skipped with signed endpoints, because those extra cliques never touch the separation pairs
        if (!signed_mode && !query_small_s3.empty() && !overlay_cliques.empty())
        {
            const auto probes =
                checked_add(query_small_s3.size(),
                            checked_add(query_small_s3.size(), query_small_s3.size(),
                                        "small S3 membership probe count overflow"),
                            "small S3 membership probe count overflow");
            // A tiny index part should not clear a graph sized bitmap for a few lookups
            bool sparse_touched = probes <= names.global_node_count / 64u;
            std::uint64_t touched_occurrences = 0u;
            if (sparse_touched)
                for (const auto &c : overlay_cliques)
                {
                    touched_occurrences = checked_add(touched_occurrences, c.endpoints.size(),
                                                      "small S3 overlay endpoint count overflow");
                    unsigned lookup_bits = 1u;
                    for (auto n = touched_occurrences; n > 1u; n >>= 1u)
                        ++lookup_bits;
                    const auto membership_work = checked_add(touched_occurrences, probes,
                                                             "small S3 membership work overflow");
                    if (membership_work > names.global_node_count / (64u * lookup_bits))
                    {
                        sparse_touched = false;
                        break;
                    }
                }
            std::vector<std::uint8_t> touched;
            std::vector<std::uint64_t> touched_raws;
            if (sparse_touched)
            {
                touched_raws.reserve(native_size(touched_occurrences));
                for (const auto &c : overlay_cliques)
                    for (auto raw : c.endpoints)
                    {
                        if (c.signed_endpoints)
                            raw >>= 1u;
                        if (raw >= names.global_node_count)
                            throw std::out_of_range("small S3 overlay endpoint outside namespace");
                        touched_raws.push_back(raw);
                    }
                std::sort(touched_raws.begin(), touched_raws.end());
                touched_raws.erase(std::unique(touched_raws.begin(), touched_raws.end()),
                                   touched_raws.end());
            }
            else
            {
                touched.resize(native_size(names.global_node_count), 0u);
                for (const auto &c : overlay_cliques)
                    for (auto raw : c.endpoints)
                        touched.at(c.signed_endpoints ? raw >> 1u : raw) = 1u;
            }
            const auto is_touched = [&](std::uint64_t raw)
            {
                if (!sparse_touched)
                    return touched.at(raw) != 0u;
                if (raw >= names.global_node_count)
                    throw std::out_of_range("small S3 probe endpoint outside namespace");
                return std::binary_search(touched_raws.begin(), touched_raws.end(), raw);
            };
            std::size_t out = 0;
            for (const auto &small : query_small_s3)
            {
                unsigned q = 0;
                while (q < 3u && small.mask(q + 1u) == 0u)
                    ++q;
                if (q == 3u || small.exception_count() != 2u)
                    fail("query S3 must retain precisely the P poles");
                unsigned touched_count = 0u;
                for (auto rank : small.ranks)
                    touched_count += is_touched(names.aliases(rank).at(0u));
                if (touched_count < 2u)
                {
                    query_small_s3[out++] = small;
                    continue;
                }
                const unsigned first = q == 2u ? 1u : 0u;
                const unsigned second = q == 0u ? 1u : 2u;
                const unsigned interior = 3u - first - second;
                if (!is_touched(names.aliases(small.ranks[interior]).at(0u)))
                {
                    auto a = names.aliases(small.ranks[first]).at(0u);
                    auto b = names.aliases(small.ranks[second]).at(0u);
                    if (b < a)
                        std::swap(a, b);
                    small_s3_overlay_poles.push_back({a, b});
                    query_small_s3[out++] = small;
                    continue;
                }
                std::array<std::pair<std::uint64_t, unsigned>, 3> raw{};
                for (unsigned i = 0; i < 3u; ++i)
                    raw[i] = {names.aliases(small.ranks[i]).at(0u), i};
                std::sort(raw.begin(), raw.end());
                std::array<unsigned, 3> inverse{};
                RawClique c;
                for (unsigned i = 0; i < 3u; ++i)
                {
                    c.endpoints.push_back(raw[i].first);
                    inverse[raw[i].second] = i;
                }
                c.topology = small.mask(0) & 15u;
                c.nontrivial = small.mask(0) >> 4u;
                std::array<haplobubble::spqr_topology::RawTopologyCliqueException, 2> ex{};
                unsigned ex_count = 0;
                for (unsigned e = 0; e < 3u; ++e)
                    if (small.mask(e + 1u) != small.mask(0))
                    {
                        auto a = inverse[e == 2u ? 1u : 0u], b = inverse[e == 0u ? 1u : 2u];
                        if (b < a)
                            std::swap(a, b);
                        ex.at(ex_count++) = {a, b, 0u, {}, 0u};
                    }
                std::sort(ex.begin(), ex.end(),
                          [](auto a, auto b) {
                              return std::tie(a.first_index, a.second_index) <
                                     std::tie(b.first_index, b.second_index);
                          });
                c.exceptions.assign(ex.begin(), ex.end());
                universe_cliques.push_back(std::move(c));
            }
            query_small_s3.resize(out);
        }
        std::sort(query_small_s3.begin(), query_small_s3.end(),
                  [](const auto &a, const auto &b) { return a.ranks < b.ranks; });
        log_finalize("query_s3_admitted", query_small_s3.size());
        // With end sides, each key keeps its side combinations in the top bits of hi.
        // Sort, OR the combinations per key, then move them to their own column
        std::vector<std::uint8_t> universe_pair_combos;
        {
            constexpr auto raw = haplobubble::signed_endpoints::raw_value_mask;
            std::sort(universe_pairs.begin(), universe_pairs.end(),
                      [](const haplobubble::CanonicalTwoSepKey &a,
                         const haplobubble::CanonicalTwoSepKey &b)
                      { return a.lo < b.lo || (a.lo == b.lo && (a.hi & raw) < (b.hi & raw)); });
            std::size_t out = 0u;
            for (const auto &key : universe_pairs)
            {
                if (out && universe_pairs[out - 1u].lo == key.lo &&
                    (universe_pairs[out - 1u].hi & raw) == (key.hi & raw))
                    universe_pairs[out - 1u].hi |= key.hi & ~raw;
                else
                    universe_pairs[out++] = key;
            }
            universe_pairs.resize(out);
            if (signed_mode)
            {
                universe_pair_combos.resize(out);
                for (std::size_t i = 0; i != out; ++i)
                {
                    universe_pair_combos[i] = static_cast<std::uint8_t>(
                        universe_pairs[i].hi >> haplobubble::signed_endpoints::raw_side_shift);
                    universe_pairs[i].hi &= raw;
                }
            }
        }
        log_finalize("universe_pairs_sorted_unique");
        std::sort(small_s3_overlay_poles.begin(), small_s3_overlay_poles.end());
        small_s3_overlay_poles.erase(
            std::unique(small_s3_overlay_poles.begin(), small_s3_overlay_poles.end()),
            small_s3_overlay_poles.end());
        for (const auto &poles : small_s3_overlay_poles)
        {
            if (!std::binary_search(universe_pairs.begin(), universe_pairs.end(), poles))
                fail("compact S3 overlay poles missing from raw universe");
        }
        if (universe_pairs.size() >= invalid_id || universe_cliques.size() >= invalid_id)
        {
            fail("raw 2sep factor catalogue exceeds u32 index space");
        }

        struct RawMaskMatch
        {
            bool endpoints = false;
            std::uint8_t topology = 0;
            std::uint8_t nontrivial = 0;
        };
        const auto raw_clique_match =
            [](const RawClique &clique, std::uint64_t first, std::uint64_t second)
        {
            RawMaskMatch result;
            const auto first_it =
                std::lower_bound(clique.endpoints.begin(), clique.endpoints.end(), first);
            const auto second_it =
                std::lower_bound(clique.endpoints.begin(), clique.endpoints.end(), second);
            if (first_it == clique.endpoints.end() || *first_it != first ||
                second_it == clique.endpoints.end() || *second_it != second)
            {
                return result;
            }
            std::uint64_t first_index = first_it - clique.endpoints.begin();
            std::uint64_t second_index = second_it - clique.endpoints.begin();
            if (second_index < first_index)
                std::swap(first_index, second_index);
            result.endpoints = true;
            result.topology = clique.topology;
            result.nontrivial = clique.nontrivial;
            const auto found = std::lower_bound(
                clique.exceptions.begin(), clique.exceptions.end(),
                std::pair{first_index, second_index}, [](const auto &value, const auto &key)
                { return std::pair{value.first_index, value.second_index} < key; });
            if (found != clique.exceptions.end() && found->first_index == first_index &&
                found->second_index == second_index)
            {
                result.topology =
                    haplobubble::spqr_topology::effective_topology_mask(*found, clique.topology);
                result.nontrivial = found->nontrivial_topology_mask;
            }
            return result;
        };

        // Node ids are dense in [0, N), so a CSR is much smaller than a hash map here
        struct DenseIncidenceIndex
        {
            // Small index parts keep only the sorted node ids they use, not the whole graph
            std::vector<std::uint64_t> keys;
            std::vector<std::uint64_t> offsets;
            // Use 32 bit offsets when the total incidence count fits
            std::vector<std::uint32_t> compact_offsets;
            std::vector<std::uint32_t> incidences;
            std::uint64_t nonempty = 0u;

            std::pair<const std::uint32_t *, const std::uint32_t *> range(std::uint64_t raw) const
            {
                if (incidences.empty())
                    return {nullptr, nullptr};
                if (!keys.empty())
                {
                    const auto it = std::lower_bound(keys.begin(), keys.end(), raw);
                    if (it == keys.end() || *it != raw)
                        return {nullptr, nullptr};
                    raw = static_cast<std::uint64_t>(it - keys.begin());
                }
                const auto slot = static_cast<std::size_t>(raw);
                std::uint64_t begin, end;
                if (!compact_offsets.empty())
                {
                    if (raw + 1u >= compact_offsets.size())
                        return {nullptr, nullptr};
                    begin = compact_offsets[slot];
                    end = compact_offsets[slot + 1u];
                }
                else
                {
                    if (raw + 1u >= offsets.size())
                        return {nullptr, nullptr};
                    begin = offsets[slot];
                    end = offsets[slot + 1u];
                }
                const std::uint32_t *base = incidences.data();
                return {base + static_cast<std::size_t>(begin),
                        base + static_cast<std::size_t>(end)};
            }
        };
        const std::size_t raw_count = native_size(names.global_node_count);
        const auto build_dense_incidence = [&](std::uint64_t count, const auto &visit)
        {
            DenseIncidenceIndex result;
            if (count == 0u)
                return result;
            if (count <= raw_count / 32u)
            {
                std::vector<std::pair<std::uint64_t, std::uint32_t>> entries;
                entries.reserve(native_size(count));
                visit(
                    [&](std::uint64_t raw, std::uint32_t index)
                    {
                        if (raw >= names.global_node_count)
                            fail("incidence raw ordinal is outside namespace");
                        entries.emplace_back(raw, index);
                    });
                // Sorting by (global id, index) gives the same order as the dense builder
                std::sort(entries.begin(), entries.end());
                result.incidences.reserve(entries.size());
                for (const auto &entry : entries)
                {
                    if (result.keys.empty() || result.keys.back() != entry.first)
                    {
                        result.keys.push_back(entry.first);
                        result.offsets.push_back(result.incidences.size());
                    }
                    result.incidences.push_back(entry.second);
                }
                result.offsets.push_back(result.incidences.size());
                result.nonempty = result.keys.size();
                return result;
            }
            const auto fill_dense = [&](auto &offsets)
            {
                using Offset = typename std::decay_t<decltype(offsets)>::value_type;
                offsets.assign(raw_count + 1u, 0u);
                std::uint64_t total = 0u;
                visit(
                    [&](std::uint64_t raw, std::uint32_t)
                    {
                        if (raw >= names.global_node_count)
                            fail("incidence raw ordinal is outside namespace");
                        auto &row_count = offsets[static_cast<std::size_t>(raw + 1u)];
                        if (row_count == 0u)
                            ++result.nonempty;
                        if (row_count == std::numeric_limits<Offset>::max() || total == count)
                            fail("dense incidence count overflow");
                        ++row_count;
                        ++total;
                    });
                if (total != count)
                    fail("dense incidence count mismatch");
                for (std::size_t i = 1u; i != offsets.size(); ++i)
                {
                    const auto prefix =
                        checked_add(offsets[i], offsets[i - 1u], "dense incidence prefix overflow");
                    if (prefix > std::numeric_limits<Offset>::max())
                        fail("dense incidence offset overflow");
                    offsets[i] = static_cast<Offset>(prefix);
                }
                result.incidences.resize(native_size(total));
                // Move each row start forward in place, so no second N sized array is needed
                visit(
                    [&](std::uint64_t raw, std::uint32_t index)
                    {
                        const auto slot = static_cast<std::size_t>(raw);
                        const std::uint64_t position = offsets[slot]++;
                        if (position >= total)
                            fail("dense incidence cursor overflow");
                        result.incidences[native_size(position)] = index;
                    });
                // The starts are now row ends. Shift them right to get the CSR offsets back
                for (std::size_t i = raw_count; i != 0u; --i)
                    offsets[i] = offsets[i - 1u];
                offsets[0] = 0u;
            };
            if (count <= std::numeric_limits<std::uint32_t>::max())
                fill_dense(result.compact_offsets);
            else
                fill_dense(result.offsets);
            return result;
        };
        // Extra cliques with end sides skip the separation pair set.
        // They are written whole, with sides
        std::size_t unsigned_overlay_cliques = 0u;
        for (const auto &clique : overlay_cliques)
            unsigned_overlay_cliques += clique.signed_endpoints == 0u;
        const bool need_clique_incidence =
            !overlay_pairs.empty() || unsigned_overlay_cliques != 0u ||
            (shadow_four_port_probe && !directed_probe_facts.empty());
        std::uint64_t clique_incidence_count = 0u;
        if (need_clique_incidence)
            for (const auto &clique : universe_cliques)
                clique_incidence_count =
                    checked_add(clique_incidence_count, clique.endpoints.size(),
                                "clique incidence count overflow");
        DenseIncidenceIndex clique_incidence = build_dense_incidence(
            clique_incidence_count,
            [&](const auto &add)
            {
                for (std::uint32_t index = 0; index != universe_cliques.size(); ++index)
                    for (std::uint64_t raw : universe_cliques[index].endpoints)
                        add(raw, index);
            });
        DenseIncidenceIndex pair_incidence = build_dense_incidence(
            unsigned_overlay_cliques == 0u ? 0u : 2ull * universe_pairs.size(),
            [&](const auto &add)
            {
                for (std::uint32_t index = 0; index != universe_pairs.size(); ++index)
                {
                    add(universe_pairs[index].lo, index);
                    add(universe_pairs[index].hi, index);
                }
            });
        log_finalize("incidence_maps_built", clique_incidence.nonempty, pair_incidence.nonempty);
        const auto raw_pair_in_universe = [&](std::uint64_t first, std::uint64_t second)
        {
            if (second < first)
                std::swap(first, second);
            if (std::binary_search(universe_pairs.begin(), universe_pairs.end(),
                                   haplobubble::CanonicalTwoSepKey{first, second}))
            {
                return true;
            }
            const auto incidence = clique_incidence.range(first);
            for (const std::uint32_t *it = incidence.first; it != incidence.second; ++it)
            {
                const RawMaskMatch match = raw_clique_match(universe_cliques[*it], first, second);
                if (match.endpoints && match.topology != 0u)
                    return true;
            }
            return false;
        };

        // With signed endpoints, gets a pair's separation side combinations from its key and its cliques
        const auto universe_two_sep_combos = [&](std::uint64_t first, std::uint64_t second)
        {
            if (second < first)
                std::swap(first, second);
            std::uint8_t combos = 0u;
            const auto key = haplobubble::CanonicalTwoSepKey{first, second};
            const auto found = std::lower_bound(universe_pairs.begin(), universe_pairs.end(), key);
            if (found != universe_pairs.end() && *found == key && !universe_pair_combos.empty())
                combos |=
                    universe_pair_combos[static_cast<std::size_t>(found - universe_pairs.begin())];
            const auto incidence = clique_incidence.range(first);
            for (const std::uint32_t *it = incidence.first; it != incidence.second; ++it)
            {
                const RawClique &clique = universe_cliques[*it];
                if (clique.signed_endpoints != 2u)
                    continue;
                const auto a =
                    std::lower_bound(clique.endpoints.begin(), clique.endpoints.end(), first);
                const auto b =
                    std::lower_bound(clique.endpoints.begin(), clique.endpoints.end(), second);
                if (a == clique.endpoints.end() || *a != first || b == clique.endpoints.end() ||
                    *b != second)
                    continue;
                const auto i = static_cast<std::uint64_t>(a - clique.endpoints.begin());
                const auto j = static_cast<std::uint64_t>(b - clique.endpoints.begin());
                bool keep = true;
                for (const auto &exception : clique.exceptions)
                    if (exception.first_index == i && exception.second_index == j)
                    {
                        keep = false;
                        break;
                    }
                if (keep)
                    combos |= haplobubble::signed_endpoints::port_combos(
                        universe_ports.at(native_size(clique.factor_id + i)),
                        universe_ports.at(native_size(clique.factor_id + j)));
            }
            return combos;
        };

        // Reserve now, because on big graphs a growing vector would hold two multi GB copies
        if (overlay_pairs.size() > std::numeric_limits<std::size_t>::max() - universe_pairs.size())
        {
            fail("projected pair reserve overflow");
        }
        if (pairs.size() >
            std::numeric_limits<std::size_t>::max() - universe_pairs.size() - overlay_pairs.size())
            fail("known P projected pair reserve overflow");
        const auto projection_items = checked_add(
            checked_add(universe_pairs.size(), overlay_pairs.size(), "projection size overflow"),
            checked_add(universe_cliques.size(), overlay_cliques.size(),
                        "projection size overflow"),
            "projection size overflow");
        const std::uint32_t projection_lanes = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::max(1u, workers), std::max<std::uint64_t>(1u, projection_items / 65536u)));
        if (projection_lanes == 1u)
            pairs.reserve(pairs.size() + universe_pairs.size() + overlay_pairs.size());
        if (overlay_cliques.size() >
            std::numeric_limits<std::size_t>::max() - universe_cliques.size())
        {
            fail("projected clique reserve overflow");
        }
        if (projection_lanes == 1u)
            cliques.reserve(universe_cliques.size() + overlay_cliques.size());
        std::uint64_t ranked_endpoint_reserve = 0u;
        std::uint64_t ranked_exception_reserve = 0u;
        for (const RawClique &clique : universe_cliques)
        {
            ranked_endpoint_reserve = checked_add(ranked_endpoint_reserve, clique.endpoints.size(),
                                                  "projected clique endpoint reserve overflow");
            ranked_exception_reserve =
                checked_add(ranked_exception_reserve, clique.exceptions.size(),
                            "projected clique exception reserve overflow");
        }
        if (projection_lanes == 1u)
            ranked_clique_endpoints.reserve(native_size(ranked_endpoint_reserve));
        // Reserve at least 1 so the base pointer is valid even with no exceptions
        ranked_clique_exceptions.reserve(
            projection_lanes == 1u
                ? std::max<std::size_t>(1u, native_size(ranked_exception_reserve))
                : 1u);
        const bool four_port_directed = four_port_directed_production_enabled();
        std::size_t projected_relation_reserve = ub_events.size();
        if (four_port_directed)
        {
            if (ub_events.size() >
                std::numeric_limits<std::size_t>::max() - projected_relation_reserve)
            {
                fail("projected four-port relation reserve overflow");
            }
            projected_relation_reserve += ub_events.size();
        }
        if (sb_events.size() > std::numeric_limits<std::size_t>::max() - projected_relation_reserve)
        {
            fail("projected relation reserve overflow");
        }
        projected_relation_reserve += sb_events.size();
        relations.reserve(projected_relation_reserve);

        // Each thread reads shared data and writes only its own buffers, joined at the end
        struct ProjectedFactors
        {
            std::vector<ShardFactBuffer::RankedPair> pairs;
            std::vector<ShardFactBuffer::RankedClique> cliques;
            std::vector<std::uint32_t> endpoints;
            std::vector<CliqueExceptionRecord> exceptions;
            // Only with signed endpoints. One sign per endpoint, and missing entries at the end are 0
            std::vector<std::uint8_t> signs;
        };
        const auto project_range = [&](std::uint32_t lane, ProjectedFactors &output)
        {
            auto &pairs = output.pairs;
            auto &cliques = output.cliques;
            auto &ranked_clique_endpoints = output.endpoints;
            auto &ranked_clique_exceptions = output.exceptions;
            auto &ranked_clique_signs = output.signs;
            const auto range = [&](std::size_t count)
            {
                const auto quotient = count / projection_lanes;
                const auto remainder = count % projection_lanes;
                const auto begin = quotient * lane + std::min<std::size_t>(lane, remainder);
                return std::make_pair(begin, begin + quotient + (lane < remainder));
            };
            const auto up = range(universe_pairs.size()), op = range(overlay_pairs.size());
            const auto uc = range(universe_cliques.size()), oc = range(overlay_cliques.size());
            pairs.reserve(pairs.size() + (up.second - up.first) + (op.second - op.first));
            cliques.reserve((uc.second - uc.first) + (oc.second - oc.first));
            std::size_t endpoint_capacity = 0u, exception_capacity = 0u;
            for (auto i = uc.first; i < uc.second; ++i)
            {
                reserve_add(endpoint_capacity, universe_cliques[i].endpoints.size());
                reserve_add(exception_capacity, universe_cliques[i].exceptions.size());
            }
            ranked_clique_endpoints.reserve(endpoint_capacity);
            ranked_clique_exceptions.reserve(std::max<std::size_t>(1u, exception_capacity));
            const auto project_pair = [&](std::uint64_t first_raw, std::uint64_t second_raw,
                                          std::uint8_t topology, std::uint8_t nontrivial,
                                          std::uint8_t combos = 0u,
                                          std::uint8_t two_sep_combos = 0u)
            {
                std::uint32_t first = names.rank(first_raw);
                std::uint32_t second = names.rank(second_raw);
                if (first == second)
                    return;
                if (second < first)
                {
                    std::swap(first, second);
                    combos = haplobubble::signed_endpoints::transpose_combos(combos);
                    two_sep_combos =
                        haplobubble::signed_endpoints::transpose_combo_set(two_sep_combos);
                }
                pairs.push_back({first, second, topology, nontrivial, combos, two_sep_combos});
            };
            // With signed endpoints, gives the snarl side combination of one pair, as seen from (lo, hi)
            const auto pair_combos =
                [&](const haplobubble::spqr_topology::RawTopologyPair &pair) -> std::uint8_t
            {
                if (!signed_mode)
                    return 0u;
                if (!haplobubble::signed_endpoints::is_pair_code(pair.reserved[0]))
                    return 0u;
                const auto bit = haplobubble::signed_endpoints::pair_code_combo(pair.reserved[0]);
                return static_cast<std::uint8_t>(
                    bit | ((pair.nontrivial_topology_mask & predicate_snarl) ? bit << 4u : 0u));
            };
            struct Endpoint
            {
                std::uint32_t rank = 0;
                std::uint32_t raw_index = 0;
            };
            // One buffer reused for every clique, freed after the last one
            std::vector<Endpoint> projected;
            std::vector<std::uint32_t> canonical_index;
            std::vector<std::uint64_t> multiplicity;
            std::vector<PendingException> pending;
            // With signed endpoints, map each node id to (name rank, sign), where rank is the name's place in sorted order
            // Entries with the same name and sign merge
            struct SignedEndpoint
            {
                std::uint32_t rank = 0;
                std::uint8_t sign = 0;
                std::uint32_t raw_index = 0;
            };
            std::vector<SignedEndpoint> signed_projected;
            const auto project_signed_clique = [&](const RawClique &source)
            {
                if (source.endpoints.size() >= invalid_id)
                    fail("projected signed clique exceeds u32 index space");
                signed_projected.clear();
                signed_projected.reserve(source.endpoints.size());
                for (std::uint32_t i = 0; i != source.endpoints.size(); ++i)
                {
                    const auto value = source.endpoints[i];
                    signed_projected.push_back(
                        {names.rank(value >> 1u), static_cast<std::uint8_t>(value & 1u), i});
                }
                std::sort(signed_projected.begin(), signed_projected.end(),
                          [](const SignedEndpoint &a, const SignedEndpoint &b) {
                              return std::tie(a.rank, a.sign, a.raw_index) <
                                     std::tie(b.rank, b.sign, b.raw_index);
                          });
                ShardFactBuffer::RankedClique result;
                result.endpoints_begin = ranked_clique_endpoints.size();
                result.exceptions_begin = ranked_clique_exceptions.size();
                result.signed_endpoints = 1u;
                if (ranked_clique_signs.size() < result.endpoints_begin)
                    ranked_clique_signs.resize(result.endpoints_begin, 0u);
                canonical_index.assign(source.endpoints.size(), invalid_id);
                multiplicity.clear();
                std::uint64_t distinct_ranks = 0u;
                for (const auto &endpoint : signed_projected)
                {
                    if (result.endpoints_count == 0u ||
                        ranked_clique_endpoints.back() != endpoint.rank ||
                        ranked_clique_signs.back() != endpoint.sign)
                    {
                        if (result.endpoints_count == 0u ||
                            ranked_clique_endpoints.back() != endpoint.rank)
                            ++distinct_ranks;
                        ranked_clique_endpoints.push_back(endpoint.rank);
                        ranked_clique_signs.push_back(endpoint.sign);
                        ++result.endpoints_count;
                        multiplicity.push_back(0u);
                    }
                    const auto local = static_cast<std::uint32_t>(result.endpoints_count - 1u);
                    canonical_index[endpoint.raw_index] = local;
                    ++multiplicity[local];
                }
                if (distinct_ranks < 2u)
                {
                    ranked_clique_endpoints.resize(result.endpoints_begin);
                    ranked_clique_signs.resize(result.endpoints_begin);
                    return;
                }
                result.topology = source.topology;
                result.nontrivial = source.nontrivial;
                const auto *ranks = ranked_clique_endpoints.data() + result.endpoints_begin;
                pending.clear();
                pending.reserve(source.exceptions.size());
                for (const auto &exception : source.exceptions)
                {
                    std::uint32_t first = canonical_index[exception.first_index];
                    std::uint32_t second = canonical_index[exception.second_index];
                    if (first == second || ranks[first] == ranks[second])
                        continue;
                    if (second < first)
                        std::swap(first, second);
                    pending.push_back({first, second, 1u,
                                       haplobubble::spqr_topology::effective_topology_mask(
                                           exception, source.topology),
                                       exception.nontrivial_topology_mask});
                }
                std::sort(pending.begin(), pending.end(), exception_key_less);
                std::size_t out = 0u;
                for (const PendingException &current : pending)
                {
                    if (out != 0u && pending[out - 1u].first == current.first &&
                        pending[out - 1u].second == current.second)
                    {
                        auto &previous = pending[out - 1u];
                        previous.covered =
                            checked_add(previous.covered, 1u,
                                        "signed clique alias exception multiplicity overflow");
                        previous.topology =
                            static_cast<std::uint8_t>(previous.topology | current.topology);
                        previous.nontrivial =
                            static_cast<std::uint8_t>(previous.nontrivial | current.nontrivial);
                    }
                    else
                    {
                        pending[out++] = current;
                    }
                }
                pending.resize(out);
                for (PendingException &current : pending)
                {
                    const std::uint64_t combinations =
                        checked_mul(multiplicity[current.first], multiplicity[current.second],
                                    "signed clique alias cross-product overflow");
                    if (current.covered > combinations)
                        fail("signed clique exception exceeds alias cross-product");
                    if (current.covered != combinations)
                    {
                        current.topology =
                            static_cast<std::uint8_t>(current.topology | result.topology);
                        current.nontrivial =
                            static_cast<std::uint8_t>(current.nontrivial | result.nontrivial);
                    }
                    if (current.topology != result.topology ||
                        current.nontrivial != result.nontrivial)
                        ranked_clique_exceptions.push_back({current.first, current.second,
                                                            current.topology, current.nontrivial,
                                                            0u});
                }
                const auto exception_count =
                    ranked_clique_exceptions.size() - result.exceptions_begin;
                if (exception_count >= invalid_id)
                    fail("projected signed clique exceptions exceed u32 index space");
                result.exceptions_count = static_cast<std::uint32_t>(exception_count);
                cliques.push_back(result);
            };
            // With signed endpoints, nodes with the same name merge their side data
            // Exceptions that only change a side keep the clique classes and get flag 1
            const auto project_port_clique = [&](const RawClique &source)
            {
                if (source.endpoints.size() >= invalid_id)
                    fail("projected port clique exceeds u32 index space");
                if (source.factor_id > universe_ports.size() ||
                    source.endpoints.size() > universe_ports.size() - source.factor_id)
                    fail("port clique arena binding");
                const auto *ports = universe_ports.data() + source.factor_id;
                projected.clear();
                projected.reserve(source.endpoints.size());
                for (std::uint32_t i = 0; i != source.endpoints.size(); ++i)
                    projected.push_back({names.rank(source.endpoints[i]), i});
                std::sort(projected.begin(), projected.end(),
                          [](const Endpoint &a, const Endpoint &b) {
                              return std::tie(a.rank, a.raw_index) < std::tie(b.rank, b.raw_index);
                          });
                ShardFactBuffer::RankedClique result;
                result.endpoints_begin = ranked_clique_endpoints.size();
                result.exceptions_begin = ranked_clique_exceptions.size();
                result.signed_endpoints = 2u;
                if (ranked_clique_signs.size() < result.endpoints_begin)
                    ranked_clique_signs.resize(result.endpoints_begin, 0u);
                canonical_index.assign(source.endpoints.size(), invalid_id);
                multiplicity.clear();
                for (const Endpoint &endpoint : projected)
                {
                    if (result.endpoints_count == 0u ||
                        ranked_clique_endpoints.back() != endpoint.rank)
                    {
                        ranked_clique_endpoints.push_back(endpoint.rank);
                        ranked_clique_signs.push_back(0u);
                        ++result.endpoints_count;
                        multiplicity.push_back(0u);
                    }
                    ranked_clique_signs.back() = static_cast<std::uint8_t>(
                        ranked_clique_signs.back() | (ports[endpoint.raw_index] & 15u));
                    const auto local = static_cast<std::uint32_t>(result.endpoints_count - 1u);
                    canonical_index[endpoint.raw_index] = local;
                    ++multiplicity[local];
                }
                if (result.endpoints_count < 2u)
                {
                    ranked_clique_endpoints.resize(result.endpoints_begin);
                    ranked_clique_signs.resize(result.endpoints_begin);
                    return;
                }
                {
                    // The cycle direction is arbitrary. Pick the one where the first endpoint (by name rank) whose
                    // two cycle sides differ has previous < next, so the output is always the same
                    auto *port = ranked_clique_signs.data() + result.endpoints_begin;
                    for (std::uint32_t i = 0; i != result.endpoints_count; ++i)
                    {
                        const unsigned previous = port[i] & 3u, next = port[i] >> 2u;
                        if (previous == next)
                            continue;
                        if (previous > next)
                            for (std::uint32_t j = 0; j != result.endpoints_count; ++j)
                                port[j] = static_cast<std::uint8_t>((port[j] >> 2u) |
                                                                    ((port[j] & 3u) << 2u));
                        break;
                    }
                }
                result.topology = source.topology;
                result.nontrivial = source.nontrivial;
                pending.clear();
                pending.reserve(source.exceptions.size());
                for (const auto &exception : source.exceptions)
                {
                    std::uint32_t first = canonical_index[exception.first_index];
                    std::uint32_t second = canonical_index[exception.second_index];
                    if (first == second)
                        continue;
                    if (second < first)
                        std::swap(first, second);
                    const bool side_only =
                        exception.nontrivial_topology_mask == side_only_exception_marker;
                    pending.push_back({first, second, 1u,
                                       side_only
                                           ? source.topology
                                           : haplobubble::spqr_topology::effective_topology_mask(
                                                 exception, source.topology),
                                       side_only ? side_only_exception_marker
                                                 : exception.nontrivial_topology_mask});
                }
                std::sort(pending.begin(), pending.end(), exception_key_less);
                std::size_t out = 0u;
                for (const PendingException &current : pending)
                {
                    if (out != 0u && pending[out - 1u].first == current.first &&
                        pending[out - 1u].second == current.second)
                    {
                        auto &previous = pending[out - 1u];
                        previous.covered =
                            checked_add(previous.covered, 1u,
                                        "port clique alias exception multiplicity overflow");
                        // Side only wins over a full exclusion (the pair stays)
                        const bool side_only = previous.nontrivial == side_only_exception_marker ||
                                               current.nontrivial == side_only_exception_marker;
                        previous.topology =
                            static_cast<std::uint8_t>(previous.topology | current.topology);
                        previous.nontrivial = side_only
                                                  ? side_only_exception_marker
                                                  : static_cast<std::uint8_t>(previous.nontrivial |
                                                                              current.nontrivial);
                    }
                    else
                    {
                        pending[out++] = current;
                    }
                }
                pending.resize(out);
                for (const PendingException &current : pending)
                {
                    const std::uint64_t combinations =
                        checked_mul(multiplicity[current.first], multiplicity[current.second],
                                    "port clique alias cross-product overflow");
                    if (current.covered > combinations)
                        fail("port clique exception exceeds alias cross-product");
                    if (current.covered != combinations)
                        continue; // the plain pair stays
                    if (current.nontrivial == side_only_exception_marker)
                        ranked_clique_exceptions.push_back({current.first, current.second,
                                                            topology_mask_inherit,
                                                            result.nontrivial, 1u});
                    else if (current.topology != result.topology ||
                             current.nontrivial != result.nontrivial)
                        ranked_clique_exceptions.push_back({current.first, current.second,
                                                            current.topology, current.nontrivial,
                                                            0u});
                }
                const auto exception_count =
                    ranked_clique_exceptions.size() - result.exceptions_begin;
                if (exception_count >= invalid_id)
                    fail("projected port clique exceptions exceed u32 index space");
                result.exceptions_count = static_cast<std::uint32_t>(exception_count);
                cliques.push_back(result);
            };
            const char *disable_small_projection =
                std::getenv("BF_DISABLE_SMALL_CLIQUE_PROJECTION");
            const bool small_projection =
                !(disable_small_projection && disable_small_projection[0] == '1');
            const auto project_clique = [&](const RawClique &source)
            {
                if (small_projection && source.endpoints.size() == 3u &&
                    source.exceptions.size() <= 3u)
                {
                    std::array<Endpoint, 3> endpoints{};
                    for (std::uint32_t i = 0; i != 3u; ++i)
                        endpoints[i] = {names.rank(source.endpoints[i]), i};
                    const auto compare_swap = [&](unsigned a, unsigned b)
                    {
                        if (endpoints[b].rank < endpoints[a].rank)
                            std::swap(endpoints[a], endpoints[b]);
                    };
                    compare_swap(0, 1);
                    compare_swap(1, 2);
                    compare_swap(0, 1);
                    // Fast path only when the three endpoints are different nodes. Else use the general count below
                    if (endpoints[0].rank != endpoints[1].rank &&
                        endpoints[1].rank != endpoints[2].rank)
                    {
                        std::array<std::uint32_t, 3> local{};
                        ShardFactBuffer::RankedClique result;
                        result.endpoints_begin = ranked_clique_endpoints.size();
                        result.exceptions_begin = ranked_clique_exceptions.size();
                        result.endpoints_count = 3u;
                        result.topology = source.topology;
                        result.nontrivial = source.nontrivial;
                        for (std::uint32_t i = 0; i != 3u; ++i)
                        {
                            local[endpoints[i].raw_index] = i;
                            ranked_clique_endpoints.push_back(endpoints[i].rank);
                        }
                        std::array<CliqueExceptionRecord, 3> exceptions{};
                        unsigned seen = 0u;
                        for (const auto &exception : source.exceptions)
                        {
                            if (exception.first_index >= 3u || exception.second_index >= 3u ||
                                exception.first_index == exception.second_index)
                                fail("small clique exception endpoints");
                            auto a = local[exception.first_index],
                                 b = local[exception.second_index];
                            if (b < a)
                                std::swap(a, b);
                            const unsigned bit = 1u << (a == 0u ? b - 1u : 2u);
                            if (seen & bit)
                                fail("clique exception exceeds alias cross-product");
                            seen |= bit;
                            const auto topology =
                                haplobubble::spqr_topology::effective_topology_mask(
                                    exception, source.topology);
                            if (topology != source.topology ||
                                exception.nontrivial_topology_mask != source.nontrivial)
                                exceptions[result.exceptions_count++] = {
                                    a, b, topology, exception.nontrivial_topology_mask, 0u};
                        }
                        std::sort(exceptions.begin(), exceptions.begin() + result.exceptions_count,
                                  [](const auto &a, const auto &b) {
                                      return std::tie(a.first_index, a.second_index) <
                                             std::tie(b.first_index, b.second_index);
                                  });
                        ranked_clique_exceptions.insert(
                            ranked_clique_exceptions.end(), exceptions.begin(),
                            exceptions.begin() + result.exceptions_count);
                        cliques.push_back(result);
                        return;
                    }
                }
                if (source.endpoints.size() >= invalid_id)
                {
                    fail("projected clique exceeds u32 index space");
                }
                projected.clear();
                projected.reserve(source.endpoints.size());
                for (std::uint32_t i = 0; i != source.endpoints.size(); ++i)
                    projected.push_back({names.rank(source.endpoints[i]), i});
                std::sort(projected.begin(), projected.end(),
                          [](const Endpoint &left, const Endpoint &right) {
                              return std::tie(left.rank, left.raw_index) <
                                     std::tie(right.rank, right.raw_index);
                          });
                ShardFactBuffer::RankedClique result;
                result.endpoints_begin = ranked_clique_endpoints.size();
                result.exceptions_begin = ranked_clique_exceptions.size();
                canonical_index.assign(source.endpoints.size(), invalid_id);
                multiplicity.clear();
                for (const Endpoint &endpoint : projected)
                {
                    if (result.endpoints_count == 0u ||
                        ranked_clique_endpoints.back() != endpoint.rank)
                    {
                        ranked_clique_endpoints.push_back(endpoint.rank);
                        ++result.endpoints_count;
                        multiplicity.push_back(0u);
                    }
                    const std::uint32_t local =
                        static_cast<std::uint32_t>(result.endpoints_count - 1u);
                    canonical_index[endpoint.raw_index] = local;
                    ++multiplicity[local];
                }
                if (result.endpoints_count < 2u)
                {
                    ranked_clique_endpoints.resize(result.endpoints_begin);
                    return;
                }
                result.topology = source.topology;
                result.nontrivial = source.nontrivial;
                pending.clear();
                pending.reserve(source.exceptions.size());
                for (const auto &exception : source.exceptions)
                {
                    std::uint32_t first = canonical_index[exception.first_index];
                    std::uint32_t second = canonical_index[exception.second_index];
                    if (first == second)
                        continue;
                    if (second < first)
                        std::swap(first, second);
                    pending.push_back({first, second, 1u,
                                       haplobubble::spqr_topology::effective_topology_mask(
                                           exception, source.topology),
                                       exception.nontrivial_topology_mask});
                }
                std::sort(pending.begin(), pending.end(), exception_key_less);
                std::size_t out = 0u;
                for (const PendingException &current : pending)
                {
                    if (out != 0u && pending[out - 1u].first == current.first &&
                        pending[out - 1u].second == current.second)
                    {
                        auto &previous = pending[out - 1u];
                        previous.covered = checked_add(
                            previous.covered, 1u, "clique alias exception multiplicity overflow");
                        previous.topology =
                            static_cast<std::uint8_t>(previous.topology | current.topology);
                        previous.nontrivial =
                            static_cast<std::uint8_t>(previous.nontrivial | current.nontrivial);
                    }
                    else
                    {
                        pending[out++] = current;
                    }
                }
                pending.resize(out);
                for (PendingException &current : pending)
                {
                    const std::uint64_t combinations =
                        checked_mul(multiplicity[current.first], multiplicity[current.second],
                                    "clique alias cross-product overflow");
                    if (current.covered > combinations)
                        fail("clique exception exceeds alias cross-product");
                    if (current.covered != combinations)
                    {
                        current.topology =
                            static_cast<std::uint8_t>(current.topology | result.topology);
                        current.nontrivial =
                            static_cast<std::uint8_t>(current.nontrivial | result.nontrivial);
                    }
                    if (current.topology != result.topology ||
                        current.nontrivial != result.nontrivial)
                    {
                        ranked_clique_exceptions.push_back({current.first, current.second,
                                                            current.topology, current.nontrivial,
                                                            0u});
                    }
                }
                const auto exception_count =
                    ranked_clique_exceptions.size() - result.exceptions_begin;
                if (exception_count >= invalid_id)
                    fail("projected clique exceptions exceed u32 index space");
                result.exceptions_count = static_cast<std::uint32_t>(exception_count);
                cliques.push_back(std::move(result));
            };

            for (auto index = up.first; index != up.second; ++index)
            {
                const auto &pair = universe_pairs[index];
                project_pair(pair.lo, pair.hi, predicate_two_sep, predicate_two_sep, 0u,
                             universe_pair_combos.empty() ? std::uint8_t{0u}
                                                          : universe_pair_combos[index]);
            }
            for (auto index = uc.first; index != uc.second; ++index)
            {
                if (universe_cliques[index].signed_endpoints == 2u)
                    project_port_clique(universe_cliques[index]);
                else
                    project_clique(universe_cliques[index]);
            }

            for (auto index = op.first; index != op.second; ++index)
            {
                const auto &pair = overlay_pairs[index];
                if (!raw_pair_in_universe(pair.lo, pair.hi))
                {
                    // A snarl whose ends are not a separation pair is still a snarl, so keep its snarl bit.
                    // Ultrabubble and superbubble labels come from the oriented relations
                    const auto snarl =
                        static_cast<std::uint8_t>(pair.topology_mask & predicate_snarl);
                    if (snarl != 0u)
                    {
                        project_pair(pair.lo, pair.hi, snarl,
                                     static_cast<std::uint8_t>(pair.nontrivial_topology_mask &
                                                               predicate_snarl),
                                     pair_combos(pair));
                    }
                    continue;
                }
                project_pair(
                    pair.lo, pair.hi,
                    static_cast<std::uint8_t>(predicate_two_sep | pair.topology_mask),
                    static_cast<std::uint8_t>(predicate_two_sep | pair.nontrivial_topology_mask),
                    pair_combos(pair),
                    signed_mode ? universe_two_sep_combos(pair.lo, pair.hi) : std::uint8_t{0u});
            }

            struct PendingRawException
            {
                std::uint32_t first = 0;
                std::uint32_t second = 0;
                std::uint8_t topology = 0;
                std::uint8_t nontrivial = 0;
                bool excluded = false;
            };
            // Reused sorted hit lists instead of hash nodes, so there is no allocation per hit
            std::vector<std::uint32_t> pair_hits, clique_hits;
            RawClique intersection;
            std::vector<PendingRawException> exceptions;
            // If any snarl pair is not a 2 separation pair, emit the whole clique as a snarl factor.
            // The OR merge later removes the doubles
            RawClique residual;
            const auto project_overlay_snarl_residual = [&](const RawClique &overlay)
            {
                constexpr std::uint8_t snarl = predicate_snarl;
                const std::uint64_t k = overlay.endpoints.size();
                if (k < 2u)
                    return;
                const auto snarl_effective = [&](std::uint64_t i, std::uint64_t j)
                {
                    return static_cast<std::uint8_t>(
                        raw_clique_match(overlay, overlay.endpoints[i], overlay.endpoints[j])
                            .topology &
                        snarl);
                };
                if ((overlay.topology & snarl) == 0u)
                {
                    // Only explicit exceptions can carry a snarl bit
                    for (const auto &exception : overlay.exceptions)
                    {
                        const auto first = overlay.endpoints[exception.first_index];
                        const auto second = overlay.endpoints[exception.second_index];
                        const auto topology = static_cast<std::uint8_t>(
                            haplobubble::spqr_topology::effective_topology_mask(exception,
                                                                                overlay.topology) &
                            snarl);
                        if (topology == 0u || raw_pair_in_universe(first, second))
                            continue;
                        project_pair(
                            first, second, topology,
                            static_cast<std::uint8_t>(exception.nontrivial_topology_mask & snarl));
                    }
                    return;
                }
                std::uint64_t snarl_pairs = k * (k - 1u) / 2u;
                for (const auto &exception : overlay.exceptions)
                {
                    if ((haplobubble::spqr_topology::effective_topology_mask(exception,
                                                                             overlay.topology) &
                         snarl) == 0u)
                        --snarl_pairs;
                }
                if (snarl_pairs == 0u)
                    return;
                // Upper bound on how many extra pairs are already among the separation pairs
                std::uint64_t covered = 0u;
                for (std::size_t b = 0u; b < pair_hits.size();)
                {
                    auto e = b + 1u;
                    while (e < pair_hits.size() && pair_hits[e] == pair_hits[b])
                        ++e;
                    covered += (e - b == 2u) ? 1u : 0u;
                    b = e;
                }
                for (std::size_t b = 0u; b < clique_hits.size();)
                {
                    auto e = b + 1u;
                    while (e < clique_hits.size() && clique_hits[e] == clique_hits[b])
                        ++e;
                    const std::uint64_t c = e - b;
                    covered += c * (c - 1u) / 2u;
                    b = e;
                }
                bool outside = covered < snarl_pairs;
                if (!outside)
                {
                    // Fast path. A separation pair clique that holds every endpoint of the extra clique covers all its pairs
                    for (std::size_t hb = 0u; hb < clique_hits.size();)
                    {
                        auto he = hb + 1u;
                        while (he < clique_hits.size() && clique_hits[he] == clique_hits[hb])
                            ++he;
                        if (he - hb != k)
                        {
                            hb = he;
                            continue;
                        }
                        const RawClique &universe = universe_cliques[clique_hits[hb]];
                        bool uncovered = false;
                        for (const auto &exclusion : universe.exceptions)
                        {
                            const auto first = universe.endpoints[exclusion.first_index];
                            const auto second = universe.endpoints[exclusion.second_index];
                            const auto fi = std::lower_bound(overlay.endpoints.begin(),
                                                             overlay.endpoints.end(), first);
                            const auto si = std::lower_bound(overlay.endpoints.begin(),
                                                             overlay.endpoints.end(), second);
                            if (fi == overlay.endpoints.end() || *fi != first ||
                                si == overlay.endpoints.end() || *si != second)
                                continue;
                            if ((raw_clique_match(overlay, first, second).topology & snarl) != 0u &&
                                !raw_pair_in_universe(first, second))
                            {
                                uncovered = true;
                                break;
                            }
                        }
                        if (!uncovered)
                            return; // all snarl pairs are also separation pairs
                        outside = true;
                        break;
                    }
                }
                if (!outside && k <= 256u)
                {
                    for (std::uint64_t i = 0u; i + 1u < k && !outside; ++i)
                        for (std::uint64_t j = i + 1u; j < k && !outside; ++j)
                            outside =
                                snarl_effective(i, j) != 0u &&
                                !raw_pair_in_universe(overlay.endpoints[i], overlay.endpoints[j]);
                }
                else if (!outside)
                {
                    outside =
                        true; // safe for huge extra cliques because the pair set does not change
                }
                if (!outside)
                    return;
                residual.endpoints.assign(overlay.endpoints.begin(), overlay.endpoints.end());
                residual.exceptions.clear();
                residual.topology = static_cast<std::uint8_t>(overlay.topology & snarl);
                residual.nontrivial = static_cast<std::uint8_t>(overlay.nontrivial & snarl);
                residual.factor_id = overlay.factor_id;
                for (const auto &exception : overlay.exceptions)
                {
                    const auto topology = static_cast<std::uint8_t>(
                        haplobubble::spqr_topology::effective_topology_mask(exception,
                                                                            overlay.topology) &
                        snarl);
                    const auto nontrivial =
                        static_cast<std::uint8_t>(exception.nontrivial_topology_mask & snarl);
                    if (topology == residual.topology && nontrivial == residual.nontrivial)
                        continue;
                    haplobubble::spqr_topology::RawTopologyCliqueException value{};
                    value.first_index = exception.first_index;
                    value.second_index = exception.second_index;
                    value.topology_mask_override = topology;
                    value.nontrivial_topology_mask = nontrivial;
                    residual.exceptions.push_back(value);
                }
                project_clique(residual);
            };
            for (auto index = oc.first; index != oc.second; ++index)
            {
                const RawClique &overlay = overlay_cliques[index];
                if (overlay.signed_endpoints)
                {
                    project_signed_clique(overlay);
                    continue;
                }
                pair_hits.clear();
                clique_hits.clear();
                for (std::uint64_t raw : overlay.endpoints)
                {
                    const auto pair_range = pair_incidence.range(raw);
                    for (const std::uint32_t *it = pair_range.first; it != pair_range.second; ++it)
                    {
                        pair_hits.push_back(*it);
                    }
                    const auto clique_range = clique_incidence.range(raw);
                    for (const std::uint32_t *it = clique_range.first; it != clique_range.second;
                         ++it)
                    {
                        clique_hits.push_back(*it);
                    }
                }
                std::sort(pair_hits.begin(), pair_hits.end());
                std::sort(clique_hits.begin(), clique_hits.end());
                for (std::size_t begin = 0u; begin < pair_hits.size();)
                {
                    auto end = begin + 1u;
                    while (end < pair_hits.size() && pair_hits[end] == pair_hits[begin])
                        ++end;
                    const auto id = pair_hits[begin];
                    const auto count = end - begin;
                    begin = end;
                    if (count != 2u)
                        continue;
                    const auto &pair = universe_pairs[id];
                    const RawMaskMatch match = raw_clique_match(overlay, pair.lo, pair.hi);
                    if (match.endpoints && std::binary_search(small_s3_overlay_poles.begin(),
                                                              small_s3_overlay_poles.end(), pair))
                    {
                        RawClique small_s3_intersection;
                        small_s3_intersection.endpoints.push_back(pair.lo);
                        small_s3_intersection.endpoints.push_back(pair.hi);
                        small_s3_intersection.topology = predicate_two_sep | overlay.topology;
                        small_s3_intersection.nontrivial = predicate_two_sep | overlay.nontrivial;
                        const auto topology =
                            static_cast<std::uint8_t>(predicate_two_sep | match.topology);
                        const auto nontrivial =
                            static_cast<std::uint8_t>(predicate_two_sep | match.nontrivial);
                        if (topology != small_s3_intersection.topology ||
                            nontrivial != small_s3_intersection.nontrivial)
                        {
                            haplobubble::spqr_topology::RawTopologyCliqueException exception{};
                            exception.first_index = 0u;
                            exception.second_index = 1u;
                            exception.topology_mask_override = topology;
                            exception.nontrivial_topology_mask = nontrivial;
                            small_s3_intersection.exceptions.push_back(exception);
                        }
                        // Even an exception with a zero mask keeps the separation pair part, so keep this as a clique
                        project_clique(small_s3_intersection);
                    }
                    if (!match.endpoints || match.topology == 0u)
                        continue;
                    project_pair(pair.lo, pair.hi,
                                 static_cast<std::uint8_t>(predicate_two_sep | match.topology),
                                 static_cast<std::uint8_t>(predicate_two_sep | match.nontrivial));
                }
                for (std::size_t hit_begin = 0u; hit_begin < clique_hits.size();)
                {
                    auto hit_end = hit_begin + 1u;
                    while (hit_end < clique_hits.size() &&
                           clique_hits[hit_end] == clique_hits[hit_begin])
                        ++hit_end;
                    const auto id = clique_hits[hit_begin];
                    const auto count = hit_end - hit_begin;
                    hit_begin = hit_end;
                    if (count < 2u)
                        continue;
                    const RawClique &universe = universe_cliques[id];
                    intersection.endpoints.clear();
                    intersection.exceptions.clear();
                    std::set_intersection(universe.endpoints.begin(), universe.endpoints.end(),
                                          overlay.endpoints.begin(), overlay.endpoints.end(),
                                          std::back_inserter(intersection.endpoints));
                    if (intersection.endpoints.size() < 2u)
                        continue;
                    intersection.topology =
                        static_cast<std::uint8_t>(predicate_two_sep | overlay.topology);
                    intersection.nontrivial =
                        static_cast<std::uint8_t>(predicate_two_sep | overlay.nontrivial);
                    exceptions.clear();
                    const auto add_exception =
                        [&](const RawClique &source, const auto &exception, bool universe_exclusion)
                    {
                        const std::uint64_t first_raw = source.endpoints[exception.first_index];
                        const std::uint64_t second_raw = source.endpoints[exception.second_index];
                        const auto first_it =
                            std::lower_bound(intersection.endpoints.begin(),
                                             intersection.endpoints.end(), first_raw);
                        const auto second_it =
                            std::lower_bound(intersection.endpoints.begin(),
                                             intersection.endpoints.end(), second_raw);
                        if (first_it == intersection.endpoints.end() || *first_it != first_raw ||
                            second_it == intersection.endpoints.end() || *second_it != second_raw)
                            return;
                        std::uint32_t first = first_it - intersection.endpoints.begin();
                        std::uint32_t second = second_it - intersection.endpoints.begin();
                        if (second < first)
                            std::swap(first, second);
                        if (universe_exclusion)
                        {
                            exceptions.push_back({first, second, 0u, 0u, true});
                        }
                        else
                        {
                            const std::uint8_t effective =
                                haplobubble::spqr_topology::effective_topology_mask(
                                    exception, overlay.topology);
                            exceptions.push_back(
                                {first, second,
                                 static_cast<std::uint8_t>(predicate_two_sep | effective),
                                 static_cast<std::uint8_t>(predicate_two_sep |
                                                           exception.nontrivial_topology_mask),
                                 false});
                        }
                    };
                    for (const auto &exception : universe.exceptions)
                        add_exception(universe, exception, true);
                    for (const auto &exception : overlay.exceptions)
                        add_exception(overlay, exception, false);
                    std::sort(exceptions.begin(), exceptions.end(),
                              [](const auto &left, const auto &right)
                              {
                                  return std::tie(left.first, left.second, left.excluded) <
                                         std::tie(right.first, right.second, right.excluded);
                              });
                    for (std::size_t begin = 0u; begin != exceptions.size();)
                    {
                        std::size_t end = begin + 1u;
                        std::uint8_t topology = exceptions[begin].topology;
                        std::uint8_t nontrivial = exceptions[begin].nontrivial;
                        bool excluded = exceptions[begin].excluded;
                        while (end != exceptions.size() &&
                               exceptions[end].first == exceptions[begin].first &&
                               exceptions[end].second == exceptions[begin].second)
                        {
                            topology =
                                static_cast<std::uint8_t>(topology | exceptions[end].topology);
                            nontrivial =
                                static_cast<std::uint8_t>(nontrivial | exceptions[end].nontrivial);
                            excluded = excluded || exceptions[end].excluded;
                            ++end;
                        }
                        if (excluded)
                        {
                            topology = 0u;
                            nontrivial = 0u;
                        }
                        if (topology != intersection.topology ||
                            nontrivial != intersection.nontrivial)
                        {
                            haplobubble::spqr_topology::RawTopologyCliqueException value{};
                            value.first_index = exceptions[begin].first;
                            value.second_index = exceptions[begin].second;
                            value.topology_mask_override = topology;
                            value.nontrivial_topology_mask = nontrivial;
                            intersection.exceptions.push_back(value);
                        }
                        begin = end;
                    }
                    const std::uint64_t possible = checked_mul(intersection.endpoints.size(),
                                                               intersection.endpoints.size() - 1u,
                                                               "intersection pair count overflow") /
                                                   2u;
                    std::uint64_t excluded = 0u;
                    for (const auto &exception : intersection.exceptions)
                    {
                        if (haplobubble::spqr_topology::effective_topology_mask(
                                exception, intersection.topology) == 0u)
                        {
                            ++excluded;
                        }
                    }
                    if (excluded != possible)
                        project_clique(intersection);
                }
                project_overlay_snarl_residual(overlay);
            }
            // Only plain pair masks can be ORed here, and cliques wait for the final step
            if (projection_lanes > 1u &&
                std::getenv("BF_DISABLE_LOCAL_FACTOR_REDUCTION") == nullptr)
            {
                std::sort(pairs.begin(), pairs.end(), [](const auto &a, const auto &b)
                          { return std::tie(a.first, a.second) < std::tie(b.first, b.second); });
                std::size_t out = 0u;
                for (const auto &pair : pairs)
                {
                    if (out && pairs[out - 1u].first == pair.first &&
                        pairs[out - 1u].second == pair.second)
                    {
                        pairs[out - 1u].topology |= pair.topology;
                        pairs[out - 1u].nontrivial |= pair.nontrivial;
                        pairs[out - 1u].combos |= pair.combos;
                        pairs[out - 1u].two_sep_combos |= pair.two_sep_combos;
                    }
                    else
                        pairs[out++] = pair;
                }
                pairs.resize(out);
            }
        };
        if (projection_lanes == 1u)
        {
            ProjectedFactors output;
            output.pairs.swap(pairs);
            output.cliques.swap(cliques);
            output.endpoints.swap(ranked_clique_endpoints);
            output.exceptions.swap(ranked_clique_exceptions);
            project_range(0u, output);
            output.pairs.swap(pairs);
            output.cliques.swap(cliques);
            output.endpoints.swap(ranked_clique_endpoints);
            output.exceptions.swap(ranked_clique_exceptions);
            output.signs.swap(ranked_clique_signs);
        }
        else
        {
            std::vector<ProjectedFactors> outputs(projection_lanes);
            std::vector<std::exception_ptr> errors(projection_lanes);
            std::vector<std::thread> pool;
            const auto visit = [&](std::uint32_t lane)
            {
                try
                {
                    project_range(lane, outputs[lane]);
                }
                catch (...)
                {
                    errors[lane] = std::current_exception();
                }
            };
            try
            {
                for (std::uint32_t lane = 1u; lane < projection_lanes; ++lane)
                    pool.emplace_back(visit, lane);
                visit(0u);
            }
            catch (...)
            {
                for (auto &thread : pool)
                    thread.join();
                throw;
            }
            for (auto &thread : pool)
                thread.join();
            for (const auto &error : errors)
                if (error)
                    std::rethrow_exception(error);
            std::size_t pair_count = pairs.size(), clique_count = cliques.size();
            std::size_t endpoint_count = 0u, exception_count = 0u;
            for (const auto &output : outputs)
            {
                reserve_add(pair_count, output.pairs.size());
                reserve_add(clique_count, output.cliques.size());
                reserve_add(endpoint_count, output.endpoints.size());
                reserve_add(exception_count, output.exceptions.size());
            }
            pairs.reserve(pair_count);
            cliques.reserve(clique_count);
            ranked_clique_endpoints.reserve(endpoint_count);
            ranked_clique_exceptions.reserve(std::max<std::size_t>(1u, exception_count));
            for (auto &output : outputs)
            {
                const auto endpoint_offset = ranked_clique_endpoints.size();
                const auto exception_offset = ranked_clique_exceptions.size();
                for (auto &clique : output.cliques)
                {
                    clique.endpoints_begin = checked_add(clique.endpoints_begin, endpoint_offset,
                                                         "projected endpoint offset overflow");
                    clique.exceptions_begin = checked_add(clique.exceptions_begin, exception_offset,
                                                          "projected exception offset overflow");
                }
                if (!output.signs.empty())
                {
                    ranked_clique_signs.resize(endpoint_offset, 0u);
                    output.signs.resize(output.endpoints.size(), 0u);
                    ranked_clique_signs.insert(ranked_clique_signs.end(), output.signs.begin(),
                                               output.signs.end());
                    std::vector<std::uint8_t>().swap(output.signs);
                }
                append(pairs, output.pairs);
                append(cliques, output.cliques);
                append(ranked_clique_endpoints, output.endpoints);
                append(ranked_clique_exceptions, output.exceptions);
            }
        }
        if (!ranked_clique_signs.empty())
            ranked_clique_signs.resize(ranked_clique_endpoints.size(), 0u);
        std::vector<RawClique>().swap(overlay_cliques);
        std::vector<haplobubble::spqr_topology::RawTopologyPair>().swap(overlay_pairs);
        std::vector<haplobubble::CanonicalTwoSepKey>().swap(small_s3_overlay_poles);
        log_finalize("overlay_cliques_projected");

        // Debug only. Explains the few ultrabubble groups with no directed match
        // Kept out of RankedRelation so that one stays 16 bytes
        struct ShadowUbDetail
        {
            SignedKey key{};
            RawSignedKey exact{};
            std::uint8_t origin = 0u;
            std::uint8_t detail0 = 0u;
            std::uint8_t detail1 = 0u;
            std::uint8_t detail2 = 0u;
        };
        static_assert(sizeof(ShadowUbDetail) <= 48u, "shadow UB detail must stay compact");
        struct ShadowProbeDetail
        {
            SignedKey key{};
            std::uint32_t rejection_mask = 0u;
            std::uint8_t kind = 0u;
            std::uint8_t reserved0 = 0u;
            std::uint16_t reserved1 = 0u;
        };
        static_assert(sizeof(ShadowProbeDetail) == 20u, "shadow probe detail must stay compact");
        std::vector<ShadowUbDetail> shadow_ub_details;
        std::vector<ShadowProbeDetail> shadow_probe_details;
        if (shadow_four_port_details || shadow_four_port_predict || shadow_four_port_detail_hist)
        {
            shadow_ub_details.reserve(ub_events.size());
        }
        if (shadow_four_port_probe)
        {
            shadow_probe_details.reserve(directed_probe_facts.size());
        }

        for (const auto &fact : directed_probe_facts)
        {
            if (!shadow_four_port_probe)
                break;
            if (!raw_pair_in_universe(fact.source_raw_ordinal, fact.target_raw_ordinal))
                continue;
            std::uint32_t first = names.rank(fact.source_raw_ordinal);
            std::uint32_t second = names.rank(fact.target_raw_ordinal);
            if (first == second)
                continue;
            SignedKey key{
                first, second,
                static_cast<std::uint8_t>((fact.flags & directed_probe_source_reverse) != 0u),
                static_cast<std::uint8_t>((fact.flags & directed_probe_target_reverse) != 0u)};
            shadow_probe_details.push_back(
                {canonical_rc(key), fact.rejection_mask, fact.kind, 0u, 0u});
        }
        if (shadow_four_port_probe)
        {
            std::vector<DirectedCandidateProbeFact>().swap(directed_probe_facts);
        }

        // Done with the full pair and clique sets
        // Free them and their incidence indexes before projecting groups
        std::vector<haplobubble::CanonicalTwoSepKey>().swap(universe_pairs);
        std::vector<RawClique>().swap(universe_cliques);
        clique_incidence = {};
        pair_incidence = {};
        log_finalize("raw_catalogues_released");

        // Do not filter ultrabubble and superbubble pairs by the separation pairs. A bubble whose ends
        // span a whole block (like K4) has no separation pair and would be lost
        for (const auto &event : ub_events)
        {
            std::uint32_t first = names.rank(event.first_raw_ordinal);
            std::uint32_t second = names.rank(event.second_raw_ordinal);
            if (first == second)
                continue;
            const auto orientation = haplobubble::partition_ultrabubble_sides_to_handle_orientation(
                event.first_sign, event.second_sign);
            SignedKey key{first, second, static_cast<std::uint8_t>(orientation.first_reverse),
                          static_cast<std::uint8_t>(orientation.second_reverse)};
            const SignedKey canonical_key = canonical_rc(key);
            RawSignedKey exact_key{event.first_raw_ordinal, event.second_raw_ordinal,
                                   static_cast<std::uint8_t>(orientation.first_reverse),
                                   static_cast<std::uint8_t>(orientation.second_reverse)};
            if (shadow_four_port_details || shadow_four_port_predict ||
                shadow_four_port_detail_hist)
            {
                shadow_ub_details.push_back(
                    {canonical_key, exact_key, static_cast<std::uint8_t>(event.origin),
                     event.origin_detail0, event.origin_detail1, event.origin_detail2});
            }
            relations.push_back(
                {canonical_key, OrientedRelationKind::signed_ultrabubble,
                 static_cast<std::uint8_t>(event.topology_mask | predicate_snarl |
                                           predicate_ultrabubble),
                 event.nontrivial_topology_mask,
                 static_cast<std::uint8_t>(1u << static_cast<unsigned>(event.origin))});
            if (four_port_directed && four_port_predicts_directed(event))
            {
                relations.push_back({canonical_key, OrientedRelationKind::directed_superbubble,
                                     predicate_superbubble,
                                     (event.nontrivial_topology_mask & predicate_ultrabubble) != 0u
                                         ? predicate_superbubble
                                         : static_cast<std::uint8_t>(0u),
                                     four_port_directed_kind_mask(event.origin)});
            }
        }
        log_finalize("ultrabubbles_projected");
        for (const auto &event : sb_events)
        {
            std::uint32_t first = names.rank(event.source_global_raw_ordinal);
            std::uint32_t second = names.rank(event.target_global_raw_ordinal);
            if (first == second)
                continue;
            relations.push_back(
                {{first, second, static_cast<std::uint8_t>(event.source_reverse),
                  static_cast<std::uint8_t>(event.target_reverse)},
                 OrientedRelationKind::directed_superbubble,
                 predicate_superbubble,
                 event.nontrivial ? predicate_superbubble : static_cast<std::uint8_t>(0u),
                 static_cast<std::uint8_t>(1u << static_cast<unsigned>(event.kind))});
        }
        log_finalize("superbubbles_projected");

        std::size_t projected_relation_count = relations.size();
        std::vector<PendingOrientedRelationGroup> relation_groups;
        relation_groups.reserve(std::max(ub_events.size(), sb_events.size() / 2u));
        std::vector<haplobubble::spqr_topology::SignedRawUltrabubbleEvent>().swap(ub_events);
        std::vector<haplobubble::spqr_topology::DirectedRawSuperbubbleEvent>().swap(sb_events);
        std::sort(relations.begin(), relations.end(),
                  [](const ShardFactBuffer::RankedRelation &left,
                     const ShardFactBuffer::RankedRelation &right)
                  { return canonical_rc(left.key) < canonical_rc(right.key); });
        for (std::size_t begin = 0u; begin != relations.size();)
        {
            const SignedKey group_key = canonical_rc(relations[begin].key);
            std::size_t end = begin + 1u;
            while (end != relations.size() && canonical_rc(relations[end].key) == group_key)
            {
                ++end;
            }
            PendingOrientedRelationGroup group;
            for (std::size_t index = begin; index != end; ++index)
            {
                const auto &relation = relations[index];
                add_pending_relation(group, relation.key, relation.kind, relation.topology,
                                     relation.nontrivial, relation.origin_mask);
            }
            validate_pending_group(group);
            relation_groups.push_back(group);
            begin = end;
        }
        std::vector<ShardFactBuffer::RankedRelation>().swap(relations);

        if (!directed_joins.empty())
        {
            std::uint64_t raw_groups = 0u, raw_ub_events = 0u, raw_directed_events = 0u;
            for (const auto &join : directed_joins)
            {
                raw_groups += join->groups.size();
                raw_ub_events += join->ub_events;
                raw_directed_events += join->directed_events;
            }
            // Name tables are shared and read only. Groups and counts stay per thread until merged
            std::vector<std::vector<PendingOrientedRelationGroup>> projected(directed_joins.size());
            std::vector<std::size_t> counts(directed_joins.size(), 0u);
            std::vector<std::exception_ptr> errors(directed_joins.size());
            const auto project = [&](std::size_t lane)
            {
                try
                {
                    auto &local_groups = projected[lane];
                    auto &local_count = counts[lane];
                    const auto &directed_join = directed_joins[lane];
                    local_groups.reserve(directed_join->groups.size());
                    for (const RawJoinedRelationGroup &raw_group : directed_join->groups)
                    {
                        // Same as above, so oriented bubbles are not filtered by the separation pair set
                        const std::uint32_t first = names.rank(raw_group.key.first);
                        const std::uint32_t second = names.rank(raw_group.key.second);
                        if (first == second)
                            continue;
                        const SignedKey projected{first, second, raw_group.key.first_reverse,
                                                  raw_group.key.second_reverse};
                        const SignedKey canonical_projected = canonical_rc(projected);
                        PendingOrientedRelationGroup group;
                        const std::uint8_t ub = raw_group.packed_masks[pending_ultrabubble];
                        const std::uint8_t canonical_directed =
                            raw_group.packed_masks[pending_canonical_directed];
                        const std::uint8_t reverse_directed =
                            raw_group.packed_masks[pending_reverse_directed];
                        if (ub != 0u)
                        {
                            add_pending_relation(group, canonical_rc(projected),
                                                 OrientedRelationKind::signed_ultrabubble,
                                                 pending_topology(ub), pending_nontrivial(ub),
                                                 raw_group.ub_origin_mask);
                            ++local_count;
                        }
                        if (canonical_directed != 0u)
                        {
                            add_pending_relation(
                                group, four_port_directed ? canonical_projected : projected,
                                OrientedRelationKind::directed_superbubble,
                                pending_topology(canonical_directed),
                                pending_nontrivial(canonical_directed),
                                raw_group.directed_kind_mask);
                            ++local_count;
                        }
                        if (reverse_directed != 0u)
                        {
                            add_pending_relation(group,
                                                 four_port_directed ? canonical_projected
                                                                    : reverse_complement(projected),
                                                 OrientedRelationKind::directed_superbubble,
                                                 pending_topology(reverse_directed),
                                                 pending_nontrivial(reverse_directed),
                                                 raw_group.directed_kind_mask);
                            ++local_count;
                        }
                        validate_pending_group(group);
                        local_groups.push_back(group);
                    }
                }
                catch (...)
                {
                    errors[lane] = std::current_exception();
                }
            };
            const auto active =
                std::max<std::size_t>(1u, std::min<std::size_t>(workers, directed_joins.size()));
            const auto project_lane = [&](std::size_t worker)
            {
                for (auto lane = worker; lane < directed_joins.size(); lane += active)
                    project(lane);
            };
            std::vector<std::thread> pool;
            try
            {
                for (std::size_t worker = 1u; worker < active; ++worker)
                    pool.emplace_back(project_lane, worker);
            }
            catch (...)
            {
                for (auto &thread : pool)
                    thread.join();
                throw;
            }
            project_lane(0u);
            for (auto &thread : pool)
                thread.join();
            for (const auto &error : errors)
                if (error)
                    std::rethrow_exception(error);
            directed_joins.clear();
            std::size_t total = relation_groups.size();
            for (std::size_t lane = 0u; lane < projected.size(); ++lane)
            {
                reserve_add(total, projected[lane].size());
                reserve_add(projected_relation_count, counts[lane]);
            }
            if (projected.size() == 1u && relation_groups.empty())
                relation_groups.swap(projected.front());
            else
            {
                relation_groups.reserve(total);
                for (auto &local : projected)
                    append(relation_groups, local);
            }
            std::sort(relation_groups.begin(), relation_groups.end(), pending_group_less);
            std::size_t out = 0u;
            for (const PendingOrientedRelationGroup &group : relation_groups)
            {
                if (out != 0u &&
                    pending_group_key(relation_groups[out - 1u]) == pending_group_key(group))
                {
                    merge_pending_group(relation_groups[out - 1u], group);
                }
                else
                {
                    relation_groups[out++] = group;
                }
            }
            relation_groups.resize(out);
            if (profile_finalize)
            {
                std::cerr << "[topview-online-directed-join] shard=" << binding.shard_index
                          << " raw_groups=" << raw_groups << " ub_events=" << raw_ub_events
                          << " directed_events=" << raw_directed_events
                          << " projected_groups=" << relation_groups.size() << '\n';
            }
        }
        log_finalize("relation_groups_reduced", projected_relation_count, relation_groups.size());
        if (shadow_four_port_details || shadow_four_port_predict || shadow_four_port_detail_hist)
        {
            std::sort(shadow_ub_details.begin(), shadow_ub_details.end(),
                      [](const ShadowUbDetail &left, const ShadowUbDetail &right)
                      {
                          if (left.key < right.key)
                              return true;
                          if (right.key < left.key)
                              return false;
                          return std::tie(left.origin, left.detail0, left.detail1, left.detail2,
                                          left.exact.first, left.exact.first_reverse,
                                          left.exact.second, left.exact.second_reverse) <
                                 std::tie(right.origin, right.detail0, right.detail1, right.detail2,
                                          right.exact.first, right.exact.first_reverse,
                                          right.exact.second, right.exact.second_reverse);
                      });
        }
        if (shadow_four_port_probe)
        {
            std::sort(shadow_probe_details.begin(), shadow_probe_details.end(),
                      [](const ShadowProbeDetail &left, const ShadowProbeDetail &right)
                      {
                          if (left.key < right.key)
                              return true;
                          if (right.key < left.key)
                              return false;
                          return std::tie(left.rejection_mask, left.kind) <
                                 std::tie(right.rejection_mask, right.kind);
                      });
        }

        if (shadow_four_port_relations || shadow_four_port_details || shadow_four_port_predict ||
            shadow_four_port_probe)
        {
            std::uint64_t ub_groups = 0u;
            std::uint64_t directed_groups = 0u;
            std::uint64_t shared_groups = 0u;
            std::uint64_t ub_only_groups = 0u;
            std::uint64_t directed_only_groups = 0u;
            std::uint64_t directed_both_sides = 0u;
            std::uint64_t directed_one_side = 0u;
            std::uint64_t mask_compatible_groups = 0u;
            std::array<std::uint64_t, 16> ub_only_origin_hist{};
            std::array<std::uint64_t, 16> shared_origin_hist{};
            std::array<std::array<std::uint64_t, 8>, 16> shared_origin_pair_hist{};
            std::array<std::array<std::uint64_t, 16>, 16> shared_kind_pair_hist{};
            for (const auto &group : relation_groups)
            {
                const std::uint8_t ub = group.packed_masks[pending_ultrabubble];
                const std::uint8_t forward = group.packed_masks[pending_canonical_directed];
                const std::uint8_t reverse = group.packed_masks[pending_reverse_directed];
                const bool has_ub = ub != 0u;
                const bool has_directed = forward != 0u || reverse != 0u;
                ub_groups += has_ub ? 1u : 0u;
                directed_groups += has_directed ? 1u : 0u;
                shared_groups += has_ub && has_directed ? 1u : 0u;
                ub_only_groups += has_ub && !has_directed ? 1u : 0u;
                directed_only_groups += !has_ub && has_directed ? 1u : 0u;
                if (has_ub)
                {
                    const std::size_t origin_mask = group.ub_origin_mask;
                    if (origin_mask >= ub_only_origin_hist.size())
                    {
                        fail("ultrabubble origin mask exceeds shadow histogram");
                    }
                    if (has_directed)
                    {
                        ++shared_origin_hist[origin_mask];
                        const std::size_t directed_origin_mask = group.directed_origin_mask;
                        if (directed_origin_mask >= shared_origin_pair_hist[origin_mask].size())
                        {
                            fail("directed origin mask exceeds shadow histogram");
                        }
                        ++shared_origin_pair_hist[origin_mask][directed_origin_mask];
                        const std::size_t directed_kind_mask = group.directed_kind_mask;
                        if (directed_kind_mask >= shared_kind_pair_hist[origin_mask].size())
                        {
                            fail("directed kind mask exceeds shadow histogram");
                        }
                        ++shared_kind_pair_hist[origin_mask][directed_kind_mask];
                    }
                    else
                    {
                        ++ub_only_origin_hist[origin_mask];
                    }
                }
                directed_both_sides += forward != 0u && reverse != 0u ? 1u : 0u;
                directed_one_side += (forward != 0u) != (reverse != 0u) ? 1u : 0u;
                if (has_ub && has_directed)
                {
                    const std::uint8_t ub_nontrivial = pending_nontrivial(ub);
                    const std::uint8_t directed_nontrivial = static_cast<std::uint8_t>(
                        pending_nontrivial(forward) | pending_nontrivial(reverse));
                    if (((ub_nontrivial & predicate_ultrabubble) != 0u) ==
                        ((directed_nontrivial & predicate_superbubble) != 0u))
                    {
                        ++mask_compatible_groups;
                    }
                }
            }
            std::cerr << "[four-port-shadow] shard=" << binding.shard_index
                      << " groups=" << relation_groups.size() << " ub=" << ub_groups
                      << " directed=" << directed_groups << " shared=" << shared_groups
                      << " ub_only=" << ub_only_groups << " directed_only=" << directed_only_groups
                      << " directed_both_sides=" << directed_both_sides
                      << " directed_one_side=" << directed_one_side
                      << " mask_compatible=" << mask_compatible_groups << '\n';
            for (std::size_t origin_mask = 0u; origin_mask != ub_only_origin_hist.size();
                 ++origin_mask)
            {
                if (ub_only_origin_hist[origin_mask] == 0u && shared_origin_hist[origin_mask] == 0u)
                {
                    continue;
                }
                std::cerr << "[four-port-origin-shadow] shard=" << binding.shard_index
                          << " origin_mask=" << origin_mask
                          << " ub_only=" << ub_only_origin_hist[origin_mask]
                          << " shared=" << shared_origin_hist[origin_mask] << '\n';
                for (std::size_t directed_origin_mask = 0u;
                     directed_origin_mask != shared_origin_pair_hist[origin_mask].size();
                     ++directed_origin_mask)
                {
                    const std::uint64_t count =
                        shared_origin_pair_hist[origin_mask][directed_origin_mask];
                    if (count == 0u)
                        continue;
                    std::cerr << "[four-port-origin-pair-shadow] shard=" << binding.shard_index
                              << " ub_origin_mask=" << origin_mask
                              << " directed_origin_mask=" << directed_origin_mask
                              << " shared=" << count << '\n';
                }
                for (std::size_t directed_kind_mask = 0u;
                     directed_kind_mask != shared_kind_pair_hist[origin_mask].size();
                     ++directed_kind_mask)
                {
                    const std::uint64_t count =
                        shared_kind_pair_hist[origin_mask][directed_kind_mask];
                    if (count == 0u)
                        continue;
                    std::cerr << "[four-port-kind-pair-shadow] shard=" << binding.shard_index
                              << " ub_origin_mask=" << origin_mask
                              << " directed_kind_mask=" << directed_kind_mask << " shared=" << count
                              << '\n';
                }
            }

            if (shadow_four_port_probe)
            {
                std::size_t probe_at = 0u;
                std::uint64_t probe_groups = 0u;
                std::uint64_t ub_only_with_probe = 0u;
                std::uint64_t ub_only_zero_rejection = 0u;
                std::uint64_t ub_only_probe_events = 0u;
                std::uint64_t printed = 0u;
                std::vector<std::pair<std::uint32_t, std::uint64_t>> hist;
                const auto bump_hist = [&](std::uint32_t mask)
                {
                    auto it = std::lower_bound(hist.begin(), hist.end(), mask,
                                               [](const auto &item, std::uint32_t value)
                                               { return item.first < value; });
                    if (it != hist.end() && it->first == mask)
                    {
                        ++it->second;
                    }
                    else
                    {
                        hist.insert(it, {mask, 1u});
                    }
                };
                for (const auto &group : relation_groups)
                {
                    const SignedKey group_key = pending_group_key(group);
                    while (probe_at != shadow_probe_details.size() &&
                           shadow_probe_details[probe_at].key < group_key)
                    {
                        ++probe_at;
                    }
                    const std::size_t begin = probe_at;
                    while (probe_at != shadow_probe_details.size() &&
                           shadow_probe_details[probe_at].key == group_key)
                    {
                        ++probe_at;
                    }
                    if (begin == probe_at)
                        continue;
                    ++probe_groups;
                    const bool has_ub = group.packed_masks[pending_ultrabubble] != 0u;
                    const bool has_directed =
                        group.packed_masks[pending_canonical_directed] != 0u ||
                        group.packed_masks[pending_reverse_directed] != 0u;
                    if (!has_ub || has_directed)
                        continue;
                    std::uint32_t rejection_or = 0u;
                    std::uint32_t zero_rejection = 0u;
                    std::uint32_t kind_mask = 0u;
                    for (std::size_t i = begin; i != probe_at; ++i)
                    {
                        rejection_or |= shadow_probe_details[i].rejection_mask;
                        zero_rejection += shadow_probe_details[i].rejection_mask == 0u ? 1u : 0u;
                        if (shadow_probe_details[i].kind < 32u)
                        {
                            kind_mask |= 1u << shadow_probe_details[i].kind;
                        }
                    }
                    ++ub_only_with_probe;
                    ub_only_zero_rejection += zero_rejection != 0u ? 1u : 0u;
                    ub_only_probe_events += probe_at - begin;
                    bump_hist(rejection_or);
                    if (printed < 64u)
                    {
                        std::cerr << "[four-port-probe-shadow] shard=" << binding.shard_index
                                  << " first_rank=" << group.first_rank
                                  << " second_rank=" << group.second_rank
                                  << " first_reverse=" << static_cast<unsigned>(group.first_reverse)
                                  << " second_reverse="
                                  << static_cast<unsigned>(group.second_reverse)
                                  << " probes=" << (probe_at - begin)
                                  << " zero_rejection=" << zero_rejection
                                  << " rejection_or=" << rejection_or << " kind_mask=" << kind_mask
                                  << '\n';
                        ++printed;
                    }
                }
                std::cerr << "[four-port-probe-summary] shard=" << binding.shard_index
                          << " probe_events=" << shadow_probe_details.size()
                          << " probe_groups=" << probe_groups
                          << " ub_only_with_probe=" << ub_only_with_probe
                          << " ub_only_zero_rejection=" << ub_only_zero_rejection
                          << " ub_only_probe_events=" << ub_only_probe_events << '\n';
                for (const auto &item : hist)
                {
                    std::cerr << "[four-port-probe-rejection-hist] shard=" << binding.shard_index
                              << " rejection_or=" << item.first << " groups=" << item.second
                              << '\n';
                }
            }

            if (shadow_four_port_predict)
            {
                const auto predicts_directed = [](const ShadowUbDetail &detail)
                {
                    switch (static_cast<haplobubble::spqr_topology::SignedRawUltrabubbleOrigin>(
                        detail.origin))
                    {
                    case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::whole_block:
                    case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::trivial:
                    case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::p_node:
                    case haplobubble::spqr_topology::SignedRawUltrabubbleOrigin::r_expansion:
                        return (static_cast<std::uint32_t>(detail.detail0) |
                                (static_cast<std::uint32_t>(detail.detail1) << 8u) |
                                (static_cast<std::uint32_t>(detail.detail2) << 16u)) == 0u;
                    }
                    return false;
                };
                std::size_t detail_at = 0u;
                std::uint64_t predicted_groups = 0u;
                std::uint64_t true_positive = 0u;
                std::uint64_t true_negative = 0u;
                std::uint64_t false_positive = 0u;
                std::uint64_t false_negative = 0u;
                std::uint64_t mismatch_printed = 0u;
                for (const auto &group : relation_groups)
                {
                    const SignedKey group_key = pending_group_key(group);
                    if (detail_at != shadow_ub_details.size() &&
                        shadow_ub_details[detail_at].key < group_key)
                    {
                        fail("four-port predictor detail key has no relation group");
                    }
                    const std::size_t detail_begin = detail_at;
                    while (detail_at != shadow_ub_details.size() &&
                           shadow_ub_details[detail_at].key == group_key)
                    {
                        ++detail_at;
                    }
                    const bool has_ub = group.packed_masks[pending_ultrabubble] != 0u;
                    if (!has_ub)
                        continue;
                    if (detail_begin == detail_at)
                    {
                        fail("four-port predictor UB group lacks detail");
                    }
                    bool predicted = false;
                    for (std::size_t i = detail_begin; i != detail_at; ++i)
                    {
                        predicted = predicted || predicts_directed(shadow_ub_details[i]);
                    }
                    const bool has_directed =
                        group.packed_masks[pending_canonical_directed] != 0u ||
                        group.packed_masks[pending_reverse_directed] != 0u;
                    predicted_groups += predicted ? 1u : 0u;
                    true_positive += predicted && has_directed ? 1u : 0u;
                    true_negative += !predicted && !has_directed ? 1u : 0u;
                    false_positive += predicted && !has_directed ? 1u : 0u;
                    false_negative += !predicted && has_directed ? 1u : 0u;
                    if (predicted != has_directed && mismatch_printed < 64u)
                    {
                        const ShadowUbDetail &detail = shadow_ub_details[detail_begin];
                        std::cerr << "[four-port-predict-mismatch] shard=" << binding.shard_index
                                  << " first_rank=" << group.first_rank
                                  << " second_rank=" << group.second_rank
                                  << " first_reverse=" << static_cast<unsigned>(group.first_reverse)
                                  << " second_reverse="
                                  << static_cast<unsigned>(group.second_reverse)
                                  << " predicted=" << (predicted ? 1u : 0u)
                                  << " directed=" << (has_directed ? 1u : 0u)
                                  << " origin=" << static_cast<unsigned>(detail.origin)
                                  << " exact_first_raw=" << detail.exact.first
                                  << " exact_second_raw=" << detail.exact.second
                                  << " exact_first_reverse="
                                  << static_cast<unsigned>(detail.exact.first_reverse)
                                  << " exact_second_reverse="
                                  << static_cast<unsigned>(detail.exact.second_reverse)
                                  << " detail0=" << static_cast<unsigned>(detail.detail0)
                                  << " detail1=" << static_cast<unsigned>(detail.detail1)
                                  << " detail2=" << static_cast<unsigned>(detail.detail2) << '\n';
                        ++mismatch_printed;
                    }
                }
                if (detail_at != shadow_ub_details.size())
                {
                    fail("four-port predictor detail tail has no relation group");
                }
                std::cerr << "[four-port-predict-shadow] shard=" << binding.shard_index
                          << " ub=" << ub_groups << " directed=" << directed_groups
                          << " predicted=" << predicted_groups << " tp=" << true_positive
                          << " tn=" << true_negative << " fp=" << false_positive
                          << " fn=" << false_negative << '\n';
            }

            if (shadow_four_port_detail_hist)
            {
                std::size_t detail_at = 0u;
                std::unordered_map<std::uint32_t, std::array<std::uint64_t, 2>> hist;
                for (const auto &group : relation_groups)
                {
                    const SignedKey group_key = pending_group_key(group);
                    if (detail_at != shadow_ub_details.size() &&
                        shadow_ub_details[detail_at].key < group_key)
                    {
                        fail("four-port detail hist key has no relation group");
                    }
                    const std::size_t detail_begin = detail_at;
                    while (detail_at != shadow_ub_details.size() &&
                           shadow_ub_details[detail_at].key == group_key)
                    {
                        ++detail_at;
                    }
                    const std::uint8_t ub = group.packed_masks[pending_ultrabubble];
                    if (ub == 0u)
                        continue;
                    if (detail_begin == detail_at)
                    {
                        fail("four-port detail hist UB group lacks detail");
                    }
                    const bool has_directed =
                        group.packed_masks[pending_canonical_directed] != 0u ||
                        group.packed_masks[pending_reverse_directed] != 0u;
                    const std::size_t bucket = has_directed ? 0u : 1u;
                    for (std::size_t i = detail_begin; i != detail_at; ++i)
                    {
                        const ShadowUbDetail &detail = shadow_ub_details[i];
                        const std::uint32_t key =
                            static_cast<std::uint32_t>(detail.origin) |
                            (static_cast<std::uint32_t>(detail.detail0) << 8u) |
                            (static_cast<std::uint32_t>(detail.detail1) << 16u) |
                            (static_cast<std::uint32_t>(detail.detail2) << 24u);
                        ++hist[key][bucket];
                    }
                }
                if (detail_at != shadow_ub_details.size())
                {
                    fail("four-port detail hist tail has no relation group");
                }
                std::vector<std::pair<std::uint32_t, std::array<std::uint64_t, 2>>> ordered(
                    hist.begin(), hist.end());
                std::sort(ordered.begin(), ordered.end(),
                          [](const auto &left, const auto &right)
                          {
                              const auto total_left = left.second[0] + left.second[1];
                              const auto total_right = right.second[0] + right.second[1];
                              if (total_left != total_right)
                              {
                                  return total_left > total_right;
                              }
                              return left.first < right.first;
                          });
                std::uint64_t printed = 0u;
                for (const auto &item : ordered)
                {
                    if (printed++ >= 256u)
                        break;
                    const std::uint32_t key = item.first;
                    std::cerr << "[four-port-detail-hist] shard=" << binding.shard_index
                              << " origin=" << static_cast<unsigned>(key & 0xffu)
                              << " detail0=" << static_cast<unsigned>((key >> 8u) & 0xffu)
                              << " detail1=" << static_cast<unsigned>((key >> 16u) & 0xffu)
                              << " detail2=" << static_cast<unsigned>((key >> 24u) & 0xffu)
                              << " shared_events=" << item.second[0]
                              << " ub_only_events=" << item.second[1] << '\n';
                }
            }

            if (shadow_four_port_details)
            {
                std::size_t detail_at = 0u;
                std::uint64_t detail_groups = 0u;
                std::uint64_t detail_events = 0u;
                for (const auto &group : relation_groups)
                {
                    const SignedKey group_key = pending_group_key(group);
                    if (detail_at != shadow_ub_details.size() &&
                        shadow_ub_details[detail_at].key < group_key)
                    {
                        fail("shadow UB detail key has no relation group");
                    }
                    const std::size_t detail_begin = detail_at;
                    while (detail_at != shadow_ub_details.size() &&
                           shadow_ub_details[detail_at].key == group_key)
                    {
                        ++detail_at;
                    }
                    const std::uint8_t ub = group.packed_masks[pending_ultrabubble];
                    const bool has_directed =
                        group.packed_masks[pending_canonical_directed] != 0u ||
                        group.packed_masks[pending_reverse_directed] != 0u;
                    if (ub == 0u || has_directed)
                        continue;
                    if (detail_begin == detail_at)
                    {
                        fail("UB-only relation group lacks shadow detail");
                    }
                    ++detail_groups;
                    std::uint64_t ordinal = 0u;
                    for (std::size_t i = detail_begin; i != detail_at; ++i)
                    {
                        const ShadowUbDetail &detail = shadow_ub_details[i];
                        std::cerr << "[four-port-detail-shadow] shard=" << binding.shard_index
                                  << " first_rank=" << group.first_rank
                                  << " second_rank=" << group.second_rank
                                  << " first_reverse=" << static_cast<unsigned>(group.first_reverse)
                                  << " second_reverse="
                                  << static_cast<unsigned>(group.second_reverse)
                                  << " ub_topology=" << static_cast<unsigned>(pending_topology(ub))
                                  << " ub_nontrivial="
                                  << static_cast<unsigned>(pending_nontrivial(ub))
                                  << " origin=" << static_cast<unsigned>(detail.origin)
                                  << " exact_first_raw=" << detail.exact.first
                                  << " exact_second_raw=" << detail.exact.second
                                  << " exact_first_reverse="
                                  << static_cast<unsigned>(detail.exact.first_reverse)
                                  << " exact_second_reverse="
                                  << static_cast<unsigned>(detail.exact.second_reverse)
                                  << " detail0=" << static_cast<unsigned>(detail.detail0)
                                  << " detail1=" << static_cast<unsigned>(detail.detail1)
                                  << " detail2=" << static_cast<unsigned>(detail.detail2)
                                  << " event=" << ordinal++ << '\n';
                        ++detail_events;
                    }
                }
                if (detail_at != shadow_ub_details.size())
                {
                    fail("shadow UB detail tail has no relation group");
                }
                std::cerr << "[four-port-detail-summary] shard=" << binding.shard_index
                          << " groups=" << detail_groups << " events=" << detail_events << '\n';
            }
        }
        std::vector<ShadowUbDetail>().swap(shadow_ub_details);

        // Name ranks are dense in [0, C), with C the name count, so mark them in a bitmap instead of sorting millions
        if (names.canonical_name_count >= invalid_id)
        {
            fail("canonical namespace exceeds TOPVIEW atom id space");
        }
        std::uint64_t rank_occurrences =
            checked_add(2ull * pairs.size(), 3ull * query_small_s3.size(), "rank count overflow");
        rank_occurrences =
            checked_add(rank_occurrences, 2ull * relation_groups.size(), "rank count overflow");
        for (const auto &clique : cliques)
            rank_occurrences =
                checked_add(rank_occurrences, clique.endpoints(ranked_clique_endpoints).size(),
                            "rank count overflow");
        const bool sparse_ranks = rank_occurrences <= names.canonical_name_count / 32u;
        const bool compact_atoms = binding.query_rank_endpoints && !sparse_ranks &&
                                   names.canonical_name_count == names.global_node_count;
        std::vector<std::uint32_t> used_ranks;
        std::vector<std::uint8_t> used_rank_marks;
        std::vector<std::uint64_t> rank_bits;
        std::size_t distinct_ranks = 0u;
        if (sparse_ranks)
            used_ranks.reserve(native_size(rank_occurrences));
        else if (compact_atoms)
            rank_bits.resize((names.canonical_name_count + 63u) / 64u);
        else
            used_rank_marks.resize(native_size(names.canonical_name_count), 0u);
        const auto mark_rank = [&](std::uint32_t rank)
        {
            if (rank >= names.canonical_name_count)
            {
                fail("used atom rank is outside canonical namespace");
            }
            if (sparse_ranks)
                used_ranks.push_back(rank);
            else if (compact_atoms)
            {
                auto &word = rank_bits[rank / 64u];
                const auto bit = std::uint64_t{1} << (rank % 64u);
                distinct_ranks += (word & bit) == 0u;
                word |= bit;
            }
            else
                used_rank_marks[rank] = 1u;
        };
        for (const auto &pair : pairs)
        {
            mark_rank(pair.first);
            mark_rank(pair.second);
        }
        for (const auto &small : query_small_s3)
            for (auto rank : small.ranks)
                mark_rank(rank);
        for (const auto &clique : cliques)
        {
            for (const std::uint32_t rank : clique.endpoints(ranked_clique_endpoints))
                mark_rank(rank);
        }
        for (const auto &group : relation_groups)
        {
            mark_rank(group.first_rank);
            mark_rank(group.second_rank);
        }
        if (sparse_ranks)
        {
            std::sort(used_ranks.begin(), used_ranks.end());
            used_ranks.erase(std::unique(used_ranks.begin(), used_ranks.end()), used_ranks.end());
        }
        else if (compact_atoms)
        {
            used_ranks.reserve(distinct_ranks);
            for (std::size_t w = 0; w < rank_bits.size(); ++w)
            {
                auto bits = rank_bits[w];
                while (bits)
                {
                    used_ranks.push_back(
                        static_cast<std::uint32_t>(w * 64u + __builtin_ctzll(bits)));
                    bits &= bits - 1u;
                }
            }
        }
        else
        {
            used_ranks.reserve(used_rank_marks.size());
            for (std::uint64_t rank = 0u; rank != names.canonical_name_count; ++rank)
            {
                if (used_rank_marks[native_size(rank)] != 0u)
                {
                    used_ranks.push_back(static_cast<std::uint32_t>(rank));
                }
            }
        }
        std::vector<std::uint8_t>().swap(used_rank_marks);
        log_finalize("used_ranks_ready", used_ranks.size());

        TopViewData result;
        if (signed_mode)
            result.capabilities |= query_signed_endpoints_capability;
        result.query_rank_endpoints = binding.query_rank_endpoints;
        result.query_small_s3 = std::move(query_small_s3);
        result.shard_index = binding.shard_index;
        result.shard_offset = 0u;
        result.shard_size = 0u;
        result.global_node_count = names.global_node_count;
        result.shard_node_count = binding.shard_node_count;
        result.canonical_name_count = names.canonical_name_count;
        result.global_pair_begin = 0u;
        result.global_clique_begin = 0u;
        result.global_relation_begin = 0u;
        result.node_namespace_fingerprint = names.node_namespace_fingerprint;

        std::unique_ptr<AtomLookup> local_by_rank;
        if (!result.query_rank_endpoints)
            local_by_rank = std::make_unique<AtomLookup>(used_ranks, names.canonical_name_count);
        const auto endpoint_id = [&](std::uint32_t rank)
        {
            if (rank >= names.canonical_name_count)
                fail("endpoint rank outside namespace");
            return result.query_rank_endpoints ? rank : local_by_rank->at(rank);
        };
        if (compact_atoms)
        {
            result.query_atom_authority = names.storage_;
            result.query_rank_membership = std::move(rank_bits);
            result.query_atom_ranks = std::move(used_ranks);
        }
        else
            result.atoms.reserve(used_ranks.size());
        // Start with no alias lists. Switch to real lists at the first name shared by several nodes
        result.capabilities |= implicit_singleton_aliases_capability;
        if (!compact_atoms)
            for (std::uint32_t rank : used_ranks)
            {
                if (rank >= names.canonical_name_count || result.atoms.size() >= invalid_id)
                {
                    fail("atom rank is outside namespace");
                }
                const std::uint32_t local = static_cast<std::uint32_t>(result.atoms.size());
                if (local_by_rank && local_by_rank->at(rank) != local)
                    fail("atom lookup is not lexical");
                const auto aliases = names.aliases(rank);
                if (result.implicit_singleton_aliases() && aliases.size != 1u)
                {
                    result.capabilities &= ~implicit_singleton_aliases_capability;
                    result.alias_offsets.reserve(used_ranks.size() + 1u);
                    result.alias_raws.reserve(result.atoms.size());
                    result.alias_offsets.push_back(0u);
                    for (const auto &previous : result.atoms)
                    {
                        result.alias_raws.push_back(previous.representative_global_raw);
                        result.alias_offsets.push_back(result.alias_raws.size());
                    }
                }
                result.atoms.push_back({rank, 0u, aliases.at(0u)});
                if (names.rank(aliases.at(0u)) != rank)
                    fail("canonical representative binding mismatch");
                if (!result.implicit_singleton_aliases())
                {
                    for (std::uint64_t i = 0u; i != aliases.size; ++i)
                    {
                        const auto raw = aliases.at(i);
                        if (names.rank(raw) != rank || (i && aliases.at(i - 1u) >= raw))
                            fail("canonical alias binding mismatch");
                        result.alias_raws.push_back(raw);
                    }
                    result.alias_offsets.push_back(result.alias_raws.size());
                }
            }
        log_finalize("atoms_ready", result.atom_count(), result.logical_alias_count());
        std::vector<std::uint32_t>().swap(used_ranks);

        // Merge repeated pairs and OR their masks while ids are still small local ranks
        // This runs before the final records are built, and local_by_rank keeps the order
        const bool local_factor_reduction =
            std::getenv("BF_DISABLE_LOCAL_FACTOR_REDUCTION") == nullptr;
        if (local_factor_reduction)
        {
            std::sort(pairs.begin(), pairs.end(), [](const auto &a, const auto &b)
                      { return std::tie(a.first, a.second) < std::tie(b.first, b.second); });
            std::size_t out = 0u;
            for (const auto &pair : pairs)
            {
                if (out && pairs[out - 1u].first == pair.first &&
                    pairs[out - 1u].second == pair.second)
                {
                    pairs[out - 1u].topology |= pair.topology;
                    pairs[out - 1u].nontrivial |= pair.nontrivial;
                    pairs[out - 1u].combos |= pair.combos;
                    pairs[out - 1u].two_sep_combos |= pair.two_sep_combos;
                }
                else
                {
                    pairs[out++] = pair;
                }
            }
            pairs.resize(out);
            result.pair_factors.reserve(out);
        }
        for (const auto &source : pairs)
        {
            const std::uint32_t first = endpoint_id(source.first);
            const std::uint32_t second = endpoint_id(source.second);
            if (first == second)
                continue;
            // Flags with signed endpoints. Bits 0 to 7 hold snarl side combinations, bits 8 to 11 the 2sep ones
            result.pair_factors.push_back(
                {first, second, source.topology, source.nontrivial,
                 static_cast<std::uint16_t>(source.combos |
                                            (static_cast<unsigned>(source.two_sep_combos & 15u)
                                             << haplobubble::signed_endpoints::pair_two_sep_shift)),
                 0u});
        }
        if (!local_factor_reduction)
        {
            std::sort(result.pair_factors.begin(), result.pair_factors.end(),
                      [](const PairFactorRecord &left, const PairFactorRecord &right)
                      {
                          return std::tie(left.first_atom, left.second_atom) <
                                 std::tie(right.first_atom, right.second_atom);
                      });
            std::size_t pair_out = 0;
            for (const PairFactorRecord &pair : result.pair_factors)
            {
                if (pair_out != 0u &&
                    result.pair_factors[pair_out - 1u].first_atom == pair.first_atom &&
                    result.pair_factors[pair_out - 1u].second_atom == pair.second_atom)
                {
                    auto &previous = result.pair_factors[pair_out - 1u];
                    previous.topology_mask =
                        static_cast<std::uint8_t>(previous.topology_mask | pair.topology_mask);
                    previous.nontrivial_mask =
                        static_cast<std::uint8_t>(previous.nontrivial_mask | pair.nontrivial_mask);
                    previous.flags = static_cast<std::uint16_t>(previous.flags | pair.flags);
                }
                else
                {
                    result.pair_factors[pair_out++] = pair;
                }
            }
            result.pair_factors.resize(pair_out);
        }
        std::vector<ShardFactBuffer::RankedPair>().swap(pairs);
        log_finalize("pair_factors_ready", result.pair_factors.size());

        const std::size_t clique_endpoint_total = ranked_clique_endpoints.size();
        const std::size_t clique_exception_total = ranked_clique_exceptions.size();
        if (!result.query_rank_endpoints)
            for (std::uint32_t &rank : ranked_clique_endpoints)
                rank = endpoint_id(rank);
        if (result.query_rank_endpoints && cliques.size() < invalid_id)
            for (std::uint32_t i = 0; i != cliques.size(); ++i)
                cliques[i].storage_ordinal = i;
        // With signed endpoints, signs are part of the clique key and unsigned cliques sort first
        const auto signed_tail = [&](const ShardFactBuffer::RankedClique &left,
                                     const ShardFactBuffer::RankedClique &right) noexcept
        {
            if (left.signed_endpoints != right.signed_endpoints)
                return left.signed_endpoints < right.signed_endpoints ? -1 : 1;
            if (!left.signed_endpoints)
                return 0;
            const auto *l = ranked_clique_signs.data() + left.endpoints_begin;
            const auto *r = ranked_clique_signs.data() + right.endpoints_begin;
            for (std::uint32_t i = 0; i != left.endpoints_count; ++i)
                if (l[i] != r[i])
                    return l[i] < r[i] ? -1 : 1;
            return 0;
        };
        const auto same_clique_key = [&](const ShardFactBuffer::RankedClique &left,
                                         const ShardFactBuffer::RankedClique &right) noexcept
        {
            return left.endpoints(ranked_clique_endpoints) ==
                       right.endpoints(ranked_clique_endpoints) &&
                   (!signed_mode || signed_tail(left, right) == 0);
        };
        std::sort(cliques.begin(), cliques.end(),
                  [&](const ShardFactBuffer::RankedClique &left,
                      const ShardFactBuffer::RankedClique &right) noexcept
                  {
                      const auto left_endpoints = left.endpoints(ranked_clique_endpoints);
                      const auto right_endpoints = right.endpoints(ranked_clique_endpoints);
                      const auto mismatch =
                          std::mismatch(left_endpoints.begin(), left_endpoints.end(),
                                        right_endpoints.begin(), right_endpoints.end());
                      if (mismatch.first != left_endpoints.end() &&
                          mismatch.second != right_endpoints.end())
                          return *mismatch.first < *mismatch.second;
                      if (left_endpoints.size() != right_endpoints.size())
                          return left_endpoints.size() < right_endpoints.size();
                      return signed_mode && signed_tail(left, right) < 0;
                  });
        result.cliques.reserve(cliques.size());
        bool borrow_clique_arenas = result.query_rank_endpoints && local_factor_reduction &&
                                    !cliques.empty() && cliques.size() < invalid_id;
        if (borrow_clique_arenas)
        {
            for (std::size_t i = 1; i != cliques.size(); ++i)
                if (same_clique_key(cliques[i - 1u], cliques[i]))
                {
                    borrow_clique_arenas = false;
                    break;
                }
        }
        if (borrow_clique_arenas)
        {
            result.query_clique_storage_order.resize(cliques.size());
            for (std::uint32_t i = 0; i != cliques.size(); ++i)
            {
                const auto &source = cliques[i];
                result.query_clique_storage_order.at(source.storage_ordinal) = i;
                CliqueFactorRecord header;
                header.endpoints_begin = source.endpoints_begin;
                header.exceptions_begin = source.exceptions_begin;
                header.endpoints_count = source.endpoints_count;
                header.exceptions_count = source.exceptions_count;
                header.topology_mask = source.topology;
                header.nontrivial_mask = source.nontrivial;
                header.flags = clique_header_flag(source.signed_endpoints);
                result.cliques.push_back(header);
            }
            result.clique_endpoints = std::move(ranked_clique_endpoints);
            result.clique_exceptions = std::move(ranked_clique_exceptions);
            result.query_clique_endpoint_signs = std::move(ranked_clique_signs);
        }
        else
        {
            result.clique_endpoints.reserve(clique_endpoint_total);
            result.clique_exceptions.reserve(clique_exception_total);
            if (!ranked_clique_signs.empty())
                result.query_clique_endpoint_signs.reserve(clique_endpoint_total);
        }

        const auto effective_ranked_clique_topology =
            [&](const ShardFactBuffer::RankedClique &clique, std::uint32_t first,
                std::uint32_t second, std::uint8_t *nontrivial)
        {
            const auto exceptions = clique.exceptions(ranked_clique_exceptions);
            const auto found =
                std::lower_bound(exceptions.begin(), exceptions.end(), std::pair{first, second},
                                 [](const CliqueExceptionRecord &value,
                                    const std::pair<std::uint32_t, std::uint32_t> &key) {
                                     return std::pair{value.first_index, value.second_index} < key;
                                 });
            if (found == exceptions.end() || found->first_index != first ||
                found->second_index != second)
            {
                *nontrivial = clique.nontrivial;
                return clique.topology;
            }
            *nontrivial = found->nontrivial_mask;
            return found->topology_override == topology_mask_inherit ? clique.topology
                                                                     : found->topology_override;
        };

        std::vector<std::pair<std::uint32_t, std::uint32_t>> keys;
        std::vector<CliqueExceptionRecord> merged_exceptions;
        // Copies have the same endpoints and sides. A pair counts as a side only exception when every copy says so
        const auto side_only_in = [&](const ShardFactBuffer::RankedClique &clique,
                                      std::uint32_t first, std::uint32_t second)
        {
            if (clique.signed_endpoints != 2u)
                return false;
            const auto exceptions = clique.exceptions(ranked_clique_exceptions);
            const auto found =
                std::lower_bound(exceptions.begin(), exceptions.end(), std::pair{first, second},
                                 [](const CliqueExceptionRecord &value,
                                    const std::pair<std::uint32_t, std::uint32_t> &key) {
                                     return std::pair{value.first_index, value.second_index} < key;
                                 });
            return found != exceptions.end() && found->first_index == first &&
                   found->second_index == second && (found->flags & exception_side_only_flag) != 0u;
        };
        const auto emit_ranked_clique_group = [&](std::size_t begin, std::size_t end)
        {
            const auto merged_endpoints = cliques[begin].endpoints(ranked_clique_endpoints);
            if (!ranked_clique_signs.empty())
            {
                const auto *signs = ranked_clique_signs.data() + cliques[begin].endpoints_begin;
                result.query_clique_endpoint_signs.insert(result.query_clique_endpoint_signs.end(),
                                                          signs,
                                                          signs + cliques[begin].endpoints_count);
            }
            const std::uint16_t signed_flag = clique_header_flag(cliques[begin].signed_endpoints);
            // Only one source and it is already reduced, so just copy it
            if (local_factor_reduction && end == begin + 1u)
            {
                const auto &source = cliques[begin];
                const auto exceptions = source.exceptions(ranked_clique_exceptions);
                CliqueFactorRecord header;
                header.endpoints_begin = result.clique_endpoints.size();
                header.exceptions_begin = result.clique_exceptions.size();
                header.endpoints_count = source.endpoints_count;
                header.exceptions_count = source.exceptions_count;
                header.topology_mask = source.topology;
                header.nontrivial_mask = source.nontrivial;
                header.flags = signed_flag;
                result.clique_endpoints.insert(result.clique_endpoints.end(),
                                               merged_endpoints.begin(), merged_endpoints.end());
                result.clique_exceptions.insert(result.clique_exceptions.end(), exceptions.begin(),
                                                exceptions.end());
                result.cliques.push_back(header);
                return;
            }
            std::uint8_t merged_topology = 0u;
            std::uint8_t merged_nontrivial = 0u;
            keys.clear();
            for (std::size_t i = begin; i != end; ++i)
            {
                merged_topology = static_cast<std::uint8_t>(merged_topology | cliques[i].topology);
                merged_nontrivial =
                    static_cast<std::uint8_t>(merged_nontrivial | cliques[i].nontrivial);
                const auto exceptions = cliques[i].exceptions(ranked_clique_exceptions);
                if (exceptions.size() > std::numeric_limits<std::size_t>::max() - keys.size())
                {
                    fail("TOPVIEW clique merge key reserve overflow");
                }
                keys.reserve(keys.size() + exceptions.size());
                for (const auto &exception : exceptions)
                {
                    keys.emplace_back(exception.first_index, exception.second_index);
                }
            }
            std::sort(keys.begin(), keys.end());
            keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

            merged_exceptions.clear();
            merged_exceptions.reserve(keys.size());
            for (const auto &key : keys)
            {
                std::uint8_t topology = 0u;
                std::uint8_t nontrivial = 0u;
                for (std::size_t i = begin; i != end; ++i)
                {
                    std::uint8_t local_nontrivial = 0u;
                    topology = static_cast<std::uint8_t>(
                        topology | effective_ranked_clique_topology(cliques[i], key.first,
                                                                    key.second, &local_nontrivial));
                    nontrivial = static_cast<std::uint8_t>(nontrivial | local_nontrivial);
                }
                bool side_only = cliques[begin].signed_endpoints == 2u;
                for (std::size_t i = begin; side_only && i != end; ++i)
                    side_only = side_only_in(cliques[i], key.first, key.second);
                if (side_only)
                {
                    merged_exceptions.push_back({key.first, key.second, topology_mask_inherit,
                                                 merged_nontrivial, exception_side_only_flag});
                }
                else if (topology != merged_topology || nontrivial != merged_nontrivial)
                {
                    merged_exceptions.push_back({key.first, key.second, topology, nontrivial, 0u});
                }
            }

            CliqueFactorRecord header;
            header.endpoints_begin = result.clique_endpoints.size();
            header.exceptions_begin = result.clique_exceptions.size();
            header.endpoints_count = static_cast<std::uint32_t>(merged_endpoints.size());
            header.exceptions_count = static_cast<std::uint32_t>(merged_exceptions.size());
            header.topology_mask = merged_topology;
            header.nontrivial_mask = merged_nontrivial;
            header.flags = signed_flag;
            result.clique_endpoints.insert(result.clique_endpoints.end(), merged_endpoints.begin(),
                                           merged_endpoints.end());
            result.clique_exceptions.insert(result.clique_exceptions.end(),
                                            merged_exceptions.begin(), merged_exceptions.end());
            result.cliques.push_back(header);
        };
        for (std::size_t begin = 0; !borrow_clique_arenas && begin != cliques.size();)
        {
            std::size_t end = begin + 1u;
            while (end != cliques.size() && same_clique_key(cliques[begin], cliques[end]))
            {
                ++end;
            }
            emit_ranked_clique_group(begin, end);
            begin = end;
        }
        log_finalize("cliques_ready", result.cliques.size(), result.clique_exceptions.size());

        result.pending_oriented_groups = std::move(relation_groups);
        log_finalize("relation_groups_ready", result.pending_oriented_groups.size());
        // Relation counts are filled in later, once the reverse complement groups of all index parts are merged
        return result;
    }

    static std::vector<TopViewData> finalize_top_view_catalogue_binding(
        const std::vector<spqr_partition_index::ShardDescriptor> &descriptors,
        std::vector<TopViewData> &&reduced_shards, bool logical_unbound)
    {
        if (reduced_shards.size() != descriptors.size())
            fail("TOPVIEW/native shard catalogue size mismatch");
        std::sort(reduced_shards.begin(), reduced_shards.end(),
                  [](const TopViewData &left, const TopViewData &right)
                  { return left.shard_index < right.shard_index; });
        if (!reduced_shards.empty())
        {
            const TopViewData &first = reduced_shards.front();
            for (const TopViewData &data : reduced_shards)
            {
                if (data.global_node_count != first.global_node_count ||
                    data.canonical_name_count != first.canonical_name_count ||
                    data.node_namespace_fingerprint != first.node_namespace_fingerprint ||
                    ((data.capabilities ^ first.capabilities) &
                     ~implicit_singleton_aliases_capability) != 0)
                {
                    fail("TOPVIEW shards use mixed canonical namespaces");
                }
            }
        }

        struct GlobalRelationGroup
        {
            PendingOrientedRelationGroup group{};
            std::uint64_t shard = invalid_u64;
            std::size_t position = 0u;
        };
        const bool profile_finalize = profile_topview_finalize();
        const auto relation_begin = profile_finalize ? std::chrono::steady_clock::now()
                                                     : std::chrono::steady_clock::time_point{};
        std::size_t total_groups = 0u;
        for (const TopViewData &data : reduced_shards)
        {
            if (data.pending_oriented_groups.size() >
                    std::numeric_limits<std::size_t>::max() - total_groups ||
                data.oriented_relations.size() > std::numeric_limits<std::size_t>::max() -
                                                     total_groups -
                                                     data.pending_oriented_groups.size())
            {
                fail("global oriented relation group reserve overflow");
            }
            total_groups += data.pending_oriented_groups.size();
            total_groups += data.oriented_relations.size();
        }
        // The groups of each index part are already sorted, so merge them as they are, with no second sort
        for (std::uint64_t shard = 0; shard != reduced_shards.size(); ++shard)
        {
            TopViewData &data = reduced_shards[native_size(shard)];
            if (data.shard_index != shard)
                fail("TOPVIEW shard catalogue is not contiguous");
            for (const PendingOrientedRelationGroup &group : data.pending_oriented_groups)
            {
                validate_pending_group(group);
                if (group.first_rank >= data.canonical_name_count ||
                    group.second_rank >= data.canonical_name_count)
                {
                    fail("pending relation rank is outside canonical namespace");
                }
            }
            // Callers may also pass relation records that are already grouped
            for (const OrientedRelationRecord &relation : data.oriented_relations)
            {
                if (relation.first_atom >= data.endpoint_domain_size() ||
                    relation.second_atom >= data.endpoint_domain_size() ||
                    relation.first_reverse > 1u || relation.second_reverse > 1u ||
                    relation.reserved != 0u ||
                    !valid_topology_masks(relation.topology_mask, relation.nontrivial_mask))
                {
                    fail("temporary relation is invalid");
                }
                const std::uint8_t expected_flags =
                    relation.kind == OrientedRelationKind::directed_superbubble
                        ? oriented_relation_ordered_flag
                        : 0u;
                if (relation.flags != expected_flags)
                {
                    fail("temporary relation flags are invalid");
                }
                PendingOrientedRelationGroup group;
                add_pending_relation(group,
                                     {data.query_rank_endpoints
                                          ? relation.first_atom
                                          : data.atoms[relation.first_atom].canonical_name_rank,
                                      data.query_rank_endpoints
                                          ? relation.second_atom
                                          : data.atoms[relation.second_atom].canonical_name_rank,
                                      relation.first_reverse, relation.second_reverse},
                                     relation.kind, relation.topology_mask,
                                     relation.nontrivial_mask);
                validate_pending_group(group);
                data.pending_oriented_groups.push_back(group);
            }
            std::vector<OrientedRelationRecord>().swap(data.oriented_relations);
            std::vector<std::uint64_t>().swap(data.oriented_rc_order);
            if (!std::is_sorted(data.pending_oriented_groups.begin(),
                                data.pending_oriented_groups.end(), pending_group_less))
            {
                std::sort(data.pending_oriented_groups.begin(), data.pending_oriented_groups.end(),
                          pending_group_less);
            }
        }
        if (profile_finalize)
        {
            std::cerr << "[topview-global-relations] phase=groups_collected"
                      << " seconds=" << seconds_since(relation_begin) << " groups=" << total_groups
                      << '\n';
        }
        const auto later_group =
            [](const GlobalRelationGroup &left, const GlobalRelationGroup &right)
        {
            if (pending_group_less(right.group, left.group))
                return true;
            if (pending_group_less(left.group, right.group))
                return false;
            return left.shard > right.shard;
        };
        std::priority_queue<GlobalRelationGroup, std::vector<GlobalRelationGroup>,
                            decltype(later_group)>
            relation_groups(later_group);
        for (std::size_t shard = 0; shard != reduced_shards.size(); ++shard)
        {
            const auto &groups = reduced_shards[shard].pending_oriented_groups;
            if (!groups.empty())
                relation_groups.push({groups.front(), shard, 0u});
        }
        const auto take_group = [&]()
        {
            const GlobalRelationGroup current = relation_groups.top();
            relation_groups.pop();
            auto &input = reduced_shards[native_size(current.shard)].pending_oriented_groups;
            const auto next = current.position + 1u;
            if (next < input.size())
            {
                relation_groups.push({input[next], current.shard, next});
            }
            else
            {
                std::vector<PendingOrientedRelationGroup>().swap(input);
            }
            return current;
        };
        if (profile_finalize)
        {
            std::cerr << "[topview-global-relations] phase=groups_sorted"
                      << " seconds=" << seconds_since(relation_begin) << " groups=" << total_groups
                      << '\n';
        }
        // Dense index parts get a lookup array, and sparse ones keep binary search (less memory)
        std::vector<std::vector<std::uint32_t>> atom_indices(reduced_shards.size());
        for (std::size_t shard = 0; shard != reduced_shards.size(); ++shard)
        {
            const auto &data = reduced_shards[shard];
            if (data.query_rank_endpoints)
                continue;
            if (data.pending_oriented_groups.size() < data.atoms.size() / 4u ||
                data.atoms.empty() || data.canonical_name_count > data.atoms.size() * 2u)
                continue;
            auto &index = atom_indices[shard];
            index.assign(native_size(data.canonical_name_count), invalid_id);
            for (std::size_t i = 0; i != data.atoms.size(); ++i)
            {
                const auto rank = data.atoms[i].canonical_name_rank;
                if (rank >= index.size() || i >= invalid_id ||
                    (i != 0u && data.atoms[i - 1u].canonical_name_rank >= rank))
                    fail("relation owner atom ranks are invalid");
                index[rank] = static_cast<std::uint32_t>(i);
            }
        }
        const auto local_atom = [&](std::uint64_t owner, std::uint32_t rank)
        {
            const auto &data = reduced_shards[native_size(owner)];
            if (data.query_rank_endpoints)
            {
                if (rank >= data.canonical_name_count)
                    fail("relation rank outside namespace");
                return rank; // membership is checked later
            }
            const auto &index = atom_indices[native_size(owner)];
            if (!index.empty())
            {
                if (rank >= index.size() || index[rank] == invalid_id)
                    fail("relation owner does not contain its endpoint atom");
                return index[rank];
            }
            const auto found = std::lower_bound(data.atoms.begin(), data.atoms.end(), rank,
                                                [](const AtomRecord &atom, std::uint32_t value)
                                                { return atom.canonical_name_rank < value; });
            if (found == data.atoms.end() || found->canonical_name_rank != rank)
            {
                fail("relation owner does not contain its endpoint atom");
            }
            return static_cast<std::uint32_t>(found - data.atoms.begin());
        };
        while (!relation_groups.empty())
        {
            const auto first = take_group();
            PendingOrientedRelationGroup merged = first.group;
            const SignedKey group_key = pending_group_key(merged);
            std::uint64_t owner = first.shard;
            while (!relation_groups.empty() &&
                   pending_group_key(relation_groups.top().group) == group_key)
            {
                const auto next = take_group();
                merge_pending_group(merged, next.group);
                owner = std::min(owner, next.shard);
            }
            validate_pending_group(merged);
            if (owner >= reduced_shards.size())
            {
                fail("pending relation owner is outside shard catalogue");
            }

            const SignedKey reverse_key = reverse_complement(group_key);
            const std::uint8_t ub_packed = merged.packed_masks[pending_ultrabubble];
            const std::uint8_t first_packed = merged.packed_masks[pending_canonical_directed];
            const std::uint8_t reverse_packed = merged.packed_masks[pending_reverse_directed];
            const bool has_ub = ub_packed != 0u;
            const bool has_first = first_packed != 0u;
            const bool has_reverse = reverse_packed != 0u;
            const std::uint8_t ub_topology = pending_topology(ub_packed);
            const std::uint8_t ub_nontrivial = pending_nontrivial(ub_packed);
            const std::uint8_t first_topology = pending_topology(first_packed);
            const std::uint8_t first_nontrivial = pending_nontrivial(first_packed);
            const std::uint8_t reverse_topology = pending_topology(reverse_packed);
            const std::uint8_t reverse_nontrivial = pending_nontrivial(reverse_packed);

            const auto emit = [&](const SignedKey &key, OrientedRelationKind kind,
                                  std::uint8_t topology, std::uint8_t nontrivial)
            {
                TopViewData &target = reduced_shards[native_size(owner)];
                OrientedRelationRecord output;
                output.first_atom = local_atom(owner, key.first);
                output.second_atom = local_atom(owner, key.second);
                output.first_reverse = key.first_reverse;
                output.second_reverse = key.second_reverse;
                output.kind = kind;
                output.topology_mask = topology;
                output.nontrivial_mask = nontrivial;
                if (kind == OrientedRelationKind::directed_superbubble)
                    output.flags = oriented_relation_ordered_flag;
                target.oriented_relations.push_back(output);
            };
            constexpr std::uint8_t ub_bits =
                static_cast<std::uint8_t>(predicate_snarl | predicate_ultrabubble);
            constexpr std::uint8_t paired_bits = static_cast<std::uint8_t>(
                predicate_snarl | predicate_superbubble | predicate_ultrabubble);
            if (has_first && has_reverse)
            {
                std::uint8_t nontrivial = ub_nontrivial;
                if (first_nontrivial != 0u || reverse_nontrivial != 0u)
                {
                    nontrivial = static_cast<std::uint8_t>(nontrivial | paired_bits);
                }
                emit(group_key, OrientedRelationKind::signed_ultrabubble,
                     static_cast<std::uint8_t>(ub_topology | first_topology | reverse_topology |
                                               paired_bits),
                     nontrivial);
            }
            else if (has_ub)
            {
                // A superbubble on K merges with others by key. One on the reverse complement of K
                // stays a second entry in the group
                emit(
                    group_key, OrientedRelationKind::signed_ultrabubble,
                    static_cast<std::uint8_t>(ub_topology | ub_bits |
                                              (has_first ? first_topology : 0u)),
                    static_cast<std::uint8_t>(ub_nontrivial | (has_first ? first_nontrivial : 0u)));
                if (has_reverse)
                {
                    emit(reverse_key, OrientedRelationKind::directed_superbubble, reverse_topology,
                         reverse_nontrivial);
                }
            }
            else if (has_first)
            {
                emit(group_key, OrientedRelationKind::directed_superbubble, first_topology,
                     first_nontrivial);
            }
            else if (has_reverse)
            {
                emit(reverse_key, OrientedRelationKind::directed_superbubble, reverse_topology,
                     reverse_nontrivial);
            }
            else
            {
                fail("empty oriented relation group");
            }
        }
        if (profile_finalize)
        {
            std::uint64_t output_relations = 0u;
            for (const TopViewData &data : reduced_shards)
            {
                output_relations = checked_add(output_relations, data.oriented_relations.size(),
                                               "global oriented relation profile overflow");
            }
            std::cerr << "[topview-global-relations] phase=groups_emitted"
                      << " seconds=" << seconds_since(relation_begin) << " groups=" << total_groups
                      << " output_relations=" << output_relations << '\n';
        }
        std::vector<std::vector<std::uint32_t>>().swap(atom_indices);
        std::uint64_t pair_prefix = 0u;
        std::uint64_t clique_prefix = 0u;
        std::uint64_t relation_prefix = 0u;
        for (std::uint64_t shard = 0; shard != reduced_shards.size(); ++shard)
        {
            TopViewData &data = reduced_shards[native_size(shard)];
            const ShardDescriptor &descriptor = descriptors[native_size(shard)];
            if (descriptor.counts.nodes != data.shard_node_count ||
                (logical_unbound ? (descriptor.size != 0u || descriptor.offset != 0u)
                                 : descriptor.size == 0u))
            {
                fail("logical/physical shard binding mismatch");
            }
            data.shard_offset = descriptor.offset;
            data.shard_size = descriptor.size;
            data.global_pair_begin = pair_prefix;
            data.global_clique_begin = clique_prefix;
            data.global_relation_begin = relation_prefix;
            pair_prefix =
                checked_add(pair_prefix, data.pair_factors.size(), "global pair prefix overflow");
            clique_prefix =
                checked_add(clique_prefix, data.cliques.size(), "global clique prefix overflow");
            relation_prefix = checked_add(relation_prefix, data.oriented_relations.size(),
                                          "global relation prefix overflow");
            // Keep the merge order as oriented_rc_order, and sort the relations only once (~10M)
            const std::size_t relation_count = data.oriented_relations.size();
            const bool semantic_ordered =
                std::is_sorted(data.oriented_relations.begin(), data.oriented_relations.end(),
                               [&](const auto &left, const auto &right)
                               { return oriented_relation_semantic_less(data, left, right); });
            if (semantic_ordered)
            {
                // Already in output order, so skip the sort and the copy
                if (data.query_rank_endpoints)
                    data.query_rc_identity = true;
                else
                {
                    data.oriented_rc_order.resize(relation_count);
                    std::iota(data.oriented_rc_order.begin(), data.oriented_rc_order.end(),
                              std::uint64_t{0});
                }
                if (logical_unbound)
                    validate_logical_top_view_data(data);
                else
                    validate_top_view_data(data);
                continue;
            }
            std::vector<std::uint64_t> semantic_order(relation_count);
            std::iota(semantic_order.begin(), semantic_order.end(), std::uint64_t{0});
            std::sort(semantic_order.begin(), semantic_order.end(),
                      [&](std::uint64_t left, std::uint64_t right)
                      {
                          const auto &left_relation = data.oriented_relations[native_size(left)];
                          const auto &right_relation = data.oriented_relations[native_size(right)];
                          if (oriented_relation_semantic_less(data, left_relation, right_relation))
                          {
                              return true;
                          }
                          if (oriented_relation_semantic_less(data, right_relation, left_relation))
                          {
                              return false;
                          }
                          return left < right;
                      });
            std::vector<OrientedRelationRecord> sorted_relations;
            if (!data.query_rank_endpoints)
                sorted_relations.reserve(relation_count);
            data.oriented_rc_order.assign(relation_count, 0u);
            for (std::size_t new_index = 0u; new_index != relation_count; ++new_index)
            {
                const std::uint64_t old_index = semantic_order[new_index];
                if (!data.query_rank_endpoints)
                    sorted_relations.push_back(data.oriented_relations[native_size(old_index)]);
                data.oriented_rc_order[native_size(old_index)] =
                    static_cast<std::uint64_t>(new_index);
            }
            if (data.query_rank_endpoints)
                data.query_relation_order = std::move(semantic_order);
            else
                data.oriented_relations.swap(sorted_relations);
            if (logical_unbound)
                validate_logical_top_view_data(data);
            else
                validate_top_view_data(data);
        }
        if (profile_finalize)
        {
            const auto elapsed = seconds_since(relation_begin);
            std::cerr << "[topview-global-relations] phase=validated"
                      << " seconds=" << elapsed << '\n';
        }
        return std::move(reduced_shards);
    }

    std::vector<TopViewData> finalize_top_view_catalogue(
        const std::vector<spqr_partition_index::ShardDescriptor> &descriptors,
        std::vector<TopViewData> &&reduced_shards)
    {
        return finalize_top_view_catalogue_binding(descriptors, std::move(reduced_shards), false);
    }

    std::vector<TopViewData> finalize_logical_top_view_catalogue(
        const std::vector<spqr_partition_index::ShardDescriptor> &descriptors,
        std::vector<TopViewData> &&reduced_shards)
    {
        return finalize_top_view_catalogue_binding(descriptors, std::move(reduced_shards), true);
    }

    void write_top_view_catalogue(spqr_partition_index::Writer &outer,
                                  std::vector<TopViewData> &&reduced_shards)
    {
        if (outer.finished())
            fail("outer writer is already finished");
        std::vector<TopViewData> finalized =
            finalize_top_view_catalogue(outer.shards(), std::move(reduced_shards));
        for (const TopViewData &data : finalized)
        {
            outer.add_section(top_view_section_type,
                              [&](std::ostream &out) { write_validated_top_view(out, data); });
        }
    }

}
