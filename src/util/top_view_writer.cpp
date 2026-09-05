// Fills the top view, the table of bubble results of one query, from the SPQR trees of an index.

#include <algorithm>
#include <cstring>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>

#include "util/top_view.hpp"

// Reads and checks the in memory table of bubble results built from the SPQR trees.
// It holds single nodes, node pairs and cliques of bubble ends.
namespace spqr_partition_index::top_view
{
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

        std::uint64_t element_size(TopViewArray array)
        {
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

        std::uint64_t atom_rank(const TopViewData &data, std::uint32_t atom)
        {
            if (atom >= data.atoms.size())
                fail("atom reference");
            return data.atoms[atom].canonical_name_rank;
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
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                atom_rank(data, relation.first_atom), relation.first_reverse,
                atom_rank(data, relation.second_atom), relation.second_reverse};
        }

        auto reverse_complement_key(const TopViewData &data, const OrientedRelationRecord &relation)
        {
            return std::tuple<std::uint64_t, std::uint8_t, std::uint64_t, std::uint8_t>{
                atom_rank(data, relation.second_atom),
                static_cast<std::uint8_t>(1u - relation.second_reverse),
                atom_rank(data, relation.first_atom),
                static_cast<std::uint8_t>(1u - relation.first_reverse)};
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
                const std::uint64_t l = atom_rank(
                    data, data.clique_endpoints.at(native_size(left.endpoints_begin + i)));
                const std::uint64_t r = atom_rank(
                    data, data.clique_endpoints.at(native_size(right.endpoints_begin + i)));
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
            if (relation.first_atom >= data.atoms.size() ||
                relation.second_atom >= data.atoms.size() ||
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
        return std::pair<std::uint64_t, std::uint64_t>{atom_rank(data, left.first_atom),
                                                       atom_rank(data, left.second_atom)} <
               std::pair<std::uint64_t, std::uint64_t>{atom_rank(data, right.first_atom),
                                                       atom_rank(data, right.second_atom)};
    }

    bool same_pair_factor_key(const TopViewData &data, const PairFactorRecord &left,
                              const PairFactorRecord &right)
    {
        return !pair_factor_semantic_less(data, left, right) &&
               !pair_factor_semantic_less(data, right, left);
    }

    bool clique_factor_semantic_less(const TopViewData &data, const CliqueFactorRecord &left,
                                     const CliqueFactorRecord &right)
    {
        return compare_clique_endpoints(data, left, right) < 0;
    }

    bool same_clique_factor_key(const TopViewData &data, const CliqueFactorRecord &left,
                                const CliqueFactorRecord &right)
    {
        return compare_clique_endpoints(data, left, right) == 0;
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

    void validate_top_view_data(const TopViewData &data)
    {
        if (!little_endian())
            fail("big-endian host");
        if (data.shard_index == invalid_u64 || data.shard_size == 0u ||
            data.global_node_count == 0u || data.shard_node_count == 0u ||
            data.shard_node_count > data.global_node_count || data.canonical_name_count == 0u ||
            data.capabilities != required_capabilities ||
            !fingerprint_is_nonzero(data.node_namespace_fingerprint))
        {
            fail("header binding");
        }
        (void)add(data.global_pair_begin, count(data.pair_factors.size()), "global pair ordinal");
        (void)add(data.global_clique_begin, count(data.cliques.size()), "global clique ordinal");
        (void)add(data.global_relation_begin, count(data.oriented_relations.size()),
                  "global relation ordinal");

        if (data.alias_offsets.size() != data.atoms.size() + 1u || data.alias_offsets.empty() ||
            data.alias_offsets.front() != 0u || data.alias_offsets.back() != data.alias_raws.size())
        {
            fail("alias offsets");
        }
        for (std::size_t i = 0u; i != data.atoms.size(); ++i)
        {
            const AtomRecord &atom = data.atoms[i];
            if (atom.reserved != 0u || atom.canonical_name_rank >= data.canonical_name_count ||
                atom.representative_global_raw >= data.global_node_count ||
                (i != 0u && !atom_semantic_less(data.atoms[i - 1u], atom)))
            {
                fail("atom order or binding");
            }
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

        for (std::size_t i = 0u; i != data.pair_factors.size(); ++i)
        {
            const PairFactorRecord &pair = data.pair_factors[i];
            if (pair.first_atom >= data.atoms.size() || pair.second_atom >= data.atoms.size() ||
                pair.first_atom >= pair.second_atom || pair.flags != 0u || pair.reserved != 0u ||
                !valid_topology_masks(pair.topology_mask, pair.nontrivial_mask) ||
                (pair.topology_mask & predicate_two_sep) == 0u ||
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
            if (clique.endpoints_begin != endpoint_cursor ||
                clique.exceptions_begin != exception_cursor || clique.endpoints_count < 2u ||
                clique.flags != 0u || clique.reserved != 0u ||
                !valid_topology_masks(clique.topology_mask, clique.nontrivial_mask) ||
                (clique.topology_mask & predicate_two_sep) == 0u)
            {
                fail("clique header");
            }
            endpoint_cursor = add(endpoint_cursor, clique.endpoints_count, "clique endpoint range");
            exception_cursor =
                add(exception_cursor, clique.exceptions_count, "clique exception range");
            if (endpoint_cursor > data.clique_endpoints.size() ||
                exception_cursor > data.clique_exceptions.size())
            {
                fail("clique range");
            }
            for (std::uint64_t j = 0u; j != clique.endpoints_count; ++j)
            {
                const std::uint32_t atom =
                    data.clique_endpoints[native_size(clique.endpoints_begin + j)];
                if (atom >= data.atoms.size() ||
                    (j != 0u &&
                     data.clique_endpoints[native_size(clique.endpoints_begin + j - 1u)] >= atom))
                {
                    fail("clique endpoint order");
                }
            }
            const CliqueExceptionRecord *previous = nullptr;
            for (std::uint64_t j = 0u; j != clique.exceptions_count; ++j)
            {
                const auto &exception =
                    data.clique_exceptions[native_size(clique.exceptions_begin + j)];
                const std::uint8_t effective = exception.topology_override == topology_mask_inherit
                                                   ? clique.topology_mask
                                                   : exception.topology_override;
                if (exception.first_index >= exception.second_index ||
                    exception.second_index >= clique.endpoints_count || exception.flags != 0u ||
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

        for (std::size_t i = 0u; i != data.oriented_relations.size(); ++i)
        {
            validate_relation(data, data.oriented_relations[i]);
            if (i != 0u && !oriented_relation_semantic_less(data, data.oriented_relations[i - 1u],
                                                            data.oriented_relations[i]))
            {
                fail("oriented relations are not globally reduced/output ordered");
            }
        }
        if (data.oriented_rc_order.size() != data.oriented_relations.size())
        {
            fail("oriented RC permutation count");
        }
        bool group_has_directed = false;
        bool group_has_ultrabubble = false;
        for (std::size_t i = 0u; i != data.oriented_rc_order.size(); ++i)
        {
            const std::uint64_t index = data.oriented_rc_order[i];
            if (index >= data.oriented_relations.size())
            {
                fail("oriented RC permutation index");
            }
            const auto &relation = data.oriented_relations[native_size(index)];
            const auto group = relation_group_key(data, relation);
            if (i != 0u)
            {
                const std::uint64_t previous_index = data.oriented_rc_order[i - 1u];
                const auto previous_group =
                    relation_group_key(data, data.oriented_relations[native_size(previous_index)]);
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

    void write_top_view(std::ostream &out, const TopViewData &data)
    {
        validate_top_view_data(data);
        TopViewPreambleDisk preamble;
        preamble.magic = magic;
        preamble.version = format_version;
        preamble.header_offset = sizeof(TopViewPreambleDisk);

        TopViewHeaderDisk header;
        header.magic = magic;
        header.version = format_version;
        header.header_bytes = sizeof(TopViewHeaderDisk);
        header.shard_index = data.shard_index;
        header.shard_offset = data.shard_offset;
        header.shard_size = data.shard_size;
        header.capabilities = data.capabilities;
        header.semantic_version = semantic_version;
        header.predicate_schema_version = predicate_schema_version;
        header.global_node_count = data.global_node_count;
        header.shard_node_count = data.shard_node_count;
        header.canonical_name_count = data.canonical_name_count;
        header.atom_count = count(data.atoms.size());
        header.alias_raw_count = count(data.alias_raws.size());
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
            count(data.clique_exceptions.size()),
            count(data.oriented_relations.size()),
            count(data.oriented_rc_order.size())};
        std::uint64_t cursor = aligned(sizeof(TopViewHeaderDisk));
        for (std::size_t i = 0u; i != top_view_array_count; ++i)
        {
            header.arrays[i] = {cursor, counts[i]};
            cursor = aligned(
                add(cursor,
                    multiply(counts[i], element_size(static_cast<TopViewArray>(i)), "array bytes"),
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
            write_vector(out, values);
            written_from_header = add(written_from_header,
                                      multiply(ref.count, element_size(id), "writer column bytes"),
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

    TopViewHeaderDisk peek_header(ByteSpan section_bytes)
    {
        if (!little_endian() || section_bytes.data == nullptr ||
            section_bytes.size < sizeof(TopViewPreambleDisk))
        {
            fail("mapped preamble");
        }
        TopViewPreambleDisk preamble;
        std::memcpy(&preamble, section_bytes.data, sizeof(preamble));
        if (preamble.magic != magic || preamble.version != format_version ||
            preamble.header_offset < sizeof(preamble) ||
            preamble.header_offset % section_alignment != 0u ||
            add(preamble.header_offset, sizeof(TopViewHeaderDisk), "mapped header bounds") >
                section_bytes.size)
        {
            fail("mapped preamble");
        }
        TopViewHeaderDisk header;
        std::memcpy(&header, section_bytes.data + preamble.header_offset, sizeof(header));
        if (header.magic != magic || header.version != format_version ||
            header.header_bytes != sizeof(TopViewHeaderDisk) ||
            header.total_bytes != section_bytes.size ||
            header.semantic_version != semantic_version ||
            header.predicate_schema_version != predicate_schema_version ||
            header.capabilities != required_capabilities || header.shard_index == invalid_u64 ||
            header.shard_size == 0u || header.global_node_count == 0u ||
            header.shard_node_count == 0u || header.shard_node_count > header.global_node_count ||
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
        if (preamble.magic != magic || preamble.version != format_version ||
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
        if (header.magic != magic || header.version != format_version ||
            header.header_bytes != sizeof(TopViewHeaderDisk) ||
            header.total_bytes != section_size || header.shard_index != expected_shard_index ||
            header.shard_offset != expected_shard_offset ||
            header.shard_size != expected_shard_size ||
            header.global_node_count != expected_global_node_count ||
            header.shard_node_count != expected_shard_node_count ||
            header.canonical_name_count != expected_canonical_name_count ||
            header.capabilities != required_capabilities ||
            header.semantic_version != semantic_version ||
            header.predicate_schema_version != predicate_schema_version ||
            !fingerprint_is_nonzero(expected_namespace_fingerprint) ||
            header.node_namespace_fingerprint != expected_namespace_fingerprint)
        {
            fail("mapped header binding");
        }
        const std::array<std::uint64_t, top_view_array_count> counts = {
            header.atom_count,
            add(header.atom_count, 1u, "alias offset count"),
            header.alias_raw_count,
            header.pair_factor_count,
            header.clique_count,
            header.clique_endpoint_count,
            header.clique_exception_count,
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
            const std::uint64_t end =
                add(ref.offset,
                    multiply(ref.count, element_size(static_cast<TopViewArray>(i)),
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
    BF_TOPVIEW_COLUMN(alias_offsets, std::uint64_t, alias_offsets)
    BF_TOPVIEW_COLUMN(alias_raws, std::uint64_t, alias_raws)
    BF_TOPVIEW_COLUMN(pair_factors, PairFactorRecord, pair_factors)
    BF_TOPVIEW_COLUMN(cliques, CliqueFactorRecord, cliques)
    BF_TOPVIEW_COLUMN(clique_endpoints, std::uint32_t, clique_endpoints)
    BF_TOPVIEW_COLUMN(clique_exceptions, CliqueExceptionRecord, clique_exceptions)
    BF_TOPVIEW_COLUMN(oriented_relations, OrientedRelationRecord, oriented_relations)
    BF_TOPVIEW_COLUMN(oriented_rc_order, std::uint64_t, oriented_rc_order)

#undef BF_TOPVIEW_COLUMN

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
                (pair.topology_mask & predicate_two_sep) == 0u ||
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
                (clique.topology_mask & predicate_two_sep) == 0u)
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
            const CliqueExceptionRecord *previous = nullptr;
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
                    (previous != nullptr &&
                     std::pair{previous->first_index, previous->second_index} >=
                         std::pair{exception.first_index, exception.second_index}))
                {
                    fail("mapped clique exceptions");
                }
                previous = &exception;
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

}
