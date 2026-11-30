// The top view is the table of bubble results of one query, built from the SPQR trees of an index. It is only kept
// in memory, never saved in the .spqri file, and every output of the query is written from it.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iosfwd>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "util/spqr_partition_index.hpp"
#include "util/all_topology.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqr_topology_types.hpp"
#include "util/all_output.hpp"

// Bubble results for one command, built from SPQR trees.
// Never saved, .spqri writers refuse this section and queries never load it.
namespace spqr_partition_index::top_view
{

    namespace writer
    {
        class CanonicalNameNamespaceStorage;
    }

    inline constexpr SectionType top_view_section_type = {'T', 'O', 'P', 'V', 'I', 'E', 'W', '\0'};
    inline constexpr std::array<char, 8> magic = {'B', 'F', 'T', 'O', 'P', 'V', 'W', '\0'};
    inline constexpr std::uint32_t legacy_format_version = 1u;
    inline constexpr std::uint32_t format_version = 2u;
    inline constexpr std::uint32_t semantic_version = 1u;
    inline constexpr std::uint32_t predicate_schema_version = 1u;
    inline constexpr std::uint32_t invalid_id = std::numeric_limits<std::uint32_t>::max();
    inline constexpr std::uint64_t invalid_u64 = std::numeric_limits<std::uint64_t>::max();
    inline constexpr std::uint64_t section_alignment = 8u;

    // Bit values match the public BubbleFinder topology mask
    inline constexpr std::uint8_t predicate_snarl = 1u << 0;
    inline constexpr std::uint8_t predicate_superbubble = 1u << 1;
    inline constexpr std::uint8_t predicate_ultrabubble = 1u << 2;
    inline constexpr std::uint8_t predicate_two_sep = 1u << 3;
    inline constexpr std::uint8_t known_predicates =
        predicate_snarl | predicate_superbubble | predicate_ultrabubble | predicate_two_sep;

    inline constexpr std::uint64_t has_atoms_capability = 1ull << 0;
    inline constexpr std::uint64_t has_pair_factors_capability = 1ull << 1;
    inline constexpr std::uint64_t has_clique_factors_capability = 1ull << 2;
    inline constexpr std::uint64_t has_clique_exceptions_capability = 1ull << 3;
    inline constexpr std::uint64_t has_oriented_relations_capability = 1ull << 4;
    inline constexpr std::uint64_t has_nontrivial_masks_capability = 1ull << 5;
    inline constexpr std::uint64_t atoms_sorted_unique_capability = 1ull << 6;
    inline constexpr std::uint64_t pairs_sorted_reduced_capability = 1ull << 7;
    inline constexpr std::uint64_t cliques_sorted_reduced_capability = 1ull << 8;
    inline constexpr std::uint64_t events_globally_reduced_output_order_capability = 1ull << 9;
    inline constexpr std::uint64_t global_ordinal_prefixes_capability = 1ull << 10;
    inline constexpr std::uint64_t namespace_fingerprint_capability = 1ull << 11;
    inline constexpr std::uint64_t relations_rc_group_permutation_capability = 1ull << 12;
    inline constexpr std::uint64_t required_capabilities =
        has_atoms_capability | has_pair_factors_capability | has_clique_factors_capability |
        has_clique_exceptions_capability | has_oriented_relations_capability |
        has_nontrivial_masks_capability | atoms_sorted_unique_capability |
        pairs_sorted_reduced_capability | cliques_sorted_reduced_capability |
        events_globally_reduced_output_order_capability | global_ordinal_prefixes_capability |
        namespace_fingerprint_capability | relations_rc_group_permutation_capability;
    // Only changes how data is stored, not alias counts or query results
    inline constexpr std::uint64_t implicit_singleton_aliases_capability = 1ull << 13;
    inline constexpr std::uint64_t packed_exception_blocks_capability = 1ull << 14;
    inline constexpr std::uint64_t physical_encoding_capabilities =
        implicit_singleton_aliases_capability | packed_exception_blocks_capability;
    // Used by queries only, never saved. Bits 0-7 of flags are snarl sign combos,
    // bits 8-11 separation pair combos. Signed cliques read one sign per endpoint from query_clique_endpoint_signs
    inline constexpr std::uint64_t query_signed_endpoints_capability = 1ull << 15;
    inline constexpr std::uint16_t clique_signed_endpoints_flag = 1u;
    // Clique from an S cycle. Its sign column holds a port (P, N or PN) for each end.
    // With exception_side_only_flag the classes stay, but the sides come from the tree edge
    inline constexpr std::uint16_t clique_two_sep_ports_flag = 2u;
    inline constexpr std::uint16_t exception_side_only_flag = 1u;
    inline constexpr std::uint64_t known_capabilities =
        required_capabilities | physical_encoding_capabilities | query_signed_endpoints_capability;

    inline constexpr bool supported_capabilities(std::uint64_t capabilities) noexcept
    {
        return (capabilities & required_capabilities) == required_capabilities &&
               (capabilities & ~known_capabilities) == 0;
    }

    inline constexpr std::uint32_t physical_version(std::uint64_t capabilities) noexcept
    {
        return (capabilities & physical_encoding_capabilities) != 0 ? format_version
                                                                    : legacy_format_version;
    }

    inline constexpr std::uint8_t topology_mask_inherit = 0xffu;

    enum class OrientedRelationKind : std::uint8_t
    {
        directed_superbubble = 1u,
        signed_ultrabubble = 2u,
    };

    inline constexpr std::uint8_t oriented_relation_ordered_flag = 1u << 0;
    inline constexpr std::uint8_t allowed_oriented_relation_flags = oriented_relation_ordered_flag;

    struct TopViewArrayRefDisk
    {
        std::uint64_t offset = 0;
        std::uint64_t count = 0;
    };

    struct TopViewPreambleDisk
    {
        std::array<char, 8> magic{};
        std::uint32_t version = 0;
        std::uint32_t header_offset = 0;
    };

    enum class TopViewArray : std::uint32_t
    {
        atoms = 0,
        alias_offsets,
        alias_raws,
        pair_factors,
        cliques,
        clique_endpoints,
        clique_exceptions,
        oriented_relations,
        oriented_rc_order,
        count,
    };

    inline constexpr std::size_t top_view_array_count =
        static_cast<std::size_t>(TopViewArray::count);

    // SHA256 of the node names. On reload only these 32 bytes are compared,
    // nothing is hashed again
    struct alignas(8) TopViewHeaderDisk
    {
        std::array<char, 8> magic{};
        std::uint32_t version = 0;
        std::uint32_t header_bytes = 0;
        std::uint64_t total_bytes = 0;
        std::uint64_t shard_index = invalid_u64;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t capabilities = 0;
        std::uint32_t semantic_version = 0;
        std::uint32_t predicate_schema_version = 0;
        std::uint64_t global_node_count = 0;
        std::uint64_t shard_node_count = 0;
        std::uint64_t canonical_name_count = 0;
        std::uint64_t atom_count = 0;
        std::uint64_t alias_raw_count = 0;
        std::uint64_t pair_factor_count = 0;
        std::uint64_t clique_count = 0;
        std::uint64_t clique_endpoint_count = 0;
        std::uint64_t clique_exception_count = 0;
        std::uint64_t oriented_relation_count = 0;
        std::uint64_t oriented_rc_order_count = 0;
        std::uint64_t global_pair_begin = 0;
        std::uint64_t global_clique_begin = 0;
        std::uint64_t global_relation_begin = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint{};
        std::array<TopViewArrayRefDisk, top_view_array_count> arrays{};
    };

    // Each atom is a node name, stored by its sorted rank. The alias columns list every graph node with that name
    struct AtomRecord
    {
        std::uint32_t canonical_name_rank = invalid_id;
        std::uint32_t reserved = 0;
        std::uint64_t representative_global_raw = invalid_u64;
    };

    // Used by the query without a copy. The data stays alive until all workers finish
    AtomRecord query_atom(const writer::CanonicalNameNamespaceStorage *, std::uint32_t rank);

    struct PairFactorRecord
    {
        std::uint32_t first_atom = invalid_id;
        std::uint32_t second_atom = invalid_id;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_mask = 0;
        std::uint16_t flags = 0;
        std::uint32_t reserved = 0;
    };

    struct CliqueFactorRecord
    {
        std::uint64_t endpoints_begin = 0;
        std::uint64_t exceptions_begin = 0;
        std::uint32_t endpoints_count = 0;
        std::uint32_t exceptions_count = 0;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_mask = 0;
        std::uint16_t flags = 0;
        std::uint32_t reserved = 0;
    };

    struct CliqueExceptionRecord
    {
        std::uint32_t first_index = invalid_id;
        std::uint32_t second_index = invalid_id;
        std::uint8_t topology_override = topology_mask_inherit;
        std::uint8_t nontrivial_mask = 0;
        std::uint16_t flags = 0;
    };

    struct OrientedRelationRecord
    {
        std::uint32_t first_atom = invalid_id;
        std::uint32_t second_atom = invalid_id;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_mask = 0;
        std::uint8_t first_reverse = 0;
        std::uint8_t second_reverse = 0;
        OrientedRelationKind kind = OrientedRelationKind::directed_superbubble;
        std::uint8_t flags = 0;
        std::uint16_t reserved = 0;
    };

    // Only used while writing, never saved. Ranks are global name ranks
    // Mask bytes are ultrabubble, directed, reverse. Low 4 bits are topology, high 4 bits nontrivial
    struct PendingOrientedRelationGroup
    {
        std::uint32_t first_rank = invalid_id;
        std::uint32_t second_rank = invalid_id;
        std::uint8_t first_reverse = 0;
        std::uint8_t second_reverse = 0;
        std::array<std::uint8_t, 3> packed_masks{};
        std::uint8_t ub_origin_mask = 0u;
        std::uint8_t directed_origin_mask = 0u;
        std::uint8_t directed_kind_mask = 0u;
    };

    static_assert(sizeof(TopViewArrayRefDisk) == 16, "TOPVIEW array references must be stable");
    static_assert(sizeof(TopViewPreambleDisk) == 16, "TOPVIEW preamble must be stable");
    static_assert(sizeof(TopViewHeaderDisk) == 352, "TOPVIEW header must be stable");
    static_assert(sizeof(AtomRecord) == 16, "TOPVIEW atoms must be stable");
    static_assert(sizeof(PairFactorRecord) == 16, "TOPVIEW pair factors must be stable");
    static_assert(sizeof(CliqueFactorRecord) == 32, "TOPVIEW clique factors must be stable");
    static_assert(sizeof(CliqueExceptionRecord) == 12, "TOPVIEW clique exceptions must be stable");
    static_assert(sizeof(OrientedRelationRecord) == 16, "TOPVIEW oriented events must be stable");
    static_assert(sizeof(PendingOrientedRelationGroup) == 16,
                  "TOPVIEW transient relation groups must stay compact");
    static_assert(alignof(TopViewHeaderDisk) == 8, "TOPVIEW header alignment must be stable");
    static_assert(alignof(AtomRecord) == 8 && alignof(PairFactorRecord) == 4 &&
                      alignof(CliqueFactorRecord) == 8 && alignof(CliqueExceptionRecord) == 4 &&
                      alignof(OrientedRelationRecord) == 4,
                  "TOPVIEW record alignments must be stable");
    static_assert(std::is_standard_layout_v<TopViewHeaderDisk> &&
                      std::is_trivially_copyable_v<TopViewHeaderDisk> &&
                      std::is_standard_layout_v<AtomRecord> &&
                      std::is_trivially_copyable_v<AtomRecord> &&
                      std::is_standard_layout_v<PairFactorRecord> &&
                      std::is_trivially_copyable_v<PairFactorRecord> &&
                      std::is_standard_layout_v<CliqueFactorRecord> &&
                      std::is_trivially_copyable_v<CliqueFactorRecord> &&
                      std::is_standard_layout_v<CliqueExceptionRecord> &&
                      std::is_trivially_copyable_v<CliqueExceptionRecord> &&
                      std::is_standard_layout_v<OrientedRelationRecord> &&
                      std::is_trivially_copyable_v<OrientedRelationRecord>,
                  "TOPVIEW disk records must be POD-like");
    static_assert(offsetof(TopViewHeaderDisk, total_bytes) == 16 &&
                      offsetof(TopViewHeaderDisk, global_node_count) == 64 &&
                      offsetof(TopViewHeaderDisk, node_namespace_fingerprint) == 176 &&
                      offsetof(TopViewHeaderDisk, arrays) == 208,
                  "TOPVIEW header ABI offsets must be stable");
    static_assert(offsetof(AtomRecord, representative_global_raw) == 8 &&
                      offsetof(PairFactorRecord, topology_mask) == 8 &&
                      offsetof(CliqueFactorRecord, topology_mask) == 24 &&
                      offsetof(CliqueExceptionRecord, topology_override) == 8 &&
                      offsetof(OrientedRelationRecord, kind) == 12,
                  "TOPVIEW record ABI offsets must be stable");

    struct ByteSpan
    {
        const std::uint8_t *data = nullptr;
        std::uint64_t size = 0;
    };

    struct ExpectedBindings
    {
        std::uint64_t shard_index = invalid_u64;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t global_node_count = 0;
        std::uint64_t shard_node_count = 0;
        std::uint64_t canonical_name_count = 0;
        std::uint64_t required_capability_mask = required_capabilities;
        std::array<std::uint8_t, 32> node_namespace_fingerprint{};
    };

    // Query only, never saved. Four mask bytes, the default (T,N), then pairs 01, 02, 12
    struct QuerySmallS3Factor
    {
        std::array<std::uint32_t, 3> ranks{};
        std::uint32_t masks = 0;
        std::uint8_t mask(unsigned i) const noexcept { return (masks >> (8u * i)) & 255u; }
        unsigned exception_count() const noexcept
        {
            return unsigned(mask(1) != mask(0)) + unsigned(mask(2) != mask(0)) +
                   unsigned(mask(3) != mask(0));
        }
    };
    static_assert(sizeof(QuerySmallS3Factor) == 16u);

    struct TopViewData
    {
        // Query only, and never written to an index
        bool query_rank_endpoints = false;
        const writer::CanonicalNameNamespaceStorage *query_atom_authority = nullptr;
        std::vector<std::uint32_t> query_atom_ranks;
        std::vector<std::uint64_t> query_rank_membership;
        std::size_t atom_count() const noexcept
        {
            return query_atom_authority ? query_atom_ranks.size() : atoms.size();
        }
        AtomRecord atom_at(std::size_t i) const
        {
            return query_atom_authority ? query_atom(query_atom_authority, query_atom_ranks.at(i))
                                        : atoms.at(i);
        }
        // Used by queries only. Cliques point into the original arrays instead of sorted copies
        std::vector<std::uint32_t> query_clique_storage_order;
        bool query_rc_identity = false;
        std::vector<std::uint64_t> query_relation_order;
        const OrientedRelationRecord &relation_at(std::size_t i) const
        {
            return oriented_relations.at(query_relation_order.empty() ? i
                                                                      : query_relation_order.at(i));
        }
        std::uint64_t endpoint_domain_size() const noexcept
        {
            return query_rank_endpoints ? canonical_name_count : atoms.size();
        }
        std::uint64_t shard_index = invalid_u64;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t capabilities = required_capabilities;
        std::uint64_t global_node_count = 0;
        std::uint64_t shard_node_count = 0;
        std::uint64_t canonical_name_count = 0;
        std::uint64_t global_pair_begin = 0;
        std::uint64_t global_clique_begin = 0;
        std::uint64_t global_relation_begin = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint{};
        std::vector<AtomRecord> atoms;
        std::vector<std::uint64_t> alias_offsets;
        std::vector<std::uint64_t> alias_raws;
        std::vector<PairFactorRecord> pair_factors;
        std::vector<CliqueFactorRecord> cliques;
        std::vector<std::uint32_t> clique_endpoints;
        std::vector<CliqueExceptionRecord> clique_exceptions;
        std::vector<OrientedRelationRecord> oriented_relations;
        // Relation indexes sorted by min(K, reverse_complement(K)). Only used for checks
        std::vector<std::uint64_t> oriented_rc_order;
        // Used only while writing. Must be empty once all groups are moved to oriented_relations
        std::vector<PendingOrientedRelationGroup> pending_oriented_groups;
        std::vector<QuerySmallS3Factor> query_small_s3;
        // Query only. Empty, or one sign per clique endpoint (0 '+', 1 '-')
        std::vector<std::uint8_t> query_clique_endpoint_signs;
        bool signed_endpoints() const noexcept
        {
            return (capabilities & query_signed_endpoints_capability) != 0;
        }

        bool implicit_singleton_aliases() const noexcept
        {
            return (capabilities & implicit_singleton_aliases_capability) != 0;
        }
        std::uint64_t logical_alias_count() const noexcept
        {
            return implicit_singleton_aliases() ? atom_count() : alias_raws.size();
        }
    };

    bool fingerprint_is_nonzero(const std::array<std::uint8_t, 32> &fingerprint) noexcept;
    bool valid_topology_masks(std::uint8_t topology_mask, std::uint8_t nontrivial_mask) noexcept;
    bool atom_semantic_less(const AtomRecord &left, const AtomRecord &right) noexcept;
    bool pair_factor_semantic_less(const TopViewData &data, const PairFactorRecord &left,
                                   const PairFactorRecord &right);
    bool same_pair_factor_key(const TopViewData &data, const PairFactorRecord &left,
                              const PairFactorRecord &right);
    bool clique_factor_semantic_less(const TopViewData &data, const CliqueFactorRecord &left,
                                     const CliqueFactorRecord &right);
    bool same_clique_factor_key(const TopViewData &data, const CliqueFactorRecord &left,
                                const CliqueFactorRecord &right);
    bool oriented_relation_semantic_less(const TopViewData &data,
                                         const OrientedRelationRecord &left,
                                         const OrientedRelationRecord &right);
    bool same_oriented_relation_key(const TopViewData &data, const OrientedRelationRecord &left,
                                    const OrientedRelationRecord &right);
    bool oriented_relation_group_less(const TopViewData &data, const OrientedRelationRecord &left,
                                      const OrientedRelationRecord &right);

    void validate_top_view_data(const TopViewData &data);
    // For query data not tied to a part of the index. Same checks, but offset and size must be 0
    void validate_logical_top_view_data(const TopViewData &data);
    void write_top_view(std::ostream &out, const TopViewData &data);
    void write_validated_top_view(std::ostream &out, const TopViewData &data);

    // Cheap check of the fixed header only. Use bind() for the full checks
    TopViewHeaderDisk peek_header(ByteSpan section_bytes);

    template <class T> struct MappedColumn
    {
        const T *data = nullptr;
        std::uint64_t size = 0;
        const T &at(std::uint64_t index) const
        {
            if (data == nullptr || index >= size)
            {
                throw std::out_of_range("TOPVIEW column index");
            }
            return data[static_cast<std::size_t>(index)];
        }
        bool empty() const noexcept { return size == 0; }
    };

    template <> struct MappedColumn<AtomRecord>
    {
        const AtomRecord *data = nullptr;
        std::uint64_t size = 0;
        const std::uint32_t *ranks = nullptr;
        const writer::CanonicalNameNamespaceStorage *authority = nullptr;
        AtomRecord at(std::uint64_t i) const
        {
            if (i >= size)
                throw std::out_of_range("atom column index");
            if (authority && ranks)
                return query_atom(authority, ranks[i]);
            if (!data)
                throw std::out_of_range("atom column data");
            return data[i];
        }
        bool empty() const noexcept { return size == 0; }
    };

    // Used by queries only. Reads the oriented relations through an index array
    template <> struct MappedColumn<OrientedRelationRecord>
    {
        const OrientedRelationRecord *data = nullptr;
        std::uint64_t size = 0;
        const std::uint64_t *order = nullptr;
        const OrientedRelationRecord &at(std::uint64_t i) const
        {
            if (!data || i >= size)
                throw std::out_of_range("oriented column index");
            const auto physical = order ? order[i] : i;
            if (physical >= size)
                throw std::out_of_range("oriented physical index");
            return data[physical];
        }
        bool empty() const noexcept { return size == 0; }
    };

    // Implicit aliases are computed on access, not stored in a vector
    template <> struct MappedColumn<std::uint64_t>
    {
        const std::uint64_t *data = nullptr;
        std::uint64_t size = 0;
        const AtomRecord *singleton_atoms = nullptr;
        bool identity = false;
        const std::uint32_t *query_ranks = nullptr;
        const writer::CanonicalNameNamespaceStorage *query_authority = nullptr;
        std::uint64_t at(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("TOPVIEW column index");
            if (identity)
                return index;
            if (query_ranks && query_authority)
                return query_atom(query_authority, query_ranks[index]).representative_global_raw;
            if (singleton_atoms != nullptr)
                return singleton_atoms[static_cast<std::size_t>(index)].representative_global_raw;
            if (data == nullptr)
                throw std::out_of_range("TOPVIEW column index");
            return data[static_cast<std::size_t>(index)];
        }
        bool empty() const noexcept { return size == 0; }
    };

    // Groups of 256 exceptions. A directory entry has the byte offset in the low 62 bits
    // and the index width code (8/16/32) in the top 2 bits.
    inline constexpr std::uint64_t exception_block_size = 256u;
    inline constexpr std::uint64_t exception_offset_mask = (1ull << 62) - 1u;
    template <> struct MappedColumn<CliqueExceptionRecord>
    {
        const CliqueExceptionRecord *data = nullptr;
        std::uint64_t size = 0;
        const std::uint8_t *packed = nullptr;
        std::uint64_t packed_bytes = 0;
        CliqueExceptionRecord at(std::uint64_t index) const
        {
            if (index >= size)
                throw std::out_of_range("TOPVIEW exception index");
            if (data != nullptr)
                return data[static_cast<std::size_t>(index)];
            const std::uint64_t blocks =
                size / exception_block_size + (size % exception_block_size != 0);
            if (packed == nullptr || blocks >= packed_bytes / 8u)
                throw std::out_of_range("TOPVIEW exception directory");
            const std::uint64_t block = index / exception_block_size;
            std::uint64_t entry = 0, next = 0;
            std::memcpy(&entry, packed + block * 8u, 8u);
            std::memcpy(&next, packed + (block + 1u) * 8u, 8u);
            const auto code = entry >> 62;
            const auto begin = entry & exception_offset_mask;
            const auto end = next & exception_offset_mask;
            if (code > 2u || begin < (blocks + 1u) * 8u || begin > end || end > packed_bytes)
                throw std::out_of_range("TOPVIEW exception block bounds");
            const std::uint64_t width = 1u << code, stride = 2u * width + 4u;
            const std::uint64_t remaining = size - block * exception_block_size;
            const std::uint64_t n =
                remaining < exception_block_size ? remaining : exception_block_size;
            if (end - begin != n * stride)
                throw std::out_of_range("TOPVIEW exception block stride");
            const auto *record = packed + begin + (index % exception_block_size) * stride;
            CliqueExceptionRecord result{};
            result.first_index = result.second_index = 0;
            std::memcpy(&result.first_index, record, static_cast<std::size_t>(width));
            std::memcpy(&result.second_index, record + width, static_cast<std::size_t>(width));
            result.topology_override = record[2u * width];
            result.nontrivial_mask = record[2u * width + 1u];
            std::memcpy(&result.flags, record + 2u * width + 2u, 2u);
            return result;
        }
        bool empty() const noexcept { return size == 0; }
    };

    template <class T> class OrdinalCursor
    {
      public:
        OrdinalCursor() = default;
        OrdinalCursor(MappedColumn<T> column, std::uint64_t global_begin) noexcept
            : column_(column), global_begin_(global_begin)
        {
        }
        bool empty() const noexcept { return position_ == column_.size; }
        decltype(auto) value() const
        {
            if (empty())
                throw std::out_of_range("TOPVIEW cursor at end");
            return column_.at(position_);
        }
        std::uint64_t local_ordinal() const
        {
            if (empty())
                throw std::out_of_range("TOPVIEW cursor at end");
            return position_;
        }
        std::uint64_t global_ordinal() const
        {
            const std::uint64_t local = local_ordinal();
            if (global_begin_ > invalid_u64 - local)
            {
                throw std::overflow_error("TOPVIEW global ordinal");
            }
            return global_begin_ + local;
        }
        void advance()
        {
            if (empty())
                throw std::out_of_range("TOPVIEW cursor at end");
            ++position_;
        }

      private:
        MappedColumn<T> column_{};
        std::uint64_t global_begin_ = 0;
        std::uint64_t position_ = 0;
    };

    using PairFactorCursor = OrdinalCursor<PairFactorRecord>;
    using CliqueFactorCursor = OrdinalCursor<CliqueFactorRecord>;
    using OrientedRelationCursor = OrdinalCursor<OrientedRelationRecord>;

    class MappedTopView
    {
      public:
        MappedTopView() = default;
        static TopViewHeaderDisk peek_header(const void *section_bytes, std::uint64_t section_size);
        static MappedTopView bind(ByteSpan section_bytes, const ExpectedBindings &expected);
        static MappedTopView
        bind(const void *section_bytes, std::uint64_t section_size,
             std::uint64_t expected_shard_index, std::uint64_t expected_shard_offset,
             std::uint64_t expected_shard_size, std::uint64_t expected_global_node_count,
             std::uint64_t expected_shard_node_count, std::uint64_t expected_canonical_name_count,
             const std::array<std::uint8_t, 32> &expected_namespace_fingerprint);

        bool valid() const noexcept { return valid_; }
        const TopViewHeaderDisk &header() const;
        MappedColumn<AtomRecord> atoms() const;
        MappedColumn<std::uint64_t> alias_offsets() const;
        MappedColumn<std::uint64_t> alias_raws() const;
        MappedColumn<PairFactorRecord> pair_factors() const;
        MappedColumn<CliqueFactorRecord> cliques() const;
        MappedColumn<std::uint32_t> clique_endpoints() const;
        MappedColumn<CliqueExceptionRecord> clique_exceptions() const;
        MappedColumn<OrientedRelationRecord> oriented_relations() const;
        MappedColumn<std::uint64_t> oriented_rc_order() const;
        PairFactorCursor pair_cursor() const;
        CliqueFactorCursor clique_cursor() const;
        OrientedRelationCursor oriented_relation_cursor() const;
        void validate_full() const;

      private:
        template <class T> MappedColumn<T> column(TopViewArray array) const
        {
            if (!valid_)
                throw std::runtime_error("TOPVIEW is not bound");
            const auto &ref = header_.arrays[static_cast<std::size_t>(array)];
            if (ref.count == 0u)
                return {nullptr, 0u};
            return {reinterpret_cast<const T *>(header_bytes_ + ref.offset), ref.count};
        }
        const std::uint8_t *section_bytes_ = nullptr;
        std::uint64_t section_size_ = 0;
        const std::uint8_t *header_bytes_ = nullptr;
        TopViewHeaderDisk header_{};
        bool valid_ = false;
    };

    // Read only access for both mapped files and data in memory. The data must outlive it
    class TopViewRef
    {
      public:
        TopViewRef() = default;
        static TopViewRef borrow(const MappedTopView &view);
        static TopViewRef borrow(const TopViewData &data);
        static TopViewRef borrow_logical(const TopViewData &data);
        bool logically_unbound() const noexcept { return logical_unbound_; }
        std::uint32_t endpoint_rank(std::uint32_t endpoint) const
        {
            if (query_rank_endpoints_)
            {
                if (endpoint >= header_.canonical_name_count)
                    throw std::out_of_range("query endpoint rank");
                return endpoint;
            }
            return atoms().at(endpoint).canonical_name_rank;
        }
        MappedColumn<QuerySmallS3Factor> query_small_s3() const { return query_small_s3_; }
        bool signed_endpoints() const noexcept
        {
            return (header_.capabilities & query_signed_endpoints_capability) != 0;
        }
        MappedColumn<std::uint8_t> clique_endpoint_signs() const { return clique_endpoint_signs_; }

        bool valid() const noexcept { return valid_; }
        const TopViewHeaderDisk &header() const;
        MappedColumn<AtomRecord> atoms() const;
        MappedColumn<std::uint64_t> alias_offsets() const;
        MappedColumn<std::uint64_t> alias_raws() const;
        MappedColumn<PairFactorRecord> pair_factors() const;
        MappedColumn<CliqueFactorRecord> cliques() const;
        MappedColumn<std::uint32_t> clique_endpoints() const;
        MappedColumn<CliqueExceptionRecord> clique_exceptions() const;
        MappedColumn<OrientedRelationRecord> oriented_relations() const;
        MappedColumn<std::uint64_t> oriented_rc_order() const;
        PairFactorCursor pair_cursor() const;
        CliqueFactorCursor clique_cursor() const;
        OrientedRelationCursor oriented_relation_cursor() const;

      private:
        MappedColumn<QuerySmallS3Factor> query_small_s3_{};
        MappedColumn<std::uint8_t> clique_endpoint_signs_{};
        bool query_rank_endpoints_ = false;
        static TopViewRef borrow_owned(const TopViewData &data, bool logical_unbound);
        bool logical_unbound_ = false;
        TopViewHeaderDisk header_{};
        MappedColumn<AtomRecord> atoms_{};
        MappedColumn<std::uint64_t> alias_offsets_{};
        MappedColumn<std::uint64_t> alias_raws_{};
        MappedColumn<PairFactorRecord> pair_factors_{};
        MappedColumn<CliqueFactorRecord> cliques_{};
        MappedColumn<std::uint32_t> clique_endpoints_{};
        MappedColumn<CliqueExceptionRecord> clique_exceptions_{};
        MappedColumn<OrientedRelationRecord> oriented_relations_{};
        MappedColumn<std::uint64_t> oriented_rc_order_{};
        bool valid_ = false;
    };

}

// Builds the table of bubble results one part of the index at a time. It lives only in memory and is never saved.
namespace spqr_partition_index::haplotype_postings
{
    class CanonicalNameNamespaceAuthority;
}

namespace spqr_partition_index::top_view::writer
{

    class ShardFactBuffer;
    struct ShardBinding;
    class ValidatedCanonicalNameNamespaceView;

    struct CanonicalAliasSpan
    {
        const std::uint64_t *data = nullptr;
        std::uint64_t size = 0;
        const std::uint8_t *packed_u32 = nullptr;
        // Before the tables for numeric names are built there is no list of node ids per name,
        // so the one node id of this name is stored here
        std::uint64_t single_raw = invalid_u64;
        std::uint64_t at(std::uint64_t index) const;
    };

    // Section with the name order and its inverse
    inline constexpr std::array<char, 8> canonical_names_section_type = {
        {'N', 'A', 'M', 'E', 'S', 'I', 'D', 'X'}};

    // Node ids per name are stored as u32 when N <= 0xffffffff, else as u64. The values are the same
    bool owned_alias_raws_are_narrow(std::uint64_t global_node_count) noexcept;

    // Names are consecutive numbers, so store only base and N,
    // and build the u32 arrays after the memory peak
    bool dense_namespace_deferral_enabled(std::uint64_t global_node_count) noexcept;

    namespace testing
    {
        // Test only. Keeps 64 bit alias ids even when they fit in 32 bits. Returns the old setting
        bool set_force_wide_owned_alias_raws(bool force) noexcept;
        // Test only. Build the numeric name table right away instead of later.
        // Returns the old setting
        bool set_force_eager_dense_namespace(bool force) noexcept;
    }

    // Memory of the name columns, for diagnostics. Zero if mapped or not built yet
    struct CanonicalNamespaceFootprint
    {
        std::uint64_t rank_bytes = 0;
        std::uint64_t raw_bytes = 0;
        std::uint64_t offset_bytes = 0;
        std::uint32_t raw_width = 0; // bytes per stored node id, 0 when none
        bool dense_deferred = false; // columns not built yet
    };

    // Only one copy exists, and it outlives all workers and section writes
    class CanonicalNameNamespaceStorage
    {
      public:
        explicit CanonicalNameNamespaceStorage(
            haplotype_postings::CanonicalNameNamespaceAuthority &&authority);
        CanonicalNameNamespaceStorage(std::uint64_t global_node_count,
                                      std::uint64_t canonical_name_count,
                                      std::array<std::uint8_t, 32> node_namespace_fingerprint,
                                      std::vector<std::uint32_t> canonical_rank_by_global_raw,
                                      std::vector<std::uint64_t> alias_offsets,
                                      std::vector<std::uint64_t> alias_raws);
        // Points into the mapped file. Checks the header right away and each element when it is read
        CanonicalNameNamespaceStorage(const void *payload, std::uint64_t bytes,
                                      std::uint64_t expected_nodes,
                                      const std::array<std::uint8_t, 32> &expected_fingerprint);
        void write_generic_index(std::ostream &out) const;
        CanonicalNameNamespaceStorage(const CanonicalNameNamespaceStorage &) = delete;
        CanonicalNameNamespaceStorage &operator=(const CanonicalNameNamespaceStorage &) = delete;
        CanonicalNameNamespaceStorage(CanonicalNameNamespaceStorage &&) = delete;
        CanonicalNameNamespaceStorage &operator=(CanonicalNameNamespaceStorage &&) = delete;

        ValidatedCanonicalNameNamespaceView view() const noexcept;
        AtomRecord query_singleton_atom(std::uint32_t canonical_rank) const;
        CanonicalNamespaceFootprint owned_footprint() const noexcept;

        // True until the tables for numeric names are built. Readers compute values meanwhile
        bool dense_deferred() const noexcept;
        // Builds those tables once (thread safe). Call before scanning in name order or saving
        void materialize() const;
        // Hash of the node id lists per name. Zero for mapped or vector built data. Builds delayed tables first
        const std::array<std::uint8_t, 32> &alias_certificate_digest() const;

      private:
        void validate_full() const;
        void bind_owned_alias_raws() noexcept;
        // Builds the tables for numeric names. Lives in haplotype_postings.cpp
        void materialize_dense_columns() const;
        std::uint64_t global_node_count_ = 0;
        std::uint64_t canonical_name_count_ = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint_{};
        // 32 bit columns. If deferred, they are filled once and then published with a release store
        mutable std::vector<std::uint32_t> canonical_rank_by_global_raw_;
        std::vector<std::uint64_t> alias_offsets_;
        // Only one id column is used, u32 if ids fit, else u64. The choice does not change later
        std::vector<std::uint64_t> alias_raws_;
        mutable std::vector<std::uint32_t> alias_raws_u32_;
        const std::uint8_t *mapped_ranks_ = nullptr;
        // u32 ranks, from the file or in memory. Null only while building them is put off
        mutable std::atomic<const std::uint8_t *> rank_column_{nullptr};
        // 32 bit node id array, mapped or in memory. Null for 64 bit data and before it is built
        mutable std::atomic<const std::uint8_t *> packed_raws_{nullptr};
        const std::uint8_t *mapped_offsets_ = nullptr;
        bool mapped_singletons_ = false;
        // Set only when built deferred, and it never changes
        dense_decimal_names::DenseDecimalNamespace dense_;
        mutable std::once_flag dense_materialized_;
        mutable std::array<std::uint8_t, 32> alias_certificate_{};

        friend class ValidatedCanonicalNameNamespaceView;
    };

    // A small handle. Copying it never copies the vectors
    // It reads columns through the object that holds them, so it still works after a delayed build
    class ValidatedCanonicalNameNamespaceView
    {
      public:
        std::uint64_t graph_nodes() const;
        std::uint64_t canonical_names() const;
        std::uint32_t rank(std::uint64_t global_raw) const;
        CanonicalAliasSpan aliases(std::uint32_t canonical_rank) const;
        bool borrows(const CanonicalNameNamespaceStorage *owner) const
        {
            require_bound();
            return storage_ == owner;
        }
        void materialize() const;

      private:
        void require_bound() const;
        const CanonicalNameNamespaceStorage *storage_ = nullptr;
        std::uint64_t global_node_count = 0;
        std::uint64_t canonical_name_count = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint{};
        const std::uint64_t *alias_offsets = nullptr;
        const std::uint64_t *alias_raws = nullptr;
        std::uint64_t alias_raw_count = 0;

        friend class CanonicalNameNamespaceStorage;
        friend class ShardFactBuffer;
        friend class ScopedSinglePairS3Storage;
        friend TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &,
                                          const ShardBinding &, std::vector<ShardFactBuffer> &&,
                                          std::uint32_t);
    };

    // Lets a factor walk store an S3 triangle with one pair in the 16 byte format. It only stores it.
    // The caller must emit all tree cuts on this same thread
    class ScopedSinglePairS3Storage
    {
      public:
        ScopedSinglePairS3Storage(const ValidatedCanonicalNameNamespaceView &, bool enabled);
        ~ScopedSinglePairS3Storage();
        ScopedSinglePairS3Storage(const ScopedSinglePairS3Storage &) = delete;
        ScopedSinglePairS3Storage &operator=(const ScopedSinglePairS3Storage &) = delete;

      private:
        const CanonicalNameNamespaceStorage *previous_ = nullptr;
    };

    struct ShardBinding
    {
        std::uint64_t shard_index = invalid_u64;
        std::uint64_t shard_offset = 0;
        std::uint64_t shard_size = 0;
        std::uint64_t shard_node_count = 0;
        std::uint64_t global_pair_begin = 0;
        std::uint64_t global_clique_begin = 0;
        std::uint64_t global_relation_begin = 0;
        bool query_rank_endpoints = false;
    };

    struct CollectorCounts
    {
        std::uint64_t pair_factors = 0;
        std::uint64_t clique_factors = 0;
        std::uint64_t clique_endpoints = 0;
        std::uint64_t clique_exceptions = 0;
        std::uint64_t signed_ultrabubble_events = 0;
        std::uint64_t directed_superbubble_events = 0;
    };

    // For one block in one query. Keys are the poles of P node skeletons, in graph ids
    // Nothing is saved
    struct QueryKnownPPairs
    {
        std::vector<std::uint32_t> slot_by_tree_node;
        std::vector<haplobubble::CanonicalTwoSepKey> raw_poles;
        std::vector<std::uint8_t> masks;
        std::vector<std::uint8_t> eligible_s3;
        // Middle node of each triangle S node, whose parent P gives the poles. Used instead of eligible_s3
        static constexpr std::uint32_t uncached_s3 = invalid_id - 1u;
        std::vector<std::uint32_t> native_s3_ranks;
        const std::uint32_t *native_s3_parents =
            nullptr; // parents of small S nodes, borrowed and read only
        bool s3_eligible(std::uint32_t node) const noexcept
        {
            if (!native_s3_ranks.empty())
                return node < native_s3_ranks.size() && native_s3_ranks[node] != invalid_id;
            return node < eligible_s3.size() && eligible_s3[node] != 0u;
        }
        std::uint64_t block = invalid_u64;
        // Sizes are fixed once set up. Threads only OR into the masks (atomically),
        // and readers wait for all of them
        bool concurrent = false;
        // Only for all with end sides. Per slot, the low 4 bits hold the side
        // combinations seen and the high 4 bits the non trivial ones
        std::vector<std::uint8_t> signed_combos;
        // Signed `all` output only. One entry per slot, with the separation sign combinations of (lo, hi),
        // taken from reserved[1]
        std::vector<std::uint8_t> two_sep_combos;
        void add(std::uint32_t owner, const haplobubble::spqr_topology::RawTopologyPair &pair);
    };

    // Built for each query, nothing is cached in the index. The finished columns are read only
    QueryKnownPPairs prepare_known_p_pairs(const spqr_view::BorrowedSpqrTree &tree,
                                           const topology_view::MappedTopologyView &topology,
                                           const topology_view::TopologyBlockRecord &block,
                                           const ValidatedCanonicalNameNamespaceView &names,
                                           std::uint64_t global_block, std::uint64_t trash_begin,
                                           unsigned preparation_workers, bool concurrent,
                                           bool compact_s3);

    // Reuses a worker's own setup between blocks. Every mask and link to the old block is reset
    void prepare_known_p_pairs_into(const spqr_view::BorrowedSpqrTree &tree,
                                    const topology_view::MappedTopologyView &topology,
                                    const topology_view::TopologyBlockRecord &block,
                                    const ValidatedCanonicalNameNamespaceView &names,
                                    std::uint64_t global_block, std::uint64_t trash_begin,
                                    unsigned preparation_workers, bool concurrent, bool compact_s3,
                                    QueryKnownPPairs &result);

    struct DirectedCandidateProbeFact
    {
        std::uint32_t source_raw_ordinal = 0;
        std::uint32_t target_raw_ordinal = 0;
        std::uint32_t rejection_mask = 0;
        std::uint8_t flags = 0;
        std::uint8_t kind = 0;
        std::uint16_t reserved = 0;
    };
    static_assert(sizeof(DirectedCandidateProbeFact) == 16u,
                  "directed candidate probe fact must stay compact");

    inline constexpr std::uint8_t directed_probe_source_reverse = 1u << 0u;
    inline constexpr std::uint8_t directed_probe_target_reverse = 1u << 1u;

    // One per worker and index part, with no lock on purpose. Merged once after all workers join
    class ShardFactBuffer final : public haplobubble::CanonicalTwoSepSink,
                                  public haplobubble::spqr_topology::RawTopologySink,
                                  public haplobubble::spqr_topology::SignedRawUltrabubbleSink,
                                  public haplobubble::spqr_topology::DirectedRawSuperbubbleSink
    {
      public:
        explicit ShardFactBuffer(const ValidatedCanonicalNameNamespaceView &names);
        ~ShardFactBuffer();
        ShardFactBuffer(const ShardFactBuffer &) = delete;
        ShardFactBuffer &operator=(const ShardFactBuffer &) = delete;
        ShardFactBuffer(ShardFactBuffer &&) noexcept;
        ShardFactBuffer &operator=(ShardFactBuffer &&) noexcept;

        void push_pair(const haplobubble::spqr_topology::RawTopologyPair &pair) override;
        void push_clique(const haplobubble::spqr_topology::RawTopologyCliqueView &clique) override;
        void push(const haplobubble::CanonicalTwoSepOccurrence &occurrence) override;
        void push_clique(const haplobubble::CanonicalTwoSepCliqueView &clique) override;
        bool supports_native_s3() const noexcept override;
        bool supports_compiled_s3() const noexcept override;
        bool try_push_compiled_s3(std::uint64_t block, std::uint32_t node,
                                  std::uint32_t parent) override;
        bool try_push_native_s3(std::uint64_t middle, std::uint64_t block, std::uint32_t node,
                                std::uint32_t parent) override;
        void push(const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event) override;
        void push(const haplobubble::spqr_topology::DirectedRawSuperbubbleEvent &event) override;
        void push_probe(const DirectedCandidateProbeFact &fact);
        void bind_known_p(QueryKnownPPairs *table) noexcept { known_p_ = table; }
        bool accepts_known_p() const noexcept override { return known_p_ != nullptr; }
        // Results carry endpoint sides unless a BareFactScope is active
        bool wants_signed_endpoints() const noexcept override { return sided_; }
        void push_known_p_pair(std::uint32_t owner,
                               const haplobubble::spqr_topology::RawTopologyPair &pair) override;
        void push_known_p_clique(
            std::uint32_t owner,
            const haplobubble::spqr_topology::RawTopologyCliqueView &clique) override;
        void finish_known_p(const QueryKnownPPairs &table);

        const CollectorCounts &counts() const noexcept { return counts_; }
        bool empty() const noexcept;

      private:
        struct RankedPair;
        struct RankedClique;
        struct RankedRelation;
        struct RawClique;
        struct DirectedJoinState;
        void push_native_s3_rank(std::uint32_t middle_rank, std::uint32_t parent,
                                 std::uint32_t slot);

        ValidatedCanonicalNameNamespaceView names_{};
        std::vector<haplobubble::CanonicalTwoSepKey> universe_pairs_;
        QueryKnownPPairs *known_p_ = nullptr; // borrowed for one block only
        std::vector<RankedPair> known_p_pairs_;
        std::vector<QuerySmallS3Factor> query_small_s3_;
        std::vector<RawClique> universe_cliques_;
        std::vector<haplobubble::spqr_topology::RawTopologyPair> overlay_pairs_;
        std::vector<RawClique> overlay_cliques_;
        std::vector<haplobubble::spqr_topology::SignedRawUltrabubbleEvent> ultrabubble_events_;
        std::vector<haplobubble::spqr_topology::DirectedRawSuperbubbleEvent> superbubble_events_;
        std::vector<DirectedCandidateProbeFact> directed_candidate_probes_;
        std::unique_ptr<DirectedJoinState> directed_join_;
        CollectorCounts counts_{};
        bool minimum_c0_elision_ = false;
        bool sided_ = true;
        std::vector<std::uint64_t> two_sep_scratch_;
        std::vector<haplobubble::spqr_topology::RawTopologyCliqueException>
            two_sep_exception_scratch_;
        std::uint64_t elided_c0_pairs_ = 0;
        std::uint64_t elided_c0_cliques_ = 0;
        std::uint64_t elided_c0_endpoints_ = 0;
        std::uint64_t elided_c0_exclusions_ = 0;

        friend class ShardWorkerBuffers;
        friend TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &,
                                          const ShardBinding &, std::vector<ShardFactBuffer> &&,
                                          std::uint32_t);
    };

    // Each callback must pick its own cell by worker_index. No shared fallback
    class ShardWorkerBuffers
    {
      public:
        ShardWorkerBuffers(const ValidatedCanonicalNameNamespaceView &names, std::uint32_t workers,
                           std::uint32_t lanes = 3u);
        ShardFactBuffer &at(std::uint32_t worker_index);
        ShardFactBuffer &at_lane(std::uint32_t worker_index, std::uint32_t lane);
        // Experimental. True only if BF_TOPVIEW_ONLINE_DIRECTED_JOIN asked for it
        bool prepare_directed_join(std::uint32_t workers = 1u);
        // Call after producers join. Counts buffer sizes. Not a limit on later scratch
        bool fits_overlap_payload(std::uint64_t limit) const noexcept;
        std::vector<ShardFactBuffer> release() &&;

      private:
        std::uint32_t lane_count_ = 3u;
        std::uint32_t workers_ = 0u;
        std::vector<ShardFactBuffer> buffers_;
    };

    // Finishes one part of the index. Output is already sorted, so reloading only needs to merge
    TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &names,
                               const ShardBinding &binding,
                               std::vector<ShardFactBuffer> &&worker_buffers,
                               std::uint32_t workers = 1u);

    // Final step. Prefix offsets follow the order of the index parts, never the caller's order
    // Also merges reverse complement events
    std::vector<TopViewData> finalize_top_view_catalogue(
        const std::vector<spqr_partition_index::ShardDescriptor> &descriptors,
        std::vector<TopViewData> &&reduced_shards);

    // Same, for data used only by queries. Descriptors must have offset and size 0,
    // and the result cannot be saved
    std::vector<TopViewData> finalize_logical_top_view_catalogue(
        const std::vector<spqr_partition_index::ShardDescriptor> &descriptors,
        std::vector<TopViewData> &&reduced_shards);

    // The index parts must already be in `outer`. Writes one section per part
    void write_top_view_catalogue(spqr_partition_index::Writer &outer,
                                  std::vector<TopViewData> &&reduced_shards);

}

// Runs queries on saved SPQR trees and writes the bubbles from memory
namespace haplobubble
{

    // --factors-out is read by an outside tool, so a first pass writes plain factors.
    // The TSV with end sides is built after it, so their memory does not add up
    class BareFactorExportPass
    {
      public:
        BareFactorExportPass();
        ~BareFactorExportPass();
        BareFactorExportPass(const BareFactorExportPass &) = delete;
        BareFactorExportPass &operator=(const BareFactorExportPass &) = delete;

      private:
        unsigned bare_scope_token_ = 0u;
    };

    class FactorExportSuppressed
    {
      public:
        FactorExportSuppressed();
        ~FactorExportSuppressed();
        FactorExportSuppressed(const FactorExportSuppressed &) = delete;
        FactorExportSuppressed &operator=(const FactorExportSuppressed &) = delete;

      private:
        std::string saved_;
    };

    struct PartitionTopViewStreamResult;

    // Folder gives DIR/endpoint_haplotypes.tsv, and file gives STEM.endpoint_haplotypes.tsv next to it
    // Names that are too long are cut and get a hash added (see README)
    std::string endpoint_haplotypes_path(const std::string &tsv_path, bool directory_output);

    // One final pair as `stats query --expand-pairs` gives it, with masks, strength, counts
    // first < second (by bytes). A segment is never paired with itself
    struct PartitionPresencePair
    {
        std::string_view first;
        std::string_view second;
        std::uint8_t topology_mask = 0u;
        std::uint8_t nontrivial_topology_mask = 0u;
        StrengthClass strength = StrengthClass::Unknown;
        std::uint64_t h_first = 0u;
        std::uint64_t h_second = 0u;
        std::uint64_t shared = 0u;
    };

    class PartitionPresencePairConsumer
    {
      public:
        virtual ~PartitionPresencePairConsumer() = default;
        // Called once per pair, in increasing (first, second) order
        virtual void push(const PartitionPresencePair &pair) = 0;
    };

    // While alive, queries on this thread send their pairs here, not to a TSV
    // Not reentrant
    class ScopedPartitionPresencePairCapture
    {
      public:
        explicit ScopedPartitionPresencePairCapture(PartitionPresencePairConsumer &consumer);
        ~ScopedPartitionPresencePairCapture();
        ScopedPartitionPresencePairCapture(const ScopedPartitionPresencePairCapture &) = delete;
        ScopedPartitionPresencePairCapture &
        operator=(const ScopedPartitionPresencePairCapture &) = delete;
        std::uint64_t delivered() const noexcept;
        bool completed() const noexcept;
    };

    // Queries the saved trees. Bubble factors are kept only during this call
    PartitionTopViewStreamResult compute_partition_spqr_to_tsv(const std::string &,
                                                               const std::string &,
                                                               CompactSelection, bool,
                                                               std::uint32_t);

    // Same query on an index that is already open. Keep it open and unchanged until done
    // Each call does the work again and keeps nothing after
    PartitionTopViewStreamResult
    compute_partition_spqr_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                  const std::string &output_path, CompactSelection selection,
                                  bool include_trivial, std::uint32_t workers);

    struct PartitionTopViewMergeCertificate
    {
        std::uint32_t reader_version = 1u;
        std::uint64_t shards = 0u;
        std::uint64_t canonical_names = 0u;
        std::uint64_t atom_records = 0u;
        std::uint64_t alias_raws = 0u;
        std::uint64_t pair_factors = 0u;
        std::uint64_t clique_factors = 0u;
        std::uint64_t clique_endpoints = 0u;
        std::uint64_t clique_exceptions = 0u;
        std::uint64_t oriented_relations = 0u;
        std::uint64_t base_factor_occurrences = 0u;
        std::uint64_t base_unique_pairs = 0u;
        std::uint64_t oriented_unique_rows = 0u;
        std::uint64_t exact_key_merges = 0u;
        std::uint64_t final_rows = 0u;
        std::uint64_t iso_rows = 0u;
        std::uint64_t allo_rows = 0u;
        std::uint64_t unknown_rows = 0u;
        std::uint64_t profile_cache_misses = 0u;
        std::uint64_t union_profiles = 0u;
        std::uint64_t peak_factor_heap_entries = 0u;
        bool minimum_projection = false;
        std::uint64_t selected_physical_pairs = 0u;
    };

    struct PartitionTopViewStreamResult
    {
        PartitionAllStreamCertificate writer{};
        PartitionTopViewMergeCertificate merge{};
    };

    // Only for debugging, so use compute_partition_spqr_to_tsv instead
    PartitionTopViewStreamResult reload_partition_top_view_to_tsv(const std::string &outer_v4_path,
                                                                  const std::string &output_path,
                                                                  CompactSelection selection,
                                                                  bool include_trivial);

    // Writes the TSV straight from in memory data. All inputs must outlive the call
    PartitionTopViewStreamResult stream_prepared_top_view_to_tsv(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        const std::string &output_path, CompactSelection selection, bool include_trivial,
        std::uint32_t workers = 1u);

    void validate_partition_top_view_merge_certificate(
        const PartitionTopViewMergeCertificate &certificate,
        const PartitionAllStreamCertificate &writer);

    // Visits each non trivial pair from memory, one at a time (no fast count)
    // Names are only valid during the callback
    using PreparedPairConsumer =
        std::function<void(const PartitionAllRow &, std::string_view, std::string_view)>;
    void visit_prepared_top_view_pairs(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        const PreparedPairConsumer &consume);

    // For stats only. Writes all query data in full, never as an index section
    // Unlike the TSV, a pair can be checked without listing every pair of a clique
    using PreparedQueryProfileConsumer =
        std::function<void(std::uint32_t, const std::vector<std::uint64_t> &)>;
    void export_prepared_top_view_query_factors(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output);
    void export_prepared_top_view_query_factors(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output, const PreparedQueryProfileConsumer &consume_profile);

    // Stats only, one JSON line per non trivial site, sorted by name pair.
    // Topology bits are snarl=1, superbubble=2, ultrabubble=4, 2 separation=8
    void export_prepared_top_view_query_sites(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output);

    std::optional<std::uint64_t> compute_gfa_superbubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial);

    std::optional<std::uint64_t> compute_gfa_ultrabubbles_to_tsv(const std::string &path,
                                                                 std::uint32_t threads,
                                                                 const std::string &output_path,
                                                                 bool include_trivial);
    std::optional<std::uint64_t> try_reload_spqr_superbubbles(const std::string &path,
                                                              const std::string &output_path,
                                                              std::uint32_t threads,
                                                              bool include_trivial);
    std::optional<std::uint64_t> try_reload_spqr_snarls(const std::string &path,
                                                        const std::string &output_path,
                                                        bool include_trivial,
                                                        std::uint32_t threads);
    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const std::string &path,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads = 1u);

    // Queries for one bubble type on an open index. Same rules as above
    // nullopt means not supported, so fail and do not fall back to the path API
    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_partition_index::MappedPartitionViews &mapped,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial);
    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_partition_index::MappedPartitionViews &mapped,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads);
    std::uint64_t
    reload_spqr_ultrabubbles_to_tsv(const spqr_partition_index::MappedPartitionViews &mapped,
                                    const std::string &output_path, bool include_trivial,
                                    std::uint32_t threads = 1u);

    // Same queries on a structure just built in memory, which must outlive the call
    // all, isobubbles and allobubbles need include_haplotypes. Superbubbles need include_directed
    PartitionTopViewStreamResult
    compute_partition_spqr_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                  const std::string &output_path, CompactSelection selection,
                                  bool include_trivial, std::uint32_t workers);
    std::optional<std::uint64_t>
    try_reload_spqr_superbubbles(const spqr_index::NativeStructuralReady &ready,
                                 const std::string &output_path, std::uint32_t threads,
                                 bool include_trivial);
    std::optional<std::uint64_t>
    try_reload_spqr_snarls(const spqr_index::NativeStructuralReady &ready,
                           const std::string &output_path, bool include_trivial,
                           std::uint32_t threads);
    std::uint64_t reload_spqr_ultrabubbles_to_tsv(const spqr_index::NativeStructuralReady &ready,
                                                  const std::string &output_path,
                                                  bool include_trivial, std::uint32_t threads = 1u);

}
