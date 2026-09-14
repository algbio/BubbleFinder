// The top view is the table of bubble results of one query, built from the SPQR trees of an index. It is only kept
// in memory, never saved in the .spqri file, and every output of the query is written from it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iosfwd>
#include <limits>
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

// Bubble structure facts saved in partitioned .spqri files, so they reload fast
// No names, haplotypes or final output rows are saved here
namespace spqr_partition_index::top_view
{

    inline constexpr SectionType top_view_section_type = {'T', 'O', 'P', 'V', 'I', 'E', 'W', '\0'};
    inline constexpr std::array<char, 8> magic = {'B', 'F', 'T', 'O', 'P', 'V', 'W', '\0'};
    inline constexpr std::uint32_t format_version = 1u;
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
    inline constexpr std::uint64_t known_capabilities = required_capabilities;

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

    static_assert(sizeof(TopViewArrayRefDisk) == 16, "TOPVIEW array references must be stable");
    static_assert(sizeof(TopViewPreambleDisk) == 16, "TOPVIEW preamble must be stable");
    static_assert(sizeof(TopViewHeaderDisk) == 352, "TOPVIEW header must be stable");
    static_assert(sizeof(AtomRecord) == 16, "TOPVIEW atoms must be stable");
    static_assert(sizeof(PairFactorRecord) == 16, "TOPVIEW pair factors must be stable");
    static_assert(sizeof(CliqueFactorRecord) == 32, "TOPVIEW clique factors must be stable");
    static_assert(sizeof(CliqueExceptionRecord) == 12, "TOPVIEW clique exceptions must be stable");
    static_assert(sizeof(OrientedRelationRecord) == 16, "TOPVIEW oriented events must be stable");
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

    struct TopViewData
    {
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
    void write_top_view(std::ostream &out, const TopViewData &data);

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

    template <class T> class OrdinalCursor
    {
      public:
        OrdinalCursor() = default;
        OrdinalCursor(MappedColumn<T> column, std::uint64_t global_begin) noexcept
            : column_(column), global_begin_(global_begin)
        {
        }
        bool empty() const noexcept { return position_ == column_.size; }
        const T &value() const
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
        CanonicalNameNamespaceStorage(const CanonicalNameNamespaceStorage &) = delete;
        CanonicalNameNamespaceStorage &operator=(const CanonicalNameNamespaceStorage &) = delete;
        CanonicalNameNamespaceStorage(CanonicalNameNamespaceStorage &&) = delete;
        CanonicalNameNamespaceStorage &operator=(CanonicalNameNamespaceStorage &&) = delete;

        ValidatedCanonicalNameNamespaceView view() const noexcept;

      private:
        void validate_full() const;
        std::uint64_t global_node_count_ = 0;
        std::uint64_t canonical_name_count_ = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint_{};
        std::vector<std::uint32_t> canonical_rank_by_global_raw_;
        std::vector<std::uint64_t> alias_offsets_;
        std::vector<std::uint64_t> alias_raws_;

        friend class ValidatedCanonicalNameNamespaceView;
    };

    // small handle, cheap to copy, and notices if the name table changed under it
    class ValidatedCanonicalNameNamespaceView
    {
      public:
        std::uint64_t graph_nodes() const;
        std::uint64_t canonical_names() const;
        std::uint32_t rank(std::uint64_t global_raw) const;
        CanonicalAliasSpan aliases(std::uint32_t canonical_rank) const;

      private:
        void require_bound() const;
        const CanonicalNameNamespaceStorage *storage_ = nullptr;
        std::uint64_t global_node_count = 0;
        std::uint64_t canonical_name_count = 0;
        std::array<std::uint8_t, 32> node_namespace_fingerprint{};
        const std::uint32_t *canonical_rank_by_raw = nullptr;
        const std::uint64_t *alias_offsets = nullptr;
        const std::uint64_t *alias_raws = nullptr;
        std::uint64_t alias_raw_count = 0;

        friend class CanonicalNameNamespaceStorage;
        friend class ShardFactBuffer;
        friend TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &,
                                          const ShardBinding &, std::vector<ShardFactBuffer> &&);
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
        void push(const haplobubble::spqr_topology::SignedRawUltrabubbleEvent &event) override;
        void push(const haplobubble::spqr_topology::DirectedRawSuperbubbleEvent &event) override;

        const CollectorCounts &counts() const noexcept { return counts_; }
        bool empty() const noexcept;

      private:
        struct RankedPair;
        struct RankedClique;
        struct RankedRelation;
        struct RawClique;

        ValidatedCanonicalNameNamespaceView names_{};
        std::vector<haplobubble::CanonicalTwoSepKey> universe_pairs_;
        std::vector<RawClique> universe_cliques_;
        std::vector<haplobubble::spqr_topology::RawTopologyPair> overlay_pairs_;
        std::vector<RawClique> overlay_cliques_;
        std::vector<haplobubble::spqr_topology::SignedRawUltrabubbleEvent> ultrabubble_events_;
        std::vector<haplobubble::spqr_topology::DirectedRawSuperbubbleEvent> superbubble_events_;
        CollectorCounts counts_{};

        friend TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &,
                                          const ShardBinding &, std::vector<ShardFactBuffer> &&);
    };

    // Each callback must pick its own cell by worker_index. No shared fallback
    class ShardWorkerBuffers
    {
      public:
        ShardWorkerBuffers(const ValidatedCanonicalNameNamespaceView &names, std::uint32_t workers);
        ShardFactBuffer &at(std::uint32_t worker_index);
        std::vector<ShardFactBuffer> release() &&;

      private:
        std::vector<ShardFactBuffer> buffers_;
    };

    // Finishes one part of the index. Output is already sorted, so reloading only needs to merge
    TopViewData finalize_shard(const ValidatedCanonicalNameNamespaceView &names,
                               const ShardBinding &binding,
                               std::vector<ShardFactBuffer> &&worker_buffers);

    // The index parts must already be written to the file. Writes one bubble result section per part
    void write_top_view_catalogue(spqr_partition_index::Writer &outer,
                                  std::vector<TopViewData> &&reduced_shards);

}

// Runs queries on saved SPQR trees and writes the bubbles from memory
namespace haplobubble
{

    struct PartitionTopViewStreamResult;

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

    // stats only, writes factors without listing each clique's pairs
    void export_prepared_top_view_query_factors(
        const std::vector<spqr_partition_index::top_view::TopViewData> &top_views,
        const gfa_wide::Graph &names,
        const spqr_partition_index::haplotype_postings::PreparedProfileView &postings,
        std::FILE *output);

    // stats only, with one JSONL line per site, sorted by name pair
    // topology bits are snarl=1, superbubble=2, ultrabubble=4, 2 separation=8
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
