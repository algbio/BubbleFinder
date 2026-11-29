// Output of the all command. Gives each bubble pair its class and writes the TSV while it is made, so the whole
// list is never kept in memory. It can also merge the TSV files of several parts again.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "util/index_haplotypes.hpp"
#include "util/all_topology.hpp"

// Classifies every pair of a partitioned index as isobubble or allobubble, using the lists
// of haplotypes that visit each node.
namespace spqr_partition_index
{
    class MappedPartitionViews;
}

namespace haplobubble
{

    inline constexpr std::uint32_t invalid_partition_profile_id = ~std::uint32_t{0};

    struct PartitionAllRow
    {
        NameId first = 0;
        NameId second = 0;
        StrengthClass strength = StrengthClass::Unknown;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::uint32_t first_profile = invalid_partition_profile_id;
        std::uint32_t second_profile = invalid_partition_profile_id;
        bool first_reverse = false;
        bool second_reverse = false;
        // Used only for signed output. 0 prints '.' on both ends, and 1 + q prints the signs of combo q.
        // Always 0 without --signed-endpoints
        std::uint8_t signs = 0;
    };
    static_assert(sizeof(PartitionAllRow) == 28u, "partition rows keep their layout");

    struct PartitionAllClassifierCertificate
    {
        std::uint32_t classifier_version = 2;
        CompactSelection selection = CompactSelection::All;
        CanonicalTwoSepVisitCertificate pair_visit{};
        std::uint64_t raw_nodes = 0;
        std::uint64_t canonical_names = 0;
        std::uint64_t referenced_raw_nodes = 0;
        std::uint64_t alias_profile_checks = 0;
        std::uint64_t input_pairs = 0;
        std::uint64_t topology_clique_queries = 0;
        std::uint64_t matched_topology_clique_factors = 0;
        std::uint64_t matched_topology_clique_exceptions = 0;
        std::uint64_t matched_topology_clique_full_exclusions = 0;
        std::uint64_t iso_pairs = 0;
        std::uint64_t allo_pairs = 0;
        std::uint64_t unknown_pairs = 0;
        std::uint64_t emitted_pairs = 0;
    };

    // Counts of the final output rows, kept apart from the classifier counts. Oriented output adds rows
    struct PartitionAllMaterializationCertificate
    {
        std::uint32_t materialization_version = 1;
        bool oriented_output = false;
        std::uint64_t output_names = 0;
        std::uint64_t source_rows = 0;
        std::uint64_t overlay_rows = 0;
        std::uint64_t exact_key_merges = 0;
        std::uint64_t output_rows = 0;
        std::uint64_t iso_rows = 0;
        std::uint64_t allo_rows = 0;
        std::uint64_t unknown_rows = 0;
    };

    class PartitionAllRowSink
    {
      public:
        virtual ~PartitionAllRowSink() = default;
        virtual void push(const PartitionAllRow &row) = 0;
    };

    // Holds the names too, so rows stay valid after the input files are closed
    class PartitionAllRows
    {
      public:
        const std::vector<std::string> &names() const noexcept
        {
            return materialization_.oriented_output ? output_names_ : canonical_.candidates().names;
        }
        const std::string &name(NameId id) const;
        const std::vector<PartitionAllRow> &rows() const noexcept { return rows_; }
        const PartitionAllClassifierCertificate &certificate() const noexcept
        {
            return certificate_;
        }
        const PartitionAllMaterializationCertificate &materialization_certificate() const noexcept
        {
            return materialization_;
        }

      private:
        friend PartitionAllRows
        classify_partitioned_all(CanonicalPartitionTwoSep &&,
                                 const spqr_partition_index::haplotype_postings::View &,
                                 CompactSelection);
        friend PartitionAllRows
        classify_mapped_partition_strict(const spqr_partition_index::MappedPartitionViews &,
                                         CompactSelection);

        CanonicalPartitionTwoSep canonical_;
        std::vector<std::string> output_names_;
        std::vector<PartitionAllRow> rows_;
        PartitionAllClassifierCertificate certificate_{};
        PartitionAllMaterializationCertificate materialization_{};
    };

    // Look up once which haplotypes pass each endpoint, then walk all pairs in sorted order
    PartitionAllClassifierCertificate
    classify_partitioned_all_stream(const CanonicalPartitionTwoSep &canonical,
                                    const spqr_partition_index::haplotype_postings::View &postings,
                                    CompactSelection selection, PartitionAllRowSink &sink);

    // Wrapper that collects the stream above into rows
    PartitionAllRows
    classify_partitioned_all(CanonicalPartitionTwoSep &&canonical,
                             const spqr_partition_index::haplotype_postings::View &postings,
                             CompactSelection selection);

    // Writes the all, isobubbles and allobubbles TSV files as rows arrive

    struct PartitionAllStreamSinkSpec
    {
        CompactSelection selection = CompactSelection::All;
        std::string path;
    };

    struct PartitionAllStreamSinkCertificate
    {
        CompactSelection selection = CompactSelection::All;
        std::uint64_t emitted_pairs = 0;
    };

    struct PartitionAllStreamCertificate
    {
        std::uint32_t writer_version = 3;
        bool include_trivial = false;
        // Set by --signed-endpoints. Rows written with the '.' placeholder are counted below
        bool signed_endpoints = false;
        std::uint64_t unsigned_placeholder_rows = 0;
        std::uint64_t canonical_names = 0;
        // Counts all pairs before the all, isobubble, allobubble or -T filters. A clique adds all its pairs
        std::uint64_t input_pairs = 0;
        std::uint64_t iso_pairs = 0;
        std::uint64_t allo_pairs = 0;
        std::uint64_t unknown_pairs = 0;
        // Pairs actually written. A clique counts all its pairs but is written as one line
        std::uint64_t rendered_pairs = 0;
        std::uint64_t rendered_iso_pairs = 0;
        std::uint64_t rendered_allo_pairs = 0;
        std::uint64_t rendered_unknown_pairs = 0;
        // same order as the outputs given
        std::vector<PartitionAllStreamSinkCertificate> sinks;
    };

    enum class PartitionAllFactorKind : std::uint8_t
    {
        Clique = 1u,
        Bipartite = 2u,
        CliqueExcept = 3u,
        BipartiteExcept = 4u,
        Exception = 5u,
        Exclude = 6u,
    };

    struct PartitionAllFactorRow
    {
        PartitionAllFactorKind kind = PartitionAllFactorKind::Clique;
        std::vector<NameId> left;
        std::vector<NameId> right;
        StrengthClass strength = StrengthClass::Unknown;
        std::uint8_t topology_mask = 0;
        std::uint8_t nontrivial_topology_mask = 0;
        std::uint64_t represented_pairs = 0;
        bool left_reverse = false;
        bool right_reverse = false;
        // Only filled in signed mode. 0 is '+', 1 is '-', 2 is '.'
        std::vector<std::uint8_t> left_signs;
        std::vector<std::uint8_t> right_signs;
    };

    class PartitionAllStreamWriter;

    // Called once, and it must push every pair once, in order, whatever output was asked for
    using PartitionAllRowStream = std::function<void(PartitionAllStreamWriter &)>;

    // Appends the escaped name of one id in [0, canonical_names). The mapped file must stay open
    using PartitionAllNameAppender = std::function<void(NameId, std::string &)>;

    // Use only when the isobubble or allobubble set is known to be empty. Writes just the header
    void write_empty_haplotype_selection_atomic(CompactSelection selection,
                                                const std::string &output_path);

    PartitionAllStreamCertificate
    write_partition_all_streams_atomic(const std::vector<PartitionAllStreamSinkSpec> &sinks,
                                       const std::vector<std::string> &names, bool include_trivial,
                                       const PartitionAllRowStream &producer);

    PartitionAllStreamCertificate write_partition_all_streams_atomic_mapped(
        const std::vector<PartitionAllStreamSinkSpec> &sinks, std::uint64_t canonical_names,
        const PartitionAllNameAppender &append_name, bool include_trivial,
        const PartitionAllRowStream &producer);

    // Exists only during one producer call. Each row is formatted once and sent to every output
    class PartitionAllStreamWriter
    {
      public:
        PartitionAllStreamWriter(const PartitionAllStreamWriter &) = delete;
        PartitionAllStreamWriter &operator=(const PartitionAllStreamWriter &) = delete;
        PartitionAllStreamWriter(PartitionAllStreamWriter &&) = delete;
        PartitionAllStreamWriter &operator=(PartitionAllStreamWriter &&) = delete;

        void push(const PartitionAllRow &row);
        void push_factor(const PartitionAllFactorRow &row);

        // Merges runs of consecutive ranks without sorting names. Call before the first row
        void use_canonical_endpoint_ranges_only();

        // Builds clique rows in parallel and writes them in order. Pair rows are not allowed here.
        // The name appender must be thread safe. The calling thread also does work
        void factor_batches(
            std::uint64_t count, std::uint32_t workers,
            const std::function<void(std::uint64_t, PartitionAllStreamWriter &)> &producer);

        // Same, but pair rows are allowed. Split only between whole groups
        void ordered_row_batches(
            std::uint64_t count, std::uint32_t workers,
            const std::function<void(std::uint64_t, PartitionAllStreamWriter &)> &producer);

      private:
        void
        run_batches(std::uint64_t count, std::uint32_t workers,
                    const std::function<void(std::uint64_t, PartitionAllStreamWriter &)> &producer,
                    bool ordered_pairs);
        struct Impl;

        explicit PartitionAllStreamWriter(Impl *implementation) noexcept;

        Impl *implementation_ = nullptr;

        friend PartitionAllStreamCertificate
        write_partition_all_streams_atomic(const std::vector<PartitionAllStreamSinkSpec> &,
                                           const std::vector<std::string> &, bool,
                                           const PartitionAllRowStream &);
        friend PartitionAllStreamCertificate
        write_partition_all_streams_atomic_mapped(const std::vector<PartitionAllStreamSinkSpec> &,
                                                  std::uint64_t, const PartitionAllNameAppender &,
                                                  bool, const PartitionAllRowStream &);
    };

    // Each file is replaced atomically, but not all files together
    // If a later one fails, an earlier one may already be in place

    // Merges oriented pair rows from several sources into one sorted list.

    // Endpoint order matters for directed superbubbles, so it is not sorted here
    struct PartitionAllOrientedKey
    {
        NameId first = 0;
        NameId second = 0;
        bool first_reverse = false;
        bool second_reverse = false;
    };

    bool operator==(const PartitionAllOrientedKey &left,
                    const PartitionAllOrientedKey &right) noexcept;
    bool operator!=(const PartitionAllOrientedKey &left,
                    const PartitionAllOrientedKey &right) noexcept;
    bool operator<(const PartitionAllOrientedKey &left,
                   const PartitionAllOrientedKey &right) noexcept;

    PartitionAllOrientedKey partition_all_oriented_key(const PartitionAllRow &row) noexcept;
    PartitionAllOrientedKey reverse_complement(PartitionAllOrientedKey key) noexcept;

    struct PartitionAllOrientedOverlayCertificate
    {
        std::uint32_t overlay_version = 2;
        std::uint64_t input_superbubble_events = 0;
        std::uint64_t unique_superbubble_keys = 0;
        std::uint64_t duplicate_superbubble_events = 0;
        std::uint64_t input_ultrabubble_events = 0;
        std::uint64_t unique_ultrabubble_keys = 0;
        std::uint64_t duplicate_ultrabubble_events = 0;
        std::uint64_t reverse_complement_collapses = 0;
        std::uint64_t emitted_rows = 0;
        std::uint64_t emitted_superbubble_rows = 0;
        std::uint64_t emitted_ultrabubble_rows = 0;
        std::uint64_t superbubble_key_gate_checks = 0;
    };

    // Directed superbubbles merge only when the ordered key is the same.
    // A key and its reverse complement give one ultrabubble class. A missing reverse is never added
    struct PartitionAllOrientedOverlay
    {
        std::vector<PartitionAllRow> rows;
        std::vector<PartitionAllOrientedKey> accepted_superbubble_keys;
        PartitionAllOrientedOverlayCertificate certificate{};
    };

    PartitionAllOrientedOverlay
    reduce_partition_all_oriented_events(std::vector<PartitionAllRow> directed_superbubbles,
                                         std::vector<PartitionAllRow> signed_ultrabubbles);

    struct PartitionAllOrientedMergeCertificate
    {
        std::uint32_t merger_version = 1;
        std::uint64_t bidirected_input_rows = 0;
        std::uint64_t oriented_overlay_rows = 0;
        std::uint64_t exact_key_merges = 0;
        std::uint64_t emitted_rows = 0;
    };

    // Merges the sorted bidirected rows with the sorted oriented rows. Bidirected rows
    // drop their superbubble and ultrabubble bits, and the oriented rows add them
    class PartitionAllOrientedRowMerger final : public PartitionAllRowSink
    {
      public:
        PartitionAllOrientedRowMerger(const PartitionAllOrientedOverlay &overlay,
                                      const std::vector<NameId> &bidirected_name_remap,
                                      PartitionAllRowSink &output);
        ~PartitionAllOrientedRowMerger();

        PartitionAllOrientedRowMerger(const PartitionAllOrientedRowMerger &) = delete;
        PartitionAllOrientedRowMerger &operator=(const PartitionAllOrientedRowMerger &) = delete;

        void push(const PartitionAllRow &row) override;
        PartitionAllOrientedMergeCertificate finish();

      private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}
