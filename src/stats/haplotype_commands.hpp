// Stats commands that need the haplotype paths of an index, the bubble files they write and the provenance of
// each bubble.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "stats/requests.hpp"
#include "util/ready_state.hpp"
#include "stats/provenance/provenance.hpp"
#include "util/haplobubble.hpp"

// Handles the stats ready and stats query commands.
// They build or load the index, run one analysis and write a report.
namespace bubblefinder::stats
{
    using NativeReadyFactory = std::function<bfcore::ready_state::ReadyState(const ReadyRequest &)>;
    // Returns -1 and does nothing for any command or format it does not handle
    int maybe_run_partitioned_native_cli(int argc, char **argv);
    int maybe_run_native_artifact_cli(int argc, char **argv, const NativeReadyFactory &prepare,
                                      const std::function<void()> &solve);
}

// Command line entry for the haplotype export and class export.
namespace spqr_partition_index
{
    class MappedPartitionViews;
}

namespace bubblefinder::stats
{

    // Uses the same factor code as the `classes` command, without reading a TSV or the source again
    haplobubble::CompactCandidates
    extract_partition_native_factors(const spqr_partition_index::MappedPartitionViews &,
                                     unsigned threads);
    haplobubble::CompactEvidence
    partition_native_haplotype_evidence(const spqr_partition_index::MappedPartitionViews &);

    // This candidate set is not the same as the all/allobubble/isobubble pairs, on purpose
    inline constexpr const char *provenance_candidate_universe =
        "oriented-native-union-alt-filtered-normalized-separators/v1";

    // By default `all` reports nontrivial oriented pairs, a pair and its reverse complement once
    inline constexpr const char *current_all_candidate_universe =
        "current-all-oriented-nontrivial-pairs/v1";

    struct ProvenanceExportOptions
    {
        std::filesystem::path source, mapping, output_directory, staging_parent;
        std::string source_sha256, mapping_sha256;
        provenance::ExportBinding binding;
        provenance::ExportBundleNames names;
        unsigned threads = 0;
    };

    // Parses only `stats export --records` and returns nullopt for other stats records
    // All options are required
    std::optional<ProvenanceExportOptions> parse_provenance_export_cli(int argc, char **argv);

    // solve_native must call solveCurrentGraph(). It runs on a fresh Context,
    // and the caller's Context and settings are put back even on failure
    provenance::ExportBundlePublication
    run_provenance_export(const ProvenanceExportOptions &,
                          const std::function<void()> &solve_native);

    struct ClassExportOptions
    {
        std::filesystem::path source, output, report;
        std::filesystem::path index;
        std::string index_sha256;
        std::string source_sha256, candidate_universe, selection;
        std::string sp_compress = "macro-direct";
        unsigned threads = 0;
        bool include_trivial = false;
    };
    struct ClassExportPublication
    {
        std::filesystem::path output, report;
        std::string artifact_sha256, report_sha256;
        std::uint64_t artifact_bytes = 0, report_bytes = 0;
    };
    std::optional<ClassExportOptions> parse_class_export_cli(int argc, char **argv);
    // Exports haplotype classes for each pair. The report is written last,
    // so a missing report means the export did not finish
    ClassExportPublication run_class_export(const ClassExportOptions &,
                                            const std::function<void()> &solve_native);

    std::optional<int> maybe_run_provenance_cli(int argc, char **argv,
                                                const std::function<void()> &solve_native);

}
