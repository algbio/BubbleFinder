// Haplobubble pairs. What each class of pair means, and the steps that make and write them.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "util/haplobubble.hpp"
#include "util/run_reports.hpp"

// Decides if a pair of nodes is an isobubble, an allobubble or unknown, from the paths that visit each node.
namespace bfcore::haplobubble
{

    enum class NativeClass : std::uint8_t
    {
        Iso = 0,
        Allo = 1,
        Unknown = 2,
    };

    struct EndpointEvidence
    {
        std::string name;
        std::vector<std::uint64_t> single_visit_paths;
        std::vector<std::uint64_t> multi_visit_paths;
    };

    struct PairSemantics
    {
        NativeClass native_class = NativeClass::Unknown;
        std::uint64_t h_first = 0;
        std::uint64_t h_second = 0;
        std::uint64_t shared = 0;
        std::uint64_t first_only = 0;
        std::uint64_t second_only = 0;
        std::uint64_t ambiguous = 0;
    };

    PairSemantics classify_native(const EndpointEvidence &first, const EndpointEvidence &second);
    NativeClass classify_native(std::uint64_t h_first, std::uint64_t h_second,
                                std::uint64_t first_only, std::uint64_t second_only) noexcept;
    std::string_view native_class_name(NativeClass value) noexcept;
    void validate_endpoint_evidence(const EndpointEvidence &endpoint);

    // Writes the list of haplotype bubble pairs in one standard order.

    struct PairOccurrence
    {
        std::string first;
        std::string second;
        std::string orientation;
        std::uint8_t topology_mask = 0;
        bool trivial = false;
    };

    struct PairDataset
    {
        std::vector<EndpointEvidence> endpoints;
        std::vector<PairOccurrence> occurrences;
    };

    struct CanonicalPair
    {
        std::string pair_id;
        std::string first;
        std::string second;
        PairSemantics semantics;
        std::vector<std::string> orientations;
        std::uint8_t topology_mask = 0;
        bool observed_trivial = false;
        bool observed_nontrivial = false;
    };

    struct CanonicalPairSummary
    {
        std::uint64_t pair_count = 0;
        std::uint64_t iso_count = 0;
        std::uint64_t allo_count = 0;
        std::uint64_t unknown_count = 0;
        std::string semantic_sha256;
    };

    std::vector<CanonicalPair> canonicalize_pairs(const PairDataset &input);
    CanonicalPairSummary write_canonical_pairs(const std::filesystem::path &pairs_csv,
                                               const std::filesystem::path &summary_json,
                                               const PairDataset &input,
                                               std::string_view input_mode);

}

// Writes the pair results from the SPQR index to the pair file.
struct Context;

namespace bfcore::haplobubble
{

    bool maybe_run_pair_export(const Context &context,
                               const std::vector<::haplobubble::EvidencePath> &paths,
                               const ::haplobubble::CompactCandidates &candidates);

    bool maybe_run_pair_export(const Context &context,
                               const ::haplobubble::CompactEvidence &evidence,
                               const ::haplobubble::CompactIdCandidates &candidates);

}

// Runs the export of haplotype bubble pairs, to a file or to a stream.
struct Context;

namespace bfcore::haplobubble
{

    enum class InputMode
    {
        GraphOff,
        GraphOn,
        Spqri
    };

    struct PairExportRequest
    {
        InputMode input_mode = InputMode::GraphOff;
        std::filesystem::path input;
        std::filesystem::path pairs_csv;
        std::filesystem::path summary_json;
        std::filesystem::path benchmark_sidecar;
        std::string run_id;
    };

    using DatasetProducer =
        std::function<PairDataset(const PairExportRequest &, BenchmarkSidecar *)>;

    CanonicalPairSummary run_pair_export(const PairExportRequest &request,
                                         const DatasetProducer &producer);
    std::string_view input_mode_name(InputMode mode) noexcept;

    // Rewrites the command name and drops the export only flags. Other flags are kept
    void preprocess_haplobubble_pairs_cli(int &argc, char **argv);
    void configure_haplobubble_pairs_after_parse(Context &context);
    bool pair_export_requested() noexcept;
    const PairExportRequest &current_pair_export_request();

}
