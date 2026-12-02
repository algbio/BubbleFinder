// Batch sessions load one index once and run several analyses on it, so the index is not read again for each one.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "util/spqr_index.hpp"
#include "util/haplobubble.hpp"

// A batch session loads the index of one dataset once, then runs several analyses on it and times each one.
namespace bfcore::batch
{

    inline constexpr std::string_view kReadyStateSemanticId =
        "bubblefinder-batch-raw-indexed-spqr-tree/1";
    inline constexpr std::string_view kPrimaryOnlyAuthority =
        "bubblefinder-batch-primary-only-abcd/1";

    enum class Dataset
    {
        D01,
        D02,
        D04,
        D07
    };
    enum class Workflow
    {
        A,
        B,
        C,
        D
    };
    enum class Analysis
    {
        Snarls,
        Superbubbles,
        Ultrabubbles,
        ReportedSpqrSites,
        HaplotypeClassification,
    };

    enum class AnalysisStatus
    {
        Pass
    };
    enum class ReadyRoute
    {
        NativeSource,
        Spqri
    };

    struct Binding
    {
        bool frozen = false;
        std::string authority;
        std::string semantic_id;
        std::string primary_cli;
        std::string blocked_reason;
    };

    struct ReadyStateDescriptor
    {
        Dataset dataset = Dataset::D02;
        ReadyRoute route = ReadyRoute::NativeSource;
        std::string semantic_id;
        bool raw_graph_profile = false;
        bool indices_built = false;
        bool transients_released = false;
        bool has_haplotype_paths = false;
    };

    class ReadyState
    {
      public:
        virtual ~ReadyState() = default;
        virtual const ReadyStateDescriptor &descriptor() const noexcept = 0;
    };

    class ReadyStateLoader
    {
      public:
        virtual ~ReadyStateLoader() = default;
        virtual std::unique_ptr<ReadyState> build_native_once() = 0;
        virtual std::unique_ptr<ReadyState> load_spqri_once() = 0;
    };

    class AnalysisArtifact
    {
      public:
        virtual ~AnalysisArtifact() = default;
        virtual std::string_view suffix() const noexcept = 0;
        virtual void publish(const std::filesystem::path &target) = 0;
    };

    class AnalysisBackend
    {
      public:
        virtual ~AnalysisBackend() = default;
        virtual Binding binding(Analysis analysis) const = 0;
        virtual std::unique_ptr<AnalysisArtifact> execute(Analysis analysis, ReadyState &state) = 0;
    };

    struct SessionRequest
    {
        Dataset dataset = Dataset::D02;
        Workflow workflow = Workflow::B;
        // Set for new A and C runs. Empty for B and D, which run their analyses in a fixed order
        std::optional<Analysis> selected_analysis;
        std::filesystem::path output_directory;
        std::string ready_state_semantic_id;
        std::filesystem::path input_path;
        unsigned threads = 0;
    };

    struct AnalysisRecord
    {
        Analysis analysis = Analysis::Snarls;
        AnalysisStatus status = AnalysisStatus::Pass;
        std::uint64_t analysis_ns = 0;
        std::uint64_t cumulative_ns = 0;
        std::uint64_t publication_ns = 0;
        std::filesystem::path output;
        Binding binding;
    };

    struct SessionResult
    {
        Dataset dataset = Dataset::D02;
        Workflow workflow = Workflow::B;
        ReadyRoute ready_route = ReadyRoute::NativeSource;
        std::uint64_t ready_state_ns = 0;
        std::uint64_t total_analysis_ns = 0;
        std::uint64_t total_measured_ns = 0;
        std::uint64_t total_publication_ns = 0;
        std::uint64_t process_wall_ns = 0;
        std::uint64_t first_result_ns = 0;
        std::uint64_t included_cost_ns = 0;
        std::uint64_t excluded_cost_ns = 0;
        std::uint64_t breakeven_task_count = 0;
        std::vector<AnalysisRecord> analyses;
    };

    class UnfrozenBinding final : public std::runtime_error
    {
      public:
        UnfrozenBinding(Analysis analysis, std::string authority, std::string reason);
        Analysis analysis() const noexcept { return analysis_; }
        const std::string &authority() const noexcept { return authority_; }

      private:
        Analysis analysis_;
        std::string authority_;
    };

    const std::vector<Analysis> &canonical_analysis_order();
    std::vector<Analysis> applicable_analyses(Dataset dataset);
    std::vector<Analysis> requested_analyses(const SessionRequest &request);
    bool is_applicable(Dataset dataset, Analysis analysis) noexcept;
    bool is_fresh(Workflow workflow) noexcept;
    bool uses_native_source(Workflow workflow) noexcept;
    const char *to_string(Dataset dataset) noexcept;
    const char *to_string(Workflow workflow) noexcept;
    const char *to_string(ReadyRoute route) noexcept;
    const char *to_string(Analysis analysis) noexcept;
    const char *to_string(AnalysisStatus status) noexcept;
    const char *initial_state(Workflow workflow) noexcept;
    const char *cost_class(Workflow workflow) noexcept;
    const char *inclusion_class(Workflow workflow) noexcept;
    const char *exclusion_class(Workflow workflow) noexcept;

    SessionResult run_session(const SessionRequest &request, ReadyStateLoader &loader,
                              AnalysisBackend &backend);

    // Tells the batch code, for each analysis, which command runs it and if it may run.

    Binding v3_binding(Analysis analysis);

}

// Runs the batch analyses on one loaded SPQR index, so the index is built or loaded only once.
// Defined in src/main.cpp
void solveCurrentGraph();

namespace bfcore::batch
{

    // Runs the analysis using only the given candidate pairs and haplotype paths
    std::unique_ptr<AnalysisArtifact>
    execute_native_factor_analysis(Analysis analysis, const haplobubble::CompactCandidates &factors,
                                   const haplobubble::CompactEvidence &evidence);

    // Runs one stats request and takes over the index from the caller
    std::unique_ptr<AnalysisArtifact>
    execute_native_analysis(Analysis analysis, std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                            unsigned threads, const std::function<void()> &solve);

    class IndexedReadyState final : public ReadyState
    {
      public:
        IndexedReadyState(ReadyStateDescriptor descriptor,
                          std::shared_ptr<spqr_index::IndexedSpqrTree> index);

        const ReadyStateDescriptor &descriptor() const noexcept override { return descriptor_; }
        const std::shared_ptr<spqr_index::IndexedSpqrTree> &index() const noexcept
        {
            return index_;
        }

      private:
        ReadyStateDescriptor descriptor_;
        std::shared_ptr<spqr_index::IndexedSpqrTree> index_;
    };

    // Runs the stats analyses (topology, sites and `all`) on one loaded SPQR index
    // Each analysis gets its own short lived wrapper around that index
    class V3TopologyBackend final : public AnalysisBackend
    {
      public:
        explicit V3TopologyBackend(unsigned threads);
        Binding binding(Analysis analysis) const override;
        std::unique_ptr<AnalysisArtifact> execute(Analysis analysis, ReadyState &state) override;

      private:
        unsigned threads_;
    };

}
