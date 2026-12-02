// Runs an analysis on a loaded SPQR index and writes the result.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>

namespace spqr_index
{
    class IndexedSpqrTree;
}

namespace bfcore::batch
{
    enum class Analysis
    {
        Snarls,
        Superbubbles,
        Ultrabubbles,
        ReportedSpqrSites,
    };

    struct ReportedSites
    {
        std::uint64_t sites = 0;
        std::uint64_t cliques = 0;

        void add_clique(std::uint64_t members, std::uint64_t trivial_pairs);
        void add(const ReportedSites &other);
    };

    class AnalysisArtifact
    {
      public:
        virtual ~AnalysisArtifact() = default;
        virtual void publish(const std::filesystem::path &target) = 0;
    };

    std::unique_ptr<AnalysisArtifact> make_reported_sites_artifact(ReportedSites counts);
    std::unique_ptr<AnalysisArtifact>
    execute_native_analysis(Analysis analysis, std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                            unsigned threads, const std::function<void()> &solve);
}
