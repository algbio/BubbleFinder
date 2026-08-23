// Batch sessions load one index once and run several analyses on it, so the index is not read again for each one.
#pragma once

#include <memory>

#include "batch/session.hpp"
#include "util/spqr_index.hpp"

// Runs the batch analyses on one loaded SPQR index, so the index is built or loaded only once.
// Defined in src/main.cpp
void solveCurrentGraph();

namespace bfcore::batch
{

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

    // Runs the snarl, superbubble and ultrabubble analyses on one shared SPQR index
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
