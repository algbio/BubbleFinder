// Runs one batch analysis on the loaded index and writes its output file.
// The analyses are snarls, superbubbles, ultrabubbles, SPQR sites and haplotype classes.
#include "batch/batch.hpp"

#include "batch/batch_bindings.hpp"
#include "io/graph_io.hpp"
#include "util/context.hpp"
#include "util/spqr_rust_all.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace bfcore::batch
{
    namespace
    {

        class TopologyArtifact final : public AnalysisArtifact
        {
          public:
            explicit TopologyArtifact(std::unique_ptr<Context> context)
                : context_(std::move(context))
            {
            }

            std::string_view suffix() const noexcept override { return ".txt"; }

            void publish(const std::filesystem::path &target) override
            {
                const std::filesystem::path partial = target.string() + ".partial";
                std::error_code error;
                if (std::filesystem::exists(target, error) ||
                    std::filesystem::exists(partial, error))
                {
                    throw std::runtime_error(
                        "batch-session refuses to replace a topology output or partial");
                }
                try
                {
                    {
                        std::ofstream output(partial,
                                             std::ios::out | std::ios::binary | std::ios::trunc);
                        if (!output)
                        {
                            throw std::runtime_error(
                                "cannot create batch-session topology output partial");
                        }
                        ContextOverride use_context(*context_);
                        GraphIO::writeSuperbubbles(output);
                        output.flush();
                        if (!output)
                        {
                            throw std::runtime_error(
                                "cannot finish batch-session topology output partial");
                        }
                    }
                    std::filesystem::rename(partial, target, error);
                    if (error)
                    {
                        throw std::runtime_error("cannot publish batch-session topology output: " +
                                                 error.message());
                    }
                }
                catch (...)
                {
                    std::error_code ignored;
                    std::filesystem::remove(partial, ignored);
                    throw;
                }
            }

          private:
            std::unique_ptr<Context> context_;
        };

        Context::BubbleType bubble_type(Analysis analysis)
        {
            switch (analysis)
            {
            case Analysis::Snarls:
                return Context::BubbleType::SNARL;
            case Analysis::Superbubbles:
                return Context::BubbleType::SUPERBUBBLE;
            case Analysis::Ultrabubbles:
                return Context::BubbleType::ULTRABUBBLE;
            case Analysis::ReportedSpqrSites:
            case Analysis::HaplotypeClassification:
                break;
            }
            throw UnfrozenBinding(analysis, v3_binding(analysis).authority,
                                  v3_binding(analysis).blocked_reason);
        }

    }

    IndexedReadyState::IndexedReadyState(ReadyStateDescriptor descriptor,
                                         std::shared_ptr<spqr_index::IndexedSpqrTree> index)
        : descriptor_(std::move(descriptor)), index_(std::move(index))
    {
        if (!index_)
        {
            throw std::invalid_argument("batch-session IndexedReadyState cannot own a null index");
        }
    }

    V3TopologyBackend::V3TopologyBackend(unsigned threads) : threads_(threads)
    {
        if (threads_ == 0)
        {
            throw std::invalid_argument("batch-session thread count must be positive");
        }
    }

    Binding V3TopologyBackend::binding(Analysis analysis) const
    {
        return v3_binding(analysis);
    }

    std::unique_ptr<AnalysisArtifact> V3TopologyBackend::execute(Analysis analysis,
                                                                 ReadyState &state)
    {
        auto *ready = dynamic_cast<IndexedReadyState *>(&state);
        if (ready == nullptr)
        {
            throw std::invalid_argument("V3 batch-session backend requires IndexedReadyState");
        }
        const Binding contract = binding(analysis);
        if (!contract.frozen)
        {
            throw UnfrozenBinding(analysis, contract.authority, contract.blocked_reason);
        }

        auto context = std::make_unique<Context>();
        context->threads = threads_;
        context->threadsExplicit = true;
        context->bubbleType = bubble_type(analysis);
        context->inputFormat = Context::InputFormat::SpqrIndex;
        // use the same defaults as the normal command line
        context->directedSuperbubbles = false;
        context->doubledUltrabubbles = false;
        context->includeTrivial = false;
        context->compactOutputChains = false;
        context->weakSuperbubbles = false;
        context->spqrWeakUltrabubbles = false;
        context->strictBubbleMode = Context::StrictBubbleMode::None;
        context->spCompressMode = analysis == Analysis::Snarls
                                      ? Context::SpCompressMode::MacroDirect
                                      : Context::SpCompressMode::Off;
        context->skipCanonicalizeRoot = analysis == Analysis::Snarls;
        ::spqr_set_canonicalize_root_enabled(context->skipCanonicalizeRoot ? 0u : 1u);
        {
            ContextOverride use_context(*context);
            GraphIO::materializeRawReadySpqrIndex(ready->index());
            solveCurrentGraph();
        }
        return std::make_unique<TopologyArtifact>(std::move(context));
    }

}
