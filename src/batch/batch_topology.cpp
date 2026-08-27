// Runs one batch analysis on the loaded index and writes its output file.
// The analyses are snarls, superbubbles, ultrabubbles, SPQR sites and haplotype classes.
#include "batch/batch.hpp"

#include "io/graph_io.hpp"
#include "util/context.hpp"
#include "util/haplobubble.hpp"
#include "util/haplobubble_spqri_paths.hpp"
#include "util/spqr_rust_all.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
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

        class ReportedSitesArtifact final : public AnalysisArtifact
        {
          public:
            ReportedSitesArtifact(std::uint64_t sites, std::uint64_t cliques,
                                  std::uint64_t explicit_pairs)
                : sites_(sites), cliques_(cliques), explicit_pairs_(explicit_pairs)
            {
            }

            std::string_view suffix() const noexcept override { return ".json"; }

            void publish(const std::filesystem::path &target) override
            {
                const std::filesystem::path partial = target.string() + ".partial";
                std::error_code error;
                if (std::filesystem::exists(target, error) ||
                    std::filesystem::exists(partial, error))
                {
                    throw std::runtime_error(
                        "batch-session refuses to replace reported-site output or partial");
                }
                try
                {
                    std::ofstream output(partial,
                                         std::ios::out | std::ios::binary | std::ios::trunc);
                    if (!output)
                    {
                        throw std::runtime_error("cannot create reported-site output partial");
                    }
                    output << "{\"schema\":\"bubblefinder-batch-primary-reported-sites/1\","
                           << "\"reported_spqr_site_count\":" << sites_
                           << ",\"snarl_clique_count\":" << cliques_
                           << ",\"explicit_pair_count\":" << explicit_pairs_
                           << ",\"output_comparison_performed\":false}\n";
                    output.close();
                    if (!output)
                    {
                        throw std::runtime_error("cannot finish reported-site output partial");
                    }
                    std::filesystem::rename(partial, target, error);
                    if (error)
                    {
                        throw std::runtime_error("cannot publish reported-site output: " +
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
            std::uint64_t sites_;
            std::uint64_t cliques_;
            std::uint64_t explicit_pairs_;
        };

        class HaplotypeArtifact final : public AnalysisArtifact
        {
          public:
            explicit HaplotypeArtifact(haplobubble::CompactIndex index) : index_(std::move(index))
            {
            }

            std::string_view suffix() const noexcept override { return ".bfpairs"; }

            void publish(const std::filesystem::path &target) override
            {
                const std::filesystem::path partial = target.string() + ".partial";
                std::error_code error;
                if (std::filesystem::exists(target, error) ||
                    std::filesystem::exists(partial, error))
                {
                    throw std::runtime_error(
                        "batch-session refuses to replace haplotype output or partial");
                }
                std::FILE *output = nullptr;
                try
                {
                    output = std::fopen(partial.c_str(), "wb");
                    if (output == nullptr)
                    {
                        throw std::runtime_error("cannot create haplotype output partial");
                    }
                    haplobubble::write_compact_index(output, index_);
                    if (std::fflush(output) != 0 || std::fclose(output) != 0)
                    {
                        output = nullptr;
                        throw std::runtime_error("cannot finish haplotype output partial");
                    }
                    output = nullptr;
                    std::filesystem::rename(partial, target, error);
                    if (error)
                    {
                        throw std::runtime_error("cannot publish haplotype output: " +
                                                 error.message());
                    }
                }
                catch (...)
                {
                    if (output != nullptr)
                        std::fclose(output);
                    std::error_code ignored;
                    std::filesystem::remove(partial, ignored);
                    throw;
                }
            }

          private:
            haplobubble::CompactIndex index_;
        };

        Context::BubbleType bubble_type(Analysis analysis)
        {
            switch (analysis)
            {
            case Analysis::Snarls:
            case Analysis::ReportedSpqrSites:
            case Analysis::HaplotypeClassification:
                return Context::BubbleType::SNARL;
            case Analysis::Superbubbles:
                return Context::BubbleType::SUPERBUBBLE;
            case Analysis::Ultrabubbles:
                return Context::BubbleType::ULTRABUBBLE;
            }
            throw std::logic_error("unknown batch-session analysis");
        }

        std::unique_ptr<Context>
        execute_topology_context(Analysis analysis, IndexedReadyState &ready, unsigned threads)
        {
            auto context = std::make_unique<Context>();
            context->threads = threads;
            context->threadsExplicit = true;
            context->bubbleType = bubble_type(analysis);
            context->inputFormat = Context::InputFormat::SpqrIndex;
            context->directedSuperbubbles = false;
            context->doubledUltrabubbles = false;
            context->includeTrivial = false;
            context->compactOutputChains = false;
            context->weakSuperbubbles = false;
            context->spqrWeakUltrabubbles = false;
            context->strictBubbleMode = Context::StrictBubbleMode::None;
            context->spCompressMode =
                (analysis == Analysis::Snarls || analysis == Analysis::ReportedSpqrSites ||
                 analysis == Analysis::HaplotypeClassification)
                    ? Context::SpCompressMode::MacroDirect
                    : Context::SpCompressMode::Off;
            context->skipCanonicalizeRoot = analysis == Analysis::Snarls ||
                                            analysis == Analysis::ReportedSpqrSites ||
                                            analysis == Analysis::HaplotypeClassification;
            ::spqr_set_canonicalize_root_enabled(context->skipCanonicalizeRoot ? 0u : 1u);
            {
                ContextOverride use_context(*context);
                GraphIO::materializeRawReadySpqrIndex(ready.index());
                solveCurrentGraph();
            }
            return context;
        }

        std::uint64_t checked_site_count(const haplobubble::CompactIdCandidates &candidates)
        {
            std::uint64_t count = 0;
            for (const auto &clique : candidates.snarls)
            {
                if (!clique.default_nontrivial || clique.endpoints.size() < 2)
                    continue;
                const auto size = static_cast<std::uint64_t>(clique.endpoints.size());
                if (size > std::numeric_limits<std::uint64_t>::max() / (size - 1))
                {
                    throw std::overflow_error("batch-session reported-site count overflow");
                }
                std::uint64_t pairs = size * (size - 1) / 2;
                const auto trivial = static_cast<std::uint64_t>(clique.trivial_pairs.size());
                if (trivial > pairs)
                {
                    throw std::runtime_error(
                        "batch-session snarl clique has more trivial exceptions than pairs");
                }
                pairs -= trivial;
                if (pairs > std::numeric_limits<std::uint64_t>::max() - count)
                {
                    throw std::overflow_error("batch-session reported-site count overflow");
                }
                count += pairs;
            }
            for (const auto &pair : candidates.explicit_pairs)
            {
                if (pair.nontrivial_topology_mask == 0)
                    continue;
                if (count == std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error("batch-session reported-site count overflow");
                }
                ++count;
            }
            return count;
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

        auto context = execute_topology_context(analysis, *ready, threads_);
        if (analysis == Analysis::ReportedSpqrSites)
        {
            const auto candidates = haplobubble::extract_snarl_factors_id(*context);
            const std::uint64_t site_count = checked_site_count(candidates);
            return std::make_unique<ReportedSitesArtifact>(
                site_count, static_cast<std::uint64_t>(candidates.snarls.size()),
                static_cast<std::uint64_t>(candidates.explicit_pairs.size()));
        }
        if (analysis == Analysis::HaplotypeClassification)
        {
            const auto candidates = haplobubble::extract_snarl_factors_id(*context);
            const auto evidence = haplobubble::compact_evidence_from_spqri(*ready->index());
            auto compact = haplobubble::build_compact_index(
                evidence, candidates, haplobubble::CompactSelection::All, false, false, false);
            return std::make_unique<HaplotypeArtifact>(std::move(compact));
        }
        return std::make_unique<TopologyArtifact>(std::move(context));
    }

}
