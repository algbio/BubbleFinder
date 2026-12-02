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
#include <functional>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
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
                                  std::uint64_t explicit_pairs, bool generic)
                : sites_(sites), cliques_(cliques), explicit_pairs_(explicit_pairs),
                  generic_(generic)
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
                    output << "{\"schema\":\""
                           << (generic_ ? "bubblefinder-stats-native-reported-sites/1"
                                        : "bubblefinder-batch-primary-reported-sites/1")
                           << "\","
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
            bool generic_;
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

        std::unique_ptr<Context> execute_topology_context(Analysis analysis, unsigned threads,
                                                          const std::function<void()> &materialize,
                                                          const std::function<void()> &solve)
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
                materialize();
                solve();
            }
            return context;
        }

        template <class Candidates> std::uint64_t checked_site_count(const Candidates &candidates)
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

        // Gives each endpoint name a small id. Keeps the found cliques as they are, even those of size two
        haplobubble::CompactIdCandidates
        intern_native_factors(const haplobubble::CompactCandidates &input)
        {
            haplobubble::CompactIdCandidates result;
            std::unordered_map<std::string, haplobubble::NameId> names;
            const auto side = [&](const haplobubble::Endpoint &endpoint)
            {
                auto found = names.find(endpoint.name);
                if (found == names.end())
                {
                    if (result.names.size() >= std::numeric_limits<haplobubble::NameId>::max())
                        throw std::overflow_error("native factor name domain exceeds u32");
                    const auto id = static_cast<haplobubble::NameId>(result.names.size());
                    result.names.push_back(endpoint.name);
                    found = names.emplace(endpoint.name, id).first;
                }
                return haplobubble::CompactSide{found->second, endpoint.reverse};
            };
            result.snarls.reserve(input.snarls.size());
            for (const auto &source : input.snarls)
            {
                haplobubble::CompactIdSnarlClique target;
                target.default_nontrivial = source.default_nontrivial;
                target.trivial_pairs = source.trivial_pairs;
                target.endpoints.reserve(source.endpoints.size());
                for (const auto &endpoint : source.endpoints)
                    target.endpoints.push_back(side(endpoint));
                result.snarls.push_back(std::move(target));
            }
            result.explicit_pairs.reserve(input.explicit_pairs.size());
            for (const auto &pair : input.explicit_pairs)
                result.explicit_pairs.push_back({side(pair.first), side(pair.second),
                                                 pair.topology_mask,
                                                 pair.nontrivial_topology_mask});
            return result;
        }

        std::unique_ptr<AnalysisArtifact>
        collect_artifact(Analysis analysis, std::unique_ptr<Context> context, bool generic)
        {
            if (analysis == Analysis::ReportedSpqrSites)
            {
                const auto candidates = haplobubble::extract_snarl_factors(*context);
                const std::uint64_t site_count = checked_site_count(candidates);
                return std::make_unique<ReportedSitesArtifact>(
                    site_count, static_cast<std::uint64_t>(candidates.snarls.size()),
                    static_cast<std::uint64_t>(candidates.explicit_pairs.size()), generic);
            }
            if (analysis == Analysis::HaplotypeClassification)
            {
                const auto candidates =
                    intern_native_factors(haplobubble::extract_snarl_factors(*context));
                if (!context->spqrIndex)
                    throw std::runtime_error("native analysis lost its index owner");
                const auto evidence = haplobubble::compact_evidence_from_spqri(*context->spqrIndex);
                auto compact = haplobubble::build_compact_index(
                    evidence, candidates, haplobubble::CompactSelection::All, false, false, false);
                return std::make_unique<HaplotypeArtifact>(std::move(compact));
            }
            return std::make_unique<TopologyArtifact>(std::move(context));
        }

    }

    std::unique_ptr<AnalysisArtifact>
    execute_native_factor_analysis(Analysis analysis, const haplobubble::CompactCandidates &factors,
                                   const haplobubble::CompactEvidence &evidence)
    {
        if (analysis == Analysis::ReportedSpqrSites)
            return std::make_unique<ReportedSitesArtifact>(
                checked_site_count(factors), static_cast<std::uint64_t>(factors.snarls.size()),
                static_cast<std::uint64_t>(factors.explicit_pairs.size()), true);
        if (analysis == Analysis::HaplotypeClassification)
        {
            const auto candidates = intern_native_factors(factors);
            return std::make_unique<HaplotypeArtifact>(haplobubble::build_compact_index(
                evidence, candidates, haplobubble::CompactSelection::All, false, false, false));
        }
        throw std::invalid_argument(
            "native factor artifact requires reported-sites or haplotype-classification");
    }

    std::unique_ptr<AnalysisArtifact>
    execute_native_analysis(Analysis analysis, std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                            unsigned threads, const std::function<void()> &solve)
    {
        if (!index || threads == 0)
            throw std::invalid_argument("native analysis requires an owner and workers");
        auto context = execute_topology_context(
            analysis, threads, [&] { GraphIO::consumeRawReadySpqrIndex(std::move(index)); }, solve);
        return collect_artifact(analysis, std::move(context), true);
    }

}
