// Runs bubble searches on a loaded index and writes the results or counts.
#include "batch/batch.hpp"

#include "io/graph_io.hpp"
#include "util/context.hpp"
#include "util/spqr_partition_index.hpp"
#include "util/spqr_rust_all.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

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
            explicit ReportedSitesArtifact(ReportedSites counts) : counts_(counts) {}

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
                    output << "{\"schema\":\"bubblefinder-stats-native-reported-sites/1\","
                           << "\"reported_spqr_site_count\":" << counts_.sites
                           << ",\"snarl_clique_count\":" << counts_.cliques
                           << ",\"explicit_pair_count\":0,\"output_comparison_performed\":false}\n";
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
            ReportedSites counts_;
        };

        Context::BubbleType bubble_type(Analysis analysis)
        {
            switch (analysis)
            {
            case Analysis::Snarls:
            case Analysis::ReportedSpqrSites:
                return Context::BubbleType::SNARL;
            case Analysis::Superbubbles:
                return Context::BubbleType::SUPERBUBBLE;
            case Analysis::Ultrabubbles:
                return Context::BubbleType::ULTRABUBBLE;
            }
            throw std::logic_error("unknown batch-session analysis");
        }

        std::unique_ptr<Context> execute_topology_context(
            Analysis analysis, unsigned threads,
            std::unique_ptr<spqr_index::IndexedSpqrTree> index, const std::function<void()> &solve)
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
            context->spCompressMode =
                (analysis == Analysis::Snarls || analysis == Analysis::ReportedSpqrSites)
                    ? Context::SpCompressMode::MacroDirect
                    : Context::SpCompressMode::Off;
            context->skipCanonicalizeRoot = analysis == Analysis::Snarls ||
                                            analysis == Analysis::ReportedSpqrSites;
            ::spqr_set_canonicalize_root_enabled(context->skipCanonicalizeRoot ? 0u : 1u);
            {
                ContextOverride use_context(*context);
                GraphIO::consumeRawReadySpqrIndex(std::move(index));
                solve();
            }
            return context;
        }

        constexpr std::uint32_t invalid_unique_neighbor() noexcept
        {
            return std::numeric_limits<std::uint32_t>::max();
        }

        struct TrashNeighbors
        {
            std::uint32_t first = invalid_unique_neighbor();
            std::uint32_t second = invalid_unique_neighbor();
            std::uint32_t third = invalid_unique_neighbor();
        };

        void build_trash_node_flags(const Context &context, std::size_t node_count,
                                           std::vector<std::uint8_t> &is_trash)
        {
            is_trash.assign(node_count, 0u);
            const std::size_t compact_trash_count =
                std::min(is_trash.size(), context.isTrashNodeByIndex.size());
            std::copy_n(context.isTrashNodeByIndex.begin(), compact_trash_count, is_trash.begin());
            for (const auto &item : context.node2name)
            {
                if (item.first.idx < node_count && item.second == "_trash" &&
                    is_trash[item.first.idx] == 0u)
                {
                    is_trash[item.first.idx] = 1u;
                }
            }
        }

        void add_unique_neighbor_candidate(std::uint8_t &count, spqr_compat::node &slot,
                                           spqr_compat::node candidate)
        {
            if (count > 1u)
                return;
            if (count == 0u || slot == candidate)
            {
                slot = candidate;
                if (count == 0u)
                    ++count;
            }
            else
            {
                ++count;
            }
        }

        void add_trash_neighbor(TrashNeighbors &neighbors, std::uint32_t candidate)
        {
            const std::uint32_t invalid = invalid_unique_neighbor();
            if (candidate == neighbors.first || candidate == neighbors.second ||
                candidate == neighbors.third)
            {
                return;
            }
            if (neighbors.first == invalid)
            {
                neighbors.first = candidate;
            }
            else if (neighbors.second == invalid)
            {
                neighbors.second = candidate;
            }
            else if (neighbors.third == invalid)
            {
                // Three are enough because removing the current node still leaves two
                neighbors.third = candidate;
            }
        }

        void build_unique_real_neighbors(const Context &context,
                                         std::vector<std::uint32_t> &unique_plus,
                                         std::vector<std::uint32_t> &unique_minus)
        {
            const std::size_t node_count = context.G.numberOfNodes();
            const std::uint32_t invalid = invalid_unique_neighbor();
            if (node_count == 0u)
            {
                unique_plus.clear();
                unique_minus.clear();
                return;
            }

            unique_plus.assign(node_count, invalid);
            unique_minus.assign(node_count, invalid);
            std::vector<std::uint8_t> is_trash;
            build_trash_node_flags(context, node_count, is_trash);

            std::vector<TrashNeighbors> trash_neighbors(node_count);
            for (spqr_compat::node trash : context.G.nodes)
            {
                if (is_trash[trash.idx] == 0u)
                    continue;
                TrashNeighbors &neighbors = trash_neighbors[trash.idx];
                context.G.forEachAdj(trash,
                                     [&](spqr_compat::node other, spqr_compat::edge)
                                     {
                                         const std::uint32_t candidate = other.idx;
                                         if (candidate >= node_count || is_trash[candidate] != 0u)
                                             return;
                                         add_trash_neighbor(neighbors, candidate);
                                     });
            }

            for (spqr_compat::node u : context.G.nodes)
            {
                spqr_compat::node nbr_plus{nullptr};
                spqr_compat::node nbr_minus{nullptr};
                std::uint8_t count_plus = 0u;
                std::uint8_t count_minus = 0u;

                context.G.forEachAdj(
                    u,
                    [&](spqr_compat::node other, spqr_compat::edge edge)
                    {
                        const auto types = edgePartTypes(context, edge);
                        const EdgePartType type_at_u =
                            context.G.source(edge) == u ? types.first : types.second;
                        std::uint8_t *count = nullptr;
                        spqr_compat::node *slot = nullptr;
                        if (type_at_u == EdgePartType::PLUS)
                        {
                            count = &count_plus;
                            slot = &nbr_plus;
                        }
                        else if (type_at_u == EdgePartType::MINUS)
                        {
                            count = &count_minus;
                            slot = &nbr_minus;
                        }
                        else
                        {
                            return;
                        }

                        if (*count > 1u)
                            return;
                        const bool other_is_trash =
                            other.idx < is_trash.size() && is_trash[other.idx] != 0u;
                        if (other_is_trash)
                        {
                            const TrashNeighbors &neighbors = trash_neighbors[other.idx];
                            const auto add_from_trash = [&](std::uint32_t candidate)
                            {
                                if (candidate == invalid || candidate == u.idx)
                                    return;
                                add_unique_neighbor_candidate(*count, *slot,
                                                              spqr_compat::node{candidate});
                            };
                            add_from_trash(neighbors.first);
                            add_from_trash(neighbors.second);
                            add_from_trash(neighbors.third);
                        }
                        else
                        {
                            add_unique_neighbor_candidate(*count, *slot, other);
                        }
                    });

                if (count_plus == 1u)
                    unique_plus[u.idx] = nbr_plus.idx;
                if (count_minus == 1u)
                    unique_minus[u.idx] = nbr_minus.idx;
            }
        }

        const std::string *
        spqr_string_name_lookup(const std::vector<std::pair<std::uint32_t, std::string>> &names,
                                std::uint32_t node)
        {
            const auto found = std::lower_bound(names.begin(), names.end(), node,
                                                [](const auto &item, std::uint32_t value)
                                                { return item.first < value; });
            return found != names.end() && found->first == node ? &found->second : nullptr;
        }

        std::string resolve_packed_node_name(const Context &context, std::uint32_t node,
                                             const std::string *direct_name,
                                             const std::string *sparse_name,
                                             const std::string *spqr_sparse_name)
        {
            if (direct_name != nullptr)
                return *direct_name;

            if (context.directSpqrInputGraphUsesIndexNames && context.spqrIndex &&
                node < context.spqrIndex->graph_node_count())
            {
                const auto &index = *context.spqrIndex;
                const std::uint32_t node_count = index.graph_node_count();
                if (index.node_names.size() == node_count)
                {
                    std::string name = index.name(index.node_names[node]);
                    return spqr_generated_name::is_trash_name(name, node) ? std::string("_trash")
                                                                          : name;
                }
                if (index.has_compact_numeric_graph_node_names())
                {
                    bool numeric_valid = spqr_sparse_name == nullptr;
                    if (numeric_valid && !index.graph_node_numeric_name_valid.empty())
                    {
                        if (node >= index.graph_node_numeric_name_valid.size())
                        {
                            throw std::runtime_error(
                                "SPQR index numeric graph node validity table is truncated");
                        }
                        numeric_valid = index.graph_node_numeric_name_valid[node] != 0;
                    }
                    if (numeric_valid)
                    {
                        const std::uint64_t numeric = index.graph_node_numeric_name_at(node);
                        return index.uses_oriented_numeric_graph_node_names()
                                   ? spqr_index::IndexedSpqrTree::oriented_numeric_graph_node_name(
                                         numeric)
                                   : std::to_string(numeric);
                    }
                    if (spqr_sparse_name != nullptr)
                    {
                        return spqr_generated_name::is_trash_name(*spqr_sparse_name, node)
                                   ? std::string("_trash")
                                   : *spqr_sparse_name;
                    }
                }
                return std::to_string(node);
            }

            if (node < context.nodeNamesByIndex.size() && !context.nodeNamesByIndex[node].empty())
            {
                return context.nodeNamesByIndex[node];
            }
            if (node < context.isTrashNodeByIndex.size() && context.isTrashNodeByIndex[node] != 0u)
            {
                return "_trash";
            }
            const bool numeric_available = node < context.nodeNumericNamesByIndex.size() &&
                                           (context.nodeNumericNameValidByIndex.empty() ||
                                            (node < context.nodeNumericNameValidByIndex.size() &&
                                             context.nodeNumericNameValidByIndex[node] != 0u));
            if (numeric_available && sparse_name == nullptr)
            {
                const std::uint64_t numeric = context.nodeNumericNamesByIndex[node];
                if (spqr_index::graph_profile_is_oriented_double(context.spqrIndexInputGraphView))
                {
                    return spqr_index::IndexedSpqrTree::oriented_numeric_graph_node_name(numeric);
                }
                return std::to_string(numeric);
            }
            if (sparse_name != nullptr)
                return *sparse_name;
            return std::to_string(node);
        }

        struct SnarlEnd
        {
            std::string name;
            std::uint32_t node = invalid_unique_neighbor();
            std::uint8_t sign = 0;
        };

        ReportedSites count_reported_sites(const Context &context)
        {
            std::vector<std::uint32_t> unique_plus, unique_minus;
            build_unique_real_neighbors(context, unique_plus, unique_minus);
            std::vector<SnarlEnd> members;
            std::unordered_map<std::uint64_t, std::size_t> first_position;
            ReportedSites counts;

            const auto key = [](std::uint32_t node, std::uint8_t sign)
            {
                return 2u * std::uint64_t(node) + sign;
            };
            const auto neighbor = [&](const SnarlEnd &end)
            {
                if (end.node >= unique_plus.size())
                    return invalid_unique_neighbor();
                return end.sign == 0 ? unique_plus[end.node] : unique_minus[end.node];
            };
            const auto add_clique = [&]
            {
                first_position.clear();
                for (std::size_t i = 0; i < members.size(); ++i)
                    if (members[i].node < unique_plus.size())
                        first_position.emplace(key(members[i].node, members[i].sign), i);

                std::uint64_t trivial = 0;
                for (std::size_t i = 0; i < members.size(); ++i)
                {
                    const auto &first = members[i];
                    const auto next = neighbor(first);
                    if (next >= unique_plus.size())
                        continue;
                    for (std::uint8_t sign = 0; sign < 2; ++sign)
                    {
                        const auto found = first_position.find(key(next, sign));
                        if (found == first_position.end() || found->second <= i)
                            continue;
                        const auto &second = members[found->second];
                        if (first.name != second.name && neighbor(second) == first.node)
                            ++trivial;
                    }
                }
                counts.add_clique(members.size(), trivial);
                members.clear();
            };

            const auto push_packed = [&](std::uint32_t side)
            {
                const std::uint32_t node = side >> 1;
                if (node >= unique_plus.size())
                    throw std::runtime_error("snarl endpoint is outside the graph");
                const auto direct = context.node2name.find(spqr_compat::node{node});
                const auto *sparse = context.sparseNodeNameAt(node);
                const auto *index_name = context.spqrIndex
                    ? spqr_string_name_lookup(context.spqrIndex->graph_node_string_names, node)
                    : nullptr;
                auto name = resolve_packed_node_name(context, node,
                    direct == context.node2name.end() ? nullptr : &direct->second,
                    sparse, index_name);
                if (name != "_trash")
                    members.push_back({std::move(name), node, static_cast<std::uint8_t>(side & 1u)});
            };

            for (const auto pair : context.fastSnarlPairs)
            {
                push_packed(static_cast<std::uint32_t>(pair >> 32u));
                push_packed(static_cast<std::uint32_t>(pair));
                add_clique();
            }
            for (const auto &clique : context.fastSnarlCliques)
            {
                if (clique.size() < 2)
                    continue;
                for (const auto side : clique)
                    push_packed(side);
                add_clique();
            }

            auto fallback_names = decltype(context.name2node){};
            const auto *names = &context.name2node;
            if (names->empty() && !context.snarls.empty())
            {
                for (const auto &item : context.node2name)
                    fallback_names.emplace(item.second, item.first);
                names = &fallback_names;
            }
            for (const auto &clique : context.snarls)
            {
                if (clique.size() < 2)
                    continue;
                for (const auto &oriented : clique)
                {
                    if (oriented.size() < 2 || (oriented.back() != '+' && oriented.back() != '-'))
                        throw std::runtime_error("snarl has an invalid endpoint name");
                    std::string name(oriented.data(), oriented.size() - 1);
                    if (name == "_trash")
                        continue;
                    const auto found = names->find(name);
                    const auto node = found == names->end()
                        ? invalid_unique_neighbor() : static_cast<std::uint32_t>(found->second.idx);
                    members.push_back({std::move(name), node,
                                       static_cast<std::uint8_t>(oriented.back() == '-')});
                }
                add_clique();
            }
            return counts;
        }
    }

    void ReportedSites::add_clique(std::uint64_t members, std::uint64_t trivial_pairs)
    {
        if (members < 2)
            return;
        if (members > std::numeric_limits<std::uint64_t>::max() / (members - 1))
            throw std::overflow_error("reported site count overflow");
        const auto pairs = members * (members - 1) / 2;
        if (trivial_pairs > pairs)
            throw std::runtime_error("snarl clique has more trivial pairs than pairs");
        add({pairs - trivial_pairs, 1});
    }

    void ReportedSites::add(const ReportedSites &other)
    {
        const auto max = std::numeric_limits<std::uint64_t>::max();
        if (other.sites > max - sites || other.cliques > max - cliques)
            throw std::overflow_error("reported site count overflow");
        sites += other.sites;
        cliques += other.cliques;
    }

    std::unique_ptr<AnalysisArtifact> make_reported_sites_artifact(ReportedSites counts)
    {
        return std::make_unique<ReportedSitesArtifact>(counts);
    }

    std::unique_ptr<AnalysisArtifact>
    execute_native_analysis(Analysis analysis, std::unique_ptr<spqr_index::IndexedSpqrTree> index,
                            unsigned threads, const std::function<void()> &solve)
    {
        if (!index || threads == 0)
            throw std::invalid_argument("stats analysis requires an index and worker threads");
        auto context = execute_topology_context(analysis, threads, std::move(index), solve);
        if (analysis == Analysis::ReportedSpqrSites)
            return make_reported_sites_artifact(count_reported_sites(*context));
        return std::make_unique<TopologyArtifact>(std::move(context));
    }
}
