// Finds snarls, superbubbles and ultrabubbles in very big blocks whose ids need 64 bits, with the cycle checks this
// needs. Same search as spqr_bubbles.cpp, kept apart so that normal blocks keep their smaller 32 bit ids.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "util/spqr64_bubbles.hpp"
#include "spqr_tree.h"
#include "sp_compress.h"
#include "nested_tree.hpp"
#include "util/safe_files.hpp"
#include "util/nested_tree.hpp"
#include "util/query64_directed_feedback_arcs.hpp"

// Answers reachability questions inside one snarl of a big block.
// It is built only when a loop check needs it.
namespace spqr_partition_index
{
    // Built lazily, only when the mixed loop check needs it, and nothing is kept after the query
    class WideSnarlLocalReachability
    {
        const std::vector<std::uint64_t> &sources_;
        const std::vector<std::uint64_t> &targets_;
        const std::vector<std::uint8_t> &orientations_;
        std::uint64_t nodes_;
        std::vector<std::uint64_t> offsets_;
        std::vector<std::uint32_t> edges32_;
        std::vector<std::uint64_t> edges64_;

        void prepare()
        {
            if (!offsets_.empty())
                return;
            const auto edges = sources_.size();
            if (targets_.size() != edges || orientations_.size() != edges ||
                nodes_ >= std::numeric_limits<std::size_t>::max() ||
                edges > std::numeric_limits<std::size_t>::max() / 2)
                throw std::overflow_error("wide local incidence domain");
            // Build on the side so a failed allocation leaves nothing half built
            std::vector<std::uint64_t> offsets(nodes_ + 1, 0);
            for (std::size_t e = 0; e < edges; ++e)
            {
                if (sources_[e] >= nodes_ || targets_[e] >= nodes_)
                    throw std::invalid_argument("wide local incidence endpoint");
                ++offsets[sources_[e] + 1];
                ++offsets[targets_[e] + 1];
            }
            for (std::size_t v = 1; v < offsets.size(); ++v)
                offsets[v] += offsets[v - 1];
            const auto fill = [&](auto &ids)
            {
                ids.resize(2 * edges);
                for (std::size_t e = 0; e < edges; ++e)
                {
                    ids[offsets[sources_[e]]++] = e;
                    ids[offsets[targets_[e]]++] = e;
                }
            };
            if (edges <= UINT32_MAX)
                fill(edges32_);
            else
                fill(edges64_);
            for (std::size_t v = nodes_; v != 0; --v)
                offsets[v] = offsets[v - 1];
            offsets[0] = 0;
            offsets_.swap(offsets);
        }

      public:
        WideSnarlLocalReachability(std::uint64_t nodes, const std::vector<std::uint64_t> &sources,
                                   const std::vector<std::uint64_t> &targets,
                                   const std::vector<std::uint8_t> &orientations)
            : sources_(sources), targets_(targets), orientations_(orientations), nodes_(nodes)
        {
        }

        bool prepared() const noexcept { return !offsets_.empty(); }
        bool verify(std::uint64_t left, std::uint8_t left_sign, std::uint64_t right,
                    std::uint8_t right_sign)
        {
            if (left >= nodes_ || right >= nodes_ || left_sign > 1 || right_sign > 1)
                throw std::invalid_argument("wide local reachability boundary");
            prepare();
            constexpr std::size_t max_touched_nodes = 1024;
            std::unordered_map<std::uint64_t, std::uint8_t> seen, frontier;
            seen.reserve(64);
            frontier.reserve(64);
            seen[left] = frontier[left] = std::uint8_t(1u << left_sign);
            while (!frontier.empty())
            {
                std::unordered_map<std::uint64_t, std::uint8_t> next;
                next.reserve(frontier.size());
                const auto add = [&](std::uint64_t node, std::uint8_t sign)
                {
                    const auto bit = std::uint8_t(1u << sign);
                    auto &mask = seen[node];
                    if (!(mask & bit))
                    {
                        mask |= bit;
                        next[node] |= bit;
                    }
                };
                for (const auto &item : frontier)
                {
                    if (item.first != left && item.first != right)
                        for (std::uint8_t sign = 0; sign != 2; ++sign)
                            if (item.second & (1u << sign))
                                add(item.first, sign ^ 1u);
                    for (auto i = offsets_[item.first]; i < offsets_[item.first + 1]; ++i)
                    {
                        const auto e = edges64_.empty() ? std::uint64_t(edges32_[i]) : edges64_[i];
                        const auto a = sources_[e], b = targets_[e];
                        const auto sa = std::uint8_t(orientations_[e] & 1u);
                        const auto sb = std::uint8_t((orientations_[e] & 2u) ? 0u : 1u);
                        if (a == item.first && (item.second & (1u << sa)))
                            add(b, sb);
                        if (b == item.first && (item.second & (1u << sb)))
                            add(a, sa);
                        // seen only grows, so stopping early here gives the same answer
                        if (seen.size() > max_touched_nodes)
                            return false;
                    }
                }
                if (seen.size() > max_touched_nodes)
                    return false;
                frontier = std::move(next);
            }
            const auto mask = [&](std::uint64_t v)
            {
                const auto it = seen.find(v);
                return it == seen.end() ? 0u : unsigned(it->second);
            };
            return (mask(right) & (1u << right_sign)) && !(mask(left) & (1u << (left_sign ^ 1u))) &&
                   !(mask(right) & (1u << (right_sign ^ 1u)));
        }
    };

    // Finds snarls using the SPQR trees of big blocks that need 64 bit ids.
    namespace
    {

        constexpr std::uint64_t invalid = std::numeric_limits<std::uint64_t>::max();

        struct Counts
        {
            std::uint64_t plus = 0;
            std::uint64_t minus = 0;
        };

        struct SideState
        {
            std::uint64_t s = invalid;
            std::uint64_t t = invalid;
            Counts at_s;
            Counts at_t;
        };

        struct SCuts
        {
            std::array<std::uint64_t, 2> nodes{invalid, invalid};
            std::uint8_t count = 0;
            bool ready = false;
        };

        struct Membership
        {
            std::uint64_t node = 0;
            std::uint64_t tree = 0;

            bool operator<(const Membership &other) const noexcept
            {
                return node < other.node || (node == other.node && tree < other.tree);
            }
        };

        void add(std::uint64_t &value, std::uint64_t amount)
        {
            if (amount > std::numeric_limits<std::uint64_t>::max() - value)
            {
                throw std::overflow_error("wide SPQR degree overflow");
            }
            value += amount;
        }

        void add(Counts &target, const Counts &source)
        {
            add(target.plus, source.plus);
            add(target.minus, source.minus);
        }

        Counts subtract(const Counts &total, const Counts &part)
        {
            if (part.plus > total.plus || part.minus > total.minus)
            {
                throw std::runtime_error("invalid wide SPQR directional degree");
            }
            return {total.plus - part.plus, total.minus - part.minus};
        }

        class Solver
        {
          public:
            Solver(const WideSpqrPayload &payload, const WideSnarlContext &context)
                : p_(payload), context_(context), down_(payload.tree_node_types.size()),
                  s_cuts_(payload.tree_node_types.size()),
                  local_reachability_(payload.node_count, payload.sources, payload.targets,
                                      payload.orientations)
            {
                if (context.flags.size() != payload.node_count ||
                    context.bad_cut_counts.size() != payload.node_count)
                {
                    throw std::runtime_error("wide snarl context does not match its graph");
                }
            }

            std::vector<WideSnarlPair> run()
            {
                makeTreeOrder();
                solveSingleEdges();
                for (std::size_t i = order_.size(); i-- > 1;)
                    processDown(order_[i]);

                struct Visit
                {
                    std::uint64_t tree;
                    SideState up;
                    bool has_up;
                };
                std::vector<Visit> stack;
                stack.push_back({p_.root, {}, false});
                while (!stack.empty())
                {
                    Visit visit = stack.back();
                    stack.pop_back();
                    auto child_ups = processTreeNode(visit.tree, visit.up, visit.has_up);
                    const std::uint64_t begin = p_.tree_child_offsets[visit.tree];
                    const std::uint64_t end = p_.tree_child_offsets[visit.tree + 1];
                    for (std::uint64_t i = end; i-- > begin;)
                    {
                        const std::uint64_t child = p_.tree_children[static_cast<std::size_t>(i)];
                        stack.push_back({child, child_ups.at(child), true});
                    }
                }
                for (auto &pair : snarls_)
                {
                    if (pair.second < pair.first)
                        std::swap(pair.first, pair.second);
                }
                std::sort(snarls_.begin(), snarls_.end());
                snarls_.erase(std::unique(snarls_.begin(), snarls_.end()), snarls_.end());
                return std::move(snarls_);
            }

          private:
            const WideSpqrPayload &p_;
            const WideSnarlContext &context_;
            std::vector<SideState> down_;
            std::vector<SCuts> s_cuts_;
            std::vector<std::uint64_t> order_;
            std::vector<WideSnarlPair> snarls_;
            std::unordered_set<std::uint64_t> mixed_self_loops_;
            WideSnarlLocalReachability local_reachability_;

            std::uint64_t mapping(std::uint64_t tree, std::uint64_t local) const
            {
                return p_
                    .node_mapping[static_cast<std::size_t>(p_.node_mapping_offsets[tree] + local)];
            }

            std::uint8_t edgeSign(std::uint64_t edge, std::uint64_t node) const
            {
                const std::uint8_t orientation = p_.orientations[static_cast<std::size_t>(edge)];
                if (p_.sources[static_cast<std::size_t>(edge)] == node)
                {
                    return static_cast<std::uint8_t>(orientation & 1u);
                }
                if (p_.targets[static_cast<std::size_t>(edge)] == node)
                {
                    return static_cast<std::uint8_t>((orientation & 2u) == 0 ? 1u : 0u);
                }
                throw std::runtime_error("wide SPQR edge does not touch its skeleton node");
            }

            std::uint8_t sourceEdgeSign(std::uint64_t edge) const
            {
                return static_cast<std::uint8_t>(p_.orientations[static_cast<std::size_t>(edge)] &
                                                 1u);
            }

            std::uint8_t targetEdgeSign(std::uint64_t edge) const
            {
                return static_cast<std::uint8_t>(
                    (p_.orientations[static_cast<std::size_t>(edge)] & 2u) == 0 ? 1u : 0u);
            }

            static Counts countsAt(const SideState &state, std::uint64_t node)
            {
                if (node == state.s)
                    return state.at_s;
                if (node == state.t)
                    return state.at_t;
                throw std::runtime_error("wide SPQR state has different poles");
            }

            static std::uint8_t signAt(const SideState &state, std::uint64_t node)
            {
                const Counts counts = countsAt(state, node);
                if (counts.plus != 0 && counts.minus == 0)
                    return 0;
                if (counts.plus == 0 && counts.minus != 0)
                    return 1;
                return 2;
            }

            bool hasFlag(std::uint64_t node, std::uint8_t flag) const
            {
                return (context_.flags[static_cast<std::size_t>(node)] & flag) != 0;
            }

            bool danglingOutside(std::uint64_t node) const
            {
                if (!hasFlag(node, wide_snarl_cut))
                    return false;
                const std::uint8_t bad = context_.bad_cut_counts[static_cast<std::size_t>(node)];
                return bad >= 2 || (bad == 1 && !hasFlag(node, wide_snarl_bad_here));
            }

            void emit(std::uint64_t a, std::uint8_t a_sign, std::uint64_t b, std::uint8_t b_sign)
            {
                if (a_sign > 1 || b_sign > 1)
                    return;
                snarls_.push_back({{a, a_sign}, {b, b_sign}});
            }

            void makeTreeOrder()
            {
                order_.reserve(p_.tree_node_types.size());
                order_.push_back(p_.root);
                for (std::size_t i = 0; i < order_.size(); ++i)
                {
                    const std::uint64_t tree = order_[i];
                    for (std::uint64_t j = p_.tree_child_offsets[tree];
                         j < p_.tree_child_offsets[tree + 1]; ++j)
                    {
                        order_.push_back(p_.tree_children[static_cast<std::size_t>(j)]);
                    }
                }
            }

            void addGraphEdge(SideState &state, std::uint64_t edge) const
            {
                const std::uint64_t source = p_.sources[static_cast<std::size_t>(edge)];
                const std::uint64_t target = p_.targets[static_cast<std::size_t>(edge)];
                const std::uint8_t source_sign = sourceEdgeSign(edge);
                const std::uint8_t target_sign = targetEdgeSign(edge);
                auto add_at = [&](std::uint64_t node, std::uint8_t sign)
                {
                    if (node == state.s)
                        add(sign == 0 ? state.at_s.plus : state.at_s.minus, 1);
                    if (node == state.t)
                        add(sign == 0 ? state.at_t.plus : state.at_t.minus, 1);
                };
                add_at(source, source_sign);
                add_at(target, target_sign);
            }

            void mergeChild(SideState &state, const SideState &child) const
            {
                if (state.s == child.s)
                    add(state.at_s, child.at_s);
                if (state.s == child.t)
                    add(state.at_s, child.at_t);
                if (state.t == child.s)
                    add(state.at_t, child.at_s);
                if (state.t == child.t)
                    add(state.at_t, child.at_t);
            }

            void processDown(std::uint64_t tree)
            {
                const std::uint64_t parent = p_.tree_node_parents[tree];
                const std::uint64_t begin = p_.skeleton_offsets[tree];
                const std::uint64_t end = p_.skeleton_offsets[tree + 1];
                SideState state;
                for (std::uint64_t i = begin; i < end; ++i)
                {
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                    if (edge.virtual_id != invalid && edge.twin_tree_node == parent)
                    {
                        state.s = mapping(tree, edge.dst);
                        state.t = mapping(tree, edge.src);
                        break;
                    }
                }
                if (state.s == invalid || state.t == invalid)
                {
                    throw std::runtime_error("wide SPQR tree edge has no virtual skeleton edge");
                }
                for (std::uint64_t i = begin; i < end; ++i)
                {
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                    if (edge.real_edge != invalid)
                    {
                        addGraphEdge(state, edge.real_edge);
                    }
                    else if (edge.virtual_id != invalid && edge.twin_tree_node != parent)
                    {
                        mergeChild(state, down_[static_cast<std::size_t>(edge.twin_tree_node)]);
                    }
                }
                down_[static_cast<std::size_t>(tree)] = state;
            }

            const SideState &sideFor(std::uint64_t tree, const WideSkeletonEdge &edge,
                                     const SideState &up, bool has_up) const
            {
                if (edge.twin_tree_node == p_.tree_node_parents[tree])
                {
                    if (!has_up)
                        throw std::runtime_error("wide SPQR root has a parent edge");
                    return up;
                }
                return down_[static_cast<std::size_t>(edge.twin_tree_node)];
            }

            std::unordered_map<std::uint64_t, SideState>
            processTreeNode(std::uint64_t tree, const SideState &up, bool has_up)
            {
                const std::size_t skeleton_nodes =
                    static_cast<std::size_t>(p_.skeleton_node_counts[tree]);
                std::vector<Counts> totals(skeleton_nodes);
                const std::uint64_t begin = p_.skeleton_offsets[tree];
                const std::uint64_t end = p_.skeleton_offsets[tree + 1];

                for (std::uint64_t i = begin; i < end; ++i)
                {
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                    if (edge.real_edge != invalid)
                    {
                        const std::uint64_t source =
                            p_.sources[static_cast<std::size_t>(edge.real_edge)];
                        const std::uint64_t source_local =
                            mapping(tree, edge.src) == source ? edge.src : edge.dst;
                        const std::uint64_t target_local =
                            source_local == edge.src ? edge.dst : edge.src;
                        const std::uint8_t source_sign = sourceEdgeSign(edge.real_edge);
                        const std::uint8_t target_sign = targetEdgeSign(edge.real_edge);
                        add(source_sign == 0 ? totals[source_local].plus
                                             : totals[source_local].minus,
                            1);
                        add(target_sign == 0 ? totals[target_local].plus
                                             : totals[target_local].minus,
                            1);
                    }
                    else if (edge.virtual_id != invalid)
                    {
                        const SideState &side = sideFor(tree, edge, up, has_up);
                        add(totals[static_cast<std::size_t>(edge.src)],
                            countsAt(side, mapping(tree, edge.src)));
                        add(totals[static_cast<std::size_t>(edge.dst)],
                            countsAt(side, mapping(tree, edge.dst)));
                    }
                }

                std::unordered_map<std::uint64_t, SideState> child_ups;
                child_ups.reserve(static_cast<std::size_t>(p_.tree_child_offsets[tree + 1] -
                                                           p_.tree_child_offsets[tree]));
                for (std::uint64_t i = begin; i < end; ++i)
                {
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                    const std::uint64_t child = edge.twin_tree_node;
                    if (edge.virtual_id == invalid || child == p_.tree_node_parents[tree])
                        continue;
                    SideState child_up = down_[static_cast<std::size_t>(child)];
                    const std::uint64_t source_node = mapping(tree, edge.src);
                    const std::uint64_t source_local =
                        child_up.s == source_node ? edge.src : edge.dst;
                    const std::uint64_t target_local =
                        source_local == edge.src ? edge.dst : edge.src;
                    child_up.at_s = subtract(totals[static_cast<std::size_t>(source_local)],
                                             down_[static_cast<std::size_t>(child)].at_s);
                    child_up.at_t = subtract(totals[static_cast<std::size_t>(target_local)],
                                             down_[static_cast<std::size_t>(child)].at_t);
                    child_ups.emplace(child, child_up);
                }

                for (const auto &item : child_ups)
                {
                    if (p_.tree_node_types[item.first] == SPQR_NODE_TYPE_S)
                    {
                        solveS(item.first, item.second, true);
                    }
                }
                if (p_.tree_node_types[tree] == SPQR_NODE_TYPE_S)
                    solveS(tree, up, has_up);
                if (p_.tree_node_types[tree] == SPQR_NODE_TYPE_P)
                    solveP(tree, up, has_up);
                for (const auto &item : child_ups)
                {
                    if (p_.tree_node_types[tree] == SPQR_NODE_TYPE_R &&
                        p_.tree_node_types[item.first] == SPQR_NODE_TYPE_R)
                    {
                        solveRR(down_[static_cast<std::size_t>(item.first)], item.second);
                    }
                }
                return child_ups;
            }

            std::uint8_t skeletonEdgeSign(std::uint64_t tree, const WideSkeletonEdge &edge,
                                          std::uint64_t local, const SideState &up,
                                          bool has_up) const
            {
                const std::uint64_t node = mapping(tree, local);
                if (edge.real_edge != invalid)
                    return edgeSign(edge.real_edge, node);
                if (edge.virtual_id == invalid)
                    return 2;
                return signAt(sideFor(tree, edge, up, has_up), node);
            }

            bool hasMixedSelfLoopBetween(const WideSnarlEndpoint &first,
                                         const WideSnarlEndpoint &second) const
            {
                return first.node == second.node && first.sign <= 1 && second.sign <= 1 &&
                       first.sign != second.sign &&
                       mixed_self_loops_.find(first.node) != mixed_self_loops_.end();
            }

            bool verifySmallSnarlComponentDirect(const WideSnarlEndpoint &left,
                                                 const WideSnarlEndpoint &right)
            {
                return local_reachability_.verify(left.node, left.sign, right.node, right.sign);
            }

            template <class Cut> void emitMixedSelfLoopComposedS(const std::vector<Cut> &cuts)
            {
                if (cuts.size() < 3)
                    return;
                for (std::size_t i = 0; i < cuts.size(); ++i)
                {
                    if (!hasMixedSelfLoopBetween(cuts[i].previous, cuts[i].next))
                        continue;
                    const WideSnarlEndpoint &first = cuts[(i + cuts.size() - 1) % cuts.size()].next;
                    const WideSnarlEndpoint &second = cuts[(i + 1) % cuts.size()].previous;
                    if (first.node == second.node ||
                        !verifySmallSnarlComponentDirect(first, second))
                    {
                        continue;
                    }
                    emit(first.node, first.sign, second.node, second.sign);
                }
            }

            void solveS(std::uint64_t tree, const SideState &up, bool has_up)
            {
                SCuts &summary = s_cuts_[static_cast<std::size_t>(tree)];
                if (summary.ready)
                    return;
                summary.ready = true;

                const std::size_t nodes = static_cast<std::size_t>(p_.skeleton_node_counts[tree]);
                if (nodes < 2)
                    return;
                const std::uint64_t begin = p_.skeleton_offsets[tree];
                const std::uint64_t end = p_.skeleton_offsets[tree + 1];
                std::vector<std::array<std::uint64_t, 2>> incident(nodes, {invalid, invalid});
                std::vector<std::uint8_t> degrees(nodes, 0);
                for (std::uint64_t i = begin; i < end; ++i)
                {
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                    if (edge.real_edge == invalid && edge.virtual_id == invalid)
                        continue;
                    // Skip self loops, because they would make a cyclic S skeleton look like degree > 2
                    if (edge.src == edge.dst)
                        continue;
                    for (std::uint64_t local : {edge.src, edge.dst})
                    {
                        auto &degree = degrees[static_cast<std::size_t>(local)];
                        if (degree == 2)
                        {
                            auto describe_edge = [&](std::uint64_t edge_index)
                            {
                                const auto &de =
                                    p_.skeleton_edges[static_cast<std::size_t>(edge_index)];
                                return std::string("{idx=") + std::to_string(edge_index) +
                                       ",src=" + std::to_string(de.src) +
                                       ",dst=" + std::to_string(de.dst) +
                                       ",real=" + std::to_string(de.real_edge) +
                                       ",virt=" + std::to_string(de.virtual_id) +
                                       ",twin_tree=" + std::to_string(de.twin_tree_node) +
                                       ",twin_edge=" + std::to_string(de.twin_edge) + "}";
                            };
                            throw std::runtime_error(
                                "invalid wide SPQR S skeleton: degree>2 tree=" +
                                std::to_string(tree) + " local=" + std::to_string(local) +
                                " nodes=" + std::to_string(nodes) + " begin=" +
                                std::to_string(begin) + " end=" + std::to_string(end) + " prev0=" +
                                describe_edge(incident[static_cast<std::size_t>(local)][0]) +
                                " prev1=" +
                                describe_edge(incident[static_cast<std::size_t>(local)][1]) +
                                " new=" + describe_edge(i));
                        }
                        incident[static_cast<std::size_t>(local)][degree++] = i;
                    }
                }
                auto bad_degree = std::find_if(degrees.begin(), degrees.end(),
                                               [](std::uint8_t d) { return d != 2; });
                if (bad_degree != degrees.end())
                {
                    const std::uint64_t local =
                        static_cast<std::uint64_t>(bad_degree - degrees.begin());
                    throw std::runtime_error("invalid wide SPQR S skeleton: degree=" +
                                             std::to_string(static_cast<unsigned>(*bad_degree)) +
                                             " tree=" + std::to_string(tree) +
                                             " local=" + std::to_string(local));
                }

                std::vector<std::uint64_t> cycle_nodes;
                std::vector<std::uint64_t> cycle_edges;
                cycle_nodes.reserve(nodes);
                cycle_edges.reserve(nodes);
                std::uint64_t current = 0;
                std::uint64_t previous_edge = invalid;
                do
                {
                    cycle_nodes.push_back(current);
                    const auto &local_edges = incident[static_cast<std::size_t>(current)];
                    const std::uint64_t next_edge =
                        local_edges[0] == previous_edge ? local_edges[1] : local_edges[0];
                    cycle_edges.push_back(next_edge);
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(next_edge)];
                    const std::uint64_t next = edge.src == current ? edge.dst : edge.src;
                    previous_edge = next_edge;
                    current = next;
                } while (current != 0 && cycle_nodes.size() <= nodes);
                if (current != 0 || cycle_nodes.size() != nodes)
                {
                    throw std::runtime_error("disconnected wide SPQR S skeleton");
                }

                struct Cut
                {
                    WideSnarlEndpoint previous;
                    WideSnarlEndpoint next;
                };
                std::vector<Cut> cuts;
                for (std::size_t i = 0; i < nodes; ++i)
                {
                    const std::uint64_t local = cycle_nodes[i];
                    const std::uint64_t node = mapping(tree, local);
                    const auto &previous = p_.skeleton_edges[static_cast<std::size_t>(
                        cycle_edges[(i + nodes - 1) % nodes])];
                    const auto &next = p_.skeleton_edges[static_cast<std::size_t>(cycle_edges[i])];
                    const std::uint8_t previous_sign =
                        skeletonEdgeSign(tree, previous, local, up, has_up);
                    const std::uint8_t next_sign = skeletonEdgeSign(tree, next, local, up, has_up);
                    const bool cut_node =
                        !hasFlag(node, wide_snarl_cut) ||
                        context_.bad_cut_counts[static_cast<std::size_t>(node)] == 1;
                    if (!cut_node || previous_sign > 1 || next_sign > 1 ||
                        previous_sign == next_sign)
                    {
                        continue;
                    }
                    if (summary.count < 2)
                        summary.nodes[summary.count] = node;
                    if (summary.count < 3)
                        ++summary.count;
                    cuts.push_back({{node, previous_sign}, {node, next_sign}});
                }
                if (cuts.size() > 1)
                {
                    for (std::size_t i = 0; i < cuts.size(); ++i)
                    {
                        emit(cuts[i].next.node, cuts[i].next.sign,
                             cuts[(i + 1) % cuts.size()].previous.node,
                             cuts[(i + 1) % cuts.size()].previous.sign);
                    }
                }
                emitMixedSelfLoopComposedS(cuts);
            }

            void solveP(std::uint64_t tree, const SideState &up, bool has_up)
            {
                if (p_.skeleton_node_counts[tree] < 2)
                    return;
                const std::uint64_t pole0 = mapping(tree, 0);
                const std::uint64_t pole1 = mapping(tree, 1);
                if (danglingOutside(pole0) || danglingOutside(pole1))
                    return;
                const std::uint64_t begin = p_.skeleton_offsets[tree];
                const std::uint64_t end = p_.skeleton_offsets[tree + 1];
                for (std::uint64_t i = begin; i < end; ++i)
                {
                    const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                    if (edge.virtual_id == invalid)
                        continue;
                    const SideState &side = sideFor(tree, edge, up, has_up);
                    const Counts left = countsAt(side, pole0);
                    const Counts right = countsAt(side, pole1);
                    if ((left.plus != 0 && left.minus != 0) ||
                        (right.plus != 0 && right.minus != 0))
                        return;
                }

                for (std::uint8_t left = 0; left != 2; ++left)
                {
                    for (std::uint8_t right = 0; right != 2; ++right)
                    {
                        std::uint64_t selected = invalid;
                        std::size_t selected_count = 0;
                        bool mismatch = false;
                        for (std::uint64_t i = begin; i < end; ++i)
                        {
                            const auto &edge = p_.skeleton_edges[static_cast<std::size_t>(i)];
                            if (edge.real_edge == invalid && edge.virtual_id == invalid)
                                continue;
                            const std::uint8_t left_sign =
                                skeletonEdgeSign(tree, edge, 0, up, has_up);
                            const std::uint8_t right_sign =
                                skeletonEdgeSign(tree, edge, 1, up, has_up);
                            const bool in_left = left_sign == left;
                            const bool in_right = right_sign == right;
                            if (in_left != in_right)
                            {
                                mismatch = true;
                                break;
                            }
                            if (in_left)
                            {
                                selected = i;
                                ++selected_count;
                            }
                        }
                        if (mismatch || selected_count == 0)
                            continue;
                        if (selected_count == 1)
                        {
                            const auto &edge =
                                p_.skeleton_edges[static_cast<std::size_t>(selected)];
                            if (edge.virtual_id != invalid &&
                                p_.tree_node_types[edge.twin_tree_node] == SPQR_NODE_TYPE_S)
                            {
                                const SCuts &cuts =
                                    s_cuts_[static_cast<std::size_t>(edge.twin_tree_node)];
                                if (cuts.count >= 3 ||
                                    (cuts.count > 0 && cuts.nodes[0] != pole0 &&
                                     cuts.nodes[0] != pole1) ||
                                    (cuts.count > 1 && cuts.nodes[1] != pole0 &&
                                     cuts.nodes[1] != pole1))
                                {
                                    continue;
                                }
                            }
                        }
                        emit(pole0, left, pole1, right);
                    }
                }
            }

            void solveRR(const SideState &down, const SideState &up)
            {
                if (down.s == invalid || down.t == invalid || up.s == invalid || up.t == invalid ||
                    danglingOutside(down.s) || danglingOutside(down.t))
                    return;
                if ((down.at_s.plus != 0 && down.at_s.minus != 0) ||
                    (down.at_t.plus != 0 && down.at_t.minus != 0) ||
                    (up.at_s.plus != 0 && up.at_s.minus != 0) ||
                    (up.at_t.plus != 0 && up.at_t.minus != 0))
                    return;
                const std::uint8_t down_s = down.at_s.plus != 0 ? 0 : 1;
                const std::uint8_t down_t = down.at_t.plus != 0 ? 0 : 1;
                const std::uint8_t up_s = signAt(up, down.s);
                const std::uint8_t up_t = signAt(up, down.t);
                if (up_s > 1 || up_t > 1 || down_s == up_s || down_t == up_t)
                    return;
                emit(down.s, down_s, down.t, down_t);
                emit(down.s, up_s, down.t, up_t);
            }

            std::vector<Membership> sMemberships(const std::vector<std::uint64_t> &wanted) const
            {
                std::vector<Membership> memberships;
                for (std::uint64_t tree = 0; tree < p_.tree_node_types.size(); ++tree)
                {
                    if (p_.tree_node_types[tree] != SPQR_NODE_TYPE_S)
                        continue;
                    for (std::uint64_t i = p_.node_mapping_offsets[tree];
                         i < p_.node_mapping_offsets[tree + 1]; ++i)
                    {
                        const std::uint64_t node = p_.node_mapping[static_cast<std::size_t>(i)];
                        if (std::binary_search(wanted.begin(), wanted.end(), node))
                        {
                            memberships.push_back({node, tree});
                        }
                    }
                }
                std::sort(memberships.begin(), memberships.end());
                return memberships;
            }

            static bool shareSnode(const std::vector<Membership> &memberships, std::uint64_t left,
                                   std::uint64_t right)
            {
                const auto first = [&](std::uint64_t node) {
                    return std::lower_bound(memberships.begin(), memberships.end(),
                                            Membership{node, 0});
                };
                auto a = first(left);
                auto b = first(right);
                while (a != memberships.end() && b != memberships.end() && a->node == left &&
                       b->node == right)
                {
                    if (a->tree == b->tree)
                        return true;
                    if (a->tree < b->tree)
                        ++a;
                    else
                        ++b;
                }
                return false;
            }

            void solveSingleEdges()
            {
                std::vector<std::uint8_t> degree_class(static_cast<std::size_t>(p_.node_count), 0);
                auto count = [&](std::uint64_t node, std::uint8_t sign)
                {
                    const std::uint8_t shift = static_cast<std::uint8_t>(sign * 2u);
                    std::uint8_t value =
                        static_cast<std::uint8_t>((degree_class[node] >> shift) & 3u);
                    if (value < 2)
                        ++value;
                    degree_class[node] = static_cast<std::uint8_t>(
                        (degree_class[node] & ~(3u << shift)) | (value << shift));
                };
                const auto count_edge = [&](std::size_t edge)
                {
                    count(p_.sources[edge], edgeSign(edge, p_.sources[edge]));
                    count(p_.targets[edge], edgeSign(edge, p_.targets[edge]));
                };
                std::size_t structural_edge = 0;
                for (std::uint64_t source_edge = 0;
                     source_edge < p_.source_edge_count && structural_edge < p_.sources.size();
                     ++source_edge)
                {
                    count_edge(structural_edge);
                    const std::uint64_t source = p_.sources[structural_edge];
                    const std::uint64_t target = p_.targets[structural_edge];
                    const bool source_is_original = source < p_.source_node_count;
                    const bool target_is_original = target < p_.source_node_count;
                    if (source_is_original && target_is_original)
                    {
                        if (source == target &&
                            sourceEdgeSign(structural_edge) != targetEdgeSign(structural_edge))
                        {
                            mixed_self_loops_.insert(source);
                        }
                        ++structural_edge;
                        continue;
                    }
                    if (source_is_original == target_is_original ||
                        structural_edge + 1 == p_.sources.size())
                    {
                        ++structural_edge;
                        continue;
                    }

                    const std::uint64_t middle = source_is_original ? target : source;
                    const std::uint64_t endpoint = source_is_original ? source : target;
                    const std::uint8_t endpoint_sign = source_is_original
                                                           ? sourceEdgeSign(structural_edge)
                                                           : targetEdgeSign(structural_edge);
                    const std::size_t next_edge = structural_edge + 1;
                    count_edge(next_edge);
                    const std::uint64_t next_source = p_.sources[next_edge];
                    const std::uint64_t next_target = p_.targets[next_edge];
                    const bool next_source_is_original = next_source < p_.source_node_count;
                    const bool next_target_is_original = next_target < p_.source_node_count;
                    if (next_source_is_original != next_target_is_original)
                    {
                        const std::uint64_t next_middle =
                            next_source_is_original ? next_target : next_source;
                        const std::uint64_t next_endpoint =
                            next_source_is_original ? next_source : next_target;
                        const std::uint8_t next_sign = next_source_is_original
                                                           ? sourceEdgeSign(next_edge)
                                                           : targetEdgeSign(next_edge);
                        if (middle == next_middle && endpoint == next_endpoint &&
                            endpoint_sign != next_sign)
                        {
                            mixed_self_loops_.insert(endpoint);
                        }
                    }
                    structural_edge += 2;
                }
                while (structural_edge < p_.sources.size())
                {
                    count_edge(structural_edge);
                    ++structural_edge;
                }
                auto candidate = [&](std::uint64_t node, std::uint8_t sign)
                {
                    const std::uint8_t same =
                        static_cast<std::uint8_t>((degree_class[node] >> (sign * 2u)) & 3u);
                    const std::uint8_t other =
                        static_cast<std::uint8_t>((degree_class[node] >> ((sign ^ 1u) * 2u)) & 3u);
                    return same == 1 && other != 0;
                };

                std::vector<std::uint64_t> wanted;
                for (std::size_t edge = 0; edge < p_.sources.size(); ++edge)
                {
                    const std::uint64_t source = p_.sources[edge];
                    const std::uint64_t target = p_.targets[edge];
                    const std::uint8_t source_sign = edgeSign(edge, source);
                    const std::uint8_t target_sign = edgeSign(edge, target);
                    if (!hasFlag(source, wide_snarl_tip) && !hasFlag(target, wide_snarl_tip) &&
                        !danglingOutside(source) && !danglingOutside(target) &&
                        !hasFlag(source, wide_snarl_trash) && !hasFlag(target, wide_snarl_trash) &&
                        candidate(source, source_sign) && candidate(target, target_sign))
                    {
                        wanted.push_back(source);
                        wanted.push_back(target);
                    }
                }
                std::sort(wanted.begin(), wanted.end());
                wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
                const auto memberships = sMemberships(wanted);

                for (std::size_t edge = 0; edge < p_.sources.size(); ++edge)
                {
                    const std::uint64_t source = p_.sources[edge];
                    const std::uint64_t target = p_.targets[edge];
                    const std::uint8_t source_sign = edgeSign(edge, source);
                    const std::uint8_t target_sign = edgeSign(edge, target);
                    if (hasFlag(source, wide_snarl_tip) || hasFlag(target, wide_snarl_tip) ||
                        danglingOutside(source) || danglingOutside(target) ||
                        hasFlag(source, wide_snarl_trash) || hasFlag(target, wide_snarl_trash) ||
                        !candidate(source, source_sign) || !candidate(target, target_sign))
                    {
                        continue;
                    }
                    emit(source, source_sign, target, target_sign);
                    if (!shareSnode(memberships, source, target))
                    {
                        emit(source, static_cast<std::uint8_t>(source_sign ^ 1u), target,
                             static_cast<std::uint8_t>(target_sign ^ 1u));
                    }
                }
            }
        };

    }

    std::vector<WideSnarlPair> solve_wide_spqr_snarls(const WideSpqrPayload &payload,
                                                      const WideSnarlContext &context)
    {
        payload.validate();
        return Solver(payload, context).run();
    }

}

// Keeps a Rust SPQR tree with 64 bit ids alive and gives direct access to its columns
namespace spqr_index
{

    class WideSpCompressView
    {
        struct HandleDeleter
        {
            void operator()(SpCompressHandle *handle) const noexcept { sp_compress_free(handle); }
        };

        using Handle = std::unique_ptr<SpCompressHandle, HandleDeleter>;

      public:
        struct CoreColumns
        {
            std::uint64_t root = SPQR_INVALID_U64;
            std::uint64_t tree_nodes = 0;
            std::uint64_t children = 0;
            std::uint64_t skeleton_edges = 0;
            std::uint64_t node_mapping = 0;
            const std::uint8_t *node_types = nullptr;
            const std::uint64_t *node_parents = nullptr;
            const std::uint64_t *children_offsets = nullptr;
            const std::uint64_t *child_nodes = nullptr;
            const std::uint64_t *skeleton_offsets = nullptr;
            const SkeletonEdge64 *skeleton = nullptr;
            const std::uint64_t *node_mapping_offsets = nullptr;
            const std::uint64_t *node_mapping_values = nullptr;
            const std::uint64_t *skeleton_num_nodes = nullptr;
        };

        explicit WideSpCompressView(SpCompressHandle *handle) : handle_(handle)
        {
            if (!handle_)
                throw std::invalid_argument("missing wide SP-compression handle");
            if (sp_compress_success(handle_.get()) == 0)
            {
                throw std::runtime_error("wide SP-compression failed");
            }

            view_ = sp_compress_get_tree_u64(handle_.get());
            validate_view();
            core_tree_ = sp_compress_get_core_spqr_u64(handle_.get());
            core_node_inv_ = sp_compress_core_node_inv_u64(handle_.get(), &core_node_inv_size_);

            if (core_tree_ == nullptr)
            {
                if ((view_.core_edges_len != 0 && view_.stats.fully_sp_reducible == 0) ||
                    core_node_inv_size_ != 0)
                {
                    throw std::runtime_error("missing wide core SPQR tree");
                }
                return;
            }
            if (core_node_inv_size_ != view_.core_nodes_len ||
                missing(core_node_inv_, core_node_inv_size_))
            {
                throw std::runtime_error("invalid wide core node mapping");
            }
            load_core_columns();
        }

        WideSpCompressView(WideSpCompressView &&) noexcept = default;
        WideSpCompressView &operator=(WideSpCompressView &&) noexcept = default;
        WideSpCompressView(const WideSpCompressView &) = delete;
        WideSpCompressView &operator=(const WideSpCompressView &) = delete;

        const SpCompressTreeView64 &view() const noexcept { return view_; }
        const SpqrTree64 *core_tree() const noexcept { return core_tree_; }
        const std::uint64_t *core_node_inv() const noexcept { return core_node_inv_; }
        std::uint64_t core_node_inv_size() const noexcept { return core_node_inv_size_; }
        const CoreColumns &core_columns() const noexcept { return core_; }

      private:
        static bool missing(const void *data, std::uint64_t size) noexcept
        {
            return size != 0 && data == nullptr;
        }

        void validate_view() const
        {
            if (missing(view_.macros_ptr, view_.macros_len) ||
                missing(view_.children_ptr, view_.children_len) ||
                missing(view_.core_edges_ptr, view_.core_edges_len) ||
                missing(view_.core_nodes_ptr, view_.core_nodes_len) ||
                missing(view_.input_endpoints_ptr, view_.input_endpoints_len) ||
                view_.stats.macro_count != view_.macros_len ||
                view_.stats.core_nodes != view_.core_nodes_len ||
                view_.stats.core_edges_count != view_.core_edges_len)
            {
                throw std::runtime_error("invalid wide SP-compression view");
            }
        }

        void load_core_columns()
        {
            spqr_tree_get_sizes_u64(core_tree_, &core_.tree_nodes, &core_.children,
                                    &core_.skeleton_edges);
            core_.root = spqr_tree_root_u64(core_tree_);
            core_.node_types = spqr_tree_node_types_raw_u64(core_tree_);
            core_.node_parents = spqr_tree_node_parents_raw_u64(core_tree_);
            core_.children_offsets = spqr_tree_children_offsets_raw_u64(core_tree_);

            std::uint64_t children = 0;
            core_.child_nodes = spqr_tree_children_raw_u64(core_tree_, &children);
            core_.skeleton_offsets = spqr_tree_skeleton_offsets_raw_u64(core_tree_);
            std::uint64_t skeleton_edges = 0;
            core_.skeleton = spqr_tree_skeleton_edges_raw_u64(core_tree_, &skeleton_edges);
            spqr_tree_node_mapping_raw_u64(core_tree_, &core_.node_mapping_offsets,
                                           &core_.node_mapping_values, &core_.node_mapping);
            core_.skeleton_num_nodes = spqr_tree_skeleton_num_nodes_raw_u64(core_tree_);

            if (children != core_.children || skeleton_edges != core_.skeleton_edges)
            {
                throw std::runtime_error("invalid wide core SPQR column lengths");
            }
            validate_core_columns();
        }

        void validate_core_columns() const
        {
            if (core_.tree_nodes == std::numeric_limits<std::uint64_t>::max() ||
                core_.children_offsets == nullptr || core_.skeleton_offsets == nullptr ||
                core_.node_mapping_offsets == nullptr ||
                missing(core_.node_types, core_.tree_nodes) ||
                missing(core_.node_parents, core_.tree_nodes) ||
                missing(core_.skeleton_num_nodes, core_.tree_nodes) ||
                missing(core_.child_nodes, core_.children) ||
                missing(core_.skeleton, core_.skeleton_edges) ||
                missing(core_.node_mapping_values, core_.node_mapping))
            {
                throw std::runtime_error("incomplete wide core SPQR columns");
            }

            if ((core_.tree_nodes == 0 && core_.root != SPQR_INVALID_U64) ||
                (core_.tree_nodes != 0 && (core_.root >= core_.tree_nodes ||
                                           core_.node_parents[core_.root] != SPQR_INVALID_U64 ||
                                           core_.node_types[core_.root] > SPQR_NODE_TYPE_R)))
            {
                throw std::runtime_error("invalid wide core SPQR root");
            }

            if (core_.children_offsets[0] != 0 ||
                core_.children_offsets[core_.tree_nodes] != core_.children ||
                core_.skeleton_offsets[0] != 0 ||
                core_.skeleton_offsets[core_.tree_nodes] != core_.skeleton_edges ||
                core_.node_mapping_offsets[0] != 0 ||
                core_.node_mapping_offsets[core_.tree_nodes] != core_.node_mapping)
            {
                throw std::runtime_error("invalid wide core SPQR column bounds");
            }
        }

        Handle handle_{nullptr};
        SpCompressTreeView64 view_{};
        const SpqrTree64 *core_tree_ = nullptr;
        const std::uint64_t *core_node_inv_ = nullptr;
        std::uint64_t core_node_inv_size_ = 0;
        CoreColumns core_{};
    };

}

// Weak superbubble solver for graphs with 64 bit ids. The normal 32 bit solver is in main.cpp
namespace wide_weak_superbubbles
{

    DegreeTable::DegreeTable(std::size_t nodes) : values_(nodes, 0) {}

    void DegreeTable::add(std::uint64_t node)
    {
        if (node >= values_.size())
        {
            throw std::out_of_range("wide degree node");
        }
        auto &value = values_[static_cast<std::size_t>(node)];
        if (value != std::numeric_limits<std::uint8_t>::max())
        {
            ++value;
        }
        else
        {
            ++overflow_[node];
        }
    }

    std::uint64_t DegreeTable::get(std::uint64_t node) const
    {
        if (node >= values_.size())
        {
            throw std::out_of_range("wide degree node");
        }
        const auto value = values_[static_cast<std::size_t>(node)];
        if (value != std::numeric_limits<std::uint8_t>::max())
        {
            return value;
        }
        const auto found = overflow_.find(node);
        return static_cast<std::uint64_t>(value) + (found == overflow_.end() ? 0 : found->second);
    }

    std::uint64_t Input::selected_node_count() const noexcept
    {
        return block_nodes == nullptr ? node_count : block_node_end - block_node_begin;
    }

    std::uint64_t Input::node_id(std::uint64_t position) const noexcept
    {
        return block_nodes == nullptr
                   ? position
                   : (*block_nodes)[static_cast<std::size_t>(block_node_begin + position)];
    }

    std::uint64_t Input::edge_count() const noexcept
    {
        return block_edges == nullptr ? (source == nullptr ? 0 : source->size())
                                      : block_edge_end - block_edge_begin;
    }

    std::uint64_t Input::edge_id(std::uint64_t position) const noexcept
    {
        return block_edges == nullptr
                   ? position
                   : (*block_edges)[static_cast<std::size_t>(block_edge_begin + position)];
    }

    std::uint64_t Input::source_at(std::uint64_t edge) const noexcept
    {
        return (*source)[static_cast<std::size_t>(edge)];
    }

    std::uint64_t Input::target_at(std::uint64_t edge) const noexcept
    {
        return (*target)[static_cast<std::size_t>(edge)];
    }

    namespace
    {

        using Id = std::uint64_t;
        using Count = std::uint32_t;

        constexpr Id invalid = std::numeric_limits<Id>::max();
        constexpr Count max_count = static_cast<Count>(std::numeric_limits<int>::max());

        std::size_t checked_size(Id value, const char *what)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(what);
            }
            return static_cast<std::size_t>(value);
        }

        Count clamp_count(std::uint64_t value) noexcept
        {
            return value >= max_count ? max_count : static_cast<Count>(value);
        }

        Count add_count(Count left, Count right) noexcept
        {
            return max_count - left < right ? max_count : static_cast<Count>(left + right);
        }

        Count subtract_count(Count left, Count right) noexcept
        {
            return left < right ? 0 : static_cast<Count>(left - right);
        }

        struct State
        {
            Id source = invalid;
            Id sink = invalid;
            Count local_out_source = 0;
            Count local_in_sink = 0;
            Count local_out_sink = 0;
            Count local_in_source = 0;
            bool global_source_sink = false;
            bool direct_forward = false;
            bool direct_reverse = false;
            bool leakage = false;
            bool acyclic = true;

            int direction() const noexcept
            {
                if (acyclic && !global_source_sink && local_out_source != 0 && local_in_sink != 0)
                {
                    return 1;
                }
                if (acyclic && !global_source_sink && local_out_sink != 0 && local_in_source != 0)
                {
                    return -1;
                }
                return 0;
            }
        };

        struct EndpointDegree
        {
            Id first = invalid;
            Id second = invalid;
            Count out_first = 0;
            Count in_first = 0;
            Count out_second = 0;
            Count in_second = 0;
        };

        class Kernel
        {
          public:
            explicit Kernel(const Input &input) : input_(input) {}

            Result run()
            {
                validate_input();
                build_compression();
                compute_macro_states();
                if (view_->core_tree() == nullptr || view_->core_columns().tree_nodes == 0)
                {
                    collect_macro_candidates();
                    return std::move(result_);
                }
                build_core_context();
                compute_core_states();
                collect_core_candidates();
                return std::move(result_);
            }

          private:
            struct CoreContext
            {
                const spqr_index::WideSpCompressView::CoreColumns *columns = nullptr;
                const Id *inverse = nullptr;
                Id inverse_size = 0;
                std::vector<Id> postorder;
            };

            struct NodeState
            {
                Id last_cycle = invalid;
                Id last_source_sink = invalid;
                Id last_leakage = invalid;
                std::uint8_t cycles = 0;
                std::uint8_t source_sinks = 0;
                std::uint8_t leakages = 0;
            };

            struct Branch
            {
                enum class Kind : std::uint8_t
                {
                    none,
                    tree,
                    macro
                };
                Kind kind = Kind::none;
                Id id = invalid;
            };

            struct CoreRef
            {
                Id other = invalid;
                State *update = nullptr;
                const State *opposite = nullptr;
                Id source = invalid;
                Id sink = invalid;
                Id forward_edge = invalid;
            };

            struct FlatGraph
            {
                Id nodes = 0;
                std::vector<Id> source;
                std::vector<Id> target;
                std::vector<Id> next;
                std::vector<Id> head;
                std::vector<Id> indegree;
                std::vector<Id> queue;

                void reset(Id node_count, Id edge_reserve)
                {
                    nodes = node_count;
                    source.clear();
                    target.clear();
                    const std::size_t edges = checked_size(edge_reserve, "wide core edge count");
                    if (source.capacity() < edges)
                        source.reserve(edges);
                    if (target.capacity() < edges)
                        target.reserve(edges);
                    const std::size_t n = checked_size(nodes, "wide core node count");
                    if (head.size() < n)
                        head.resize(n);
                    if (indegree.size() < n)
                        indegree.resize(n);
                    if (queue.size() < n)
                        queue.resize(n);
                }

                Id add_edge(Id from, Id to)
                {
                    const Id edge = source.size();
                    source.push_back(from);
                    target.push_back(to);
                    return edge;
                }

                bool is_acyclic(Id skipped = invalid)
                {
                    const std::size_t n = checked_size(nodes, "wide core node count");
                    const std::size_t edges = source.size();
                    if (next.size() < edges)
                        next.resize(edges);
                    std::fill_n(head.begin(), n, invalid);
                    std::fill_n(indegree.begin(), n, 0);
                    for (std::size_t i = 0; i < edges; ++i)
                    {
                        if (i == skipped)
                            continue;
                        const std::size_t from = checked_size(source[i], "wide core edge source");
                        const std::size_t to = checked_size(target[i], "wide core edge target");
                        next[i] = head[from];
                        head[from] = i;
                        ++indegree[to];
                    }
                    std::size_t first = 0;
                    std::size_t last = 0;
                    for (std::size_t node = 0; node < n; ++node)
                    {
                        if (indegree[node] == 0)
                            queue[last++] = node;
                    }
                    while (first < last)
                    {
                        const Id node = queue[first++];
                        for (Id edge = head[checked_size(node, "wide core node")]; edge != invalid;
                             edge = next[checked_size(edge, "wide core edge")])
                        {
                            Id &degree =
                                indegree[checked_size(target[checked_size(edge, "wide core edge")],
                                                      "wide core edge target")];
                            if (--degree == 0)
                                queue[last++] = target[checked_size(edge, "wide core edge")];
                        }
                    }
                    return last == n;
                }
            };

            void validate_input() const
            {
                if (input_.node_count == 0 || input_.source == nullptr ||
                    input_.target == nullptr || input_.global_in == nullptr ||
                    input_.global_out == nullptr)
                {
                    throw std::invalid_argument("incomplete wide weak-SPQR input");
                }
                if (input_.source->size() != input_.target->size())
                {
                    throw std::invalid_argument("wide weak-SPQR edge columns differ in size");
                }
                if (input_.block_edges != nullptr &&
                    (input_.block_edge_end < input_.block_edge_begin ||
                     input_.block_edge_end > input_.block_edges->length))
                {
                    throw std::invalid_argument("invalid wide weak-SPQR edge selection");
                }
                if (input_.block_nodes != nullptr &&
                    (input_.block_node_end < input_.block_node_begin ||
                     input_.block_node_end > input_.block_nodes->length))
                {
                    throw std::invalid_argument("invalid wide weak-SPQR node selection");
                }
                checked_size(input_.node_count, "too many wide weak-SPQR nodes");
                checked_size(input_.selected_node_count(), "too many wide weak-SPQR block nodes");
                checked_size(input_.edge_count(), "too many wide weak-SPQR edges");
            }

            void add_local_degree(Id node, unsigned direction)
            {
                const std::size_t index = checked_size(node, "wide weak-SPQR edge endpoint");
                std::uint8_t &packed = degree_bytes_[index];
                const unsigned shift = direction * 4;
                const std::uint8_t value = static_cast<std::uint8_t>((packed >> shift) & 15u);
                if (value != 15)
                {
                    packed = static_cast<std::uint8_t>(packed + (1u << shift));
                }
                else
                {
                    ++degree_overflow_[node][direction];
                }
            }

            Id local_degree(Id node, unsigned direction) const
            {
                const std::uint8_t packed =
                    degree_bytes_[checked_size(node, "wide weak-SPQR degree node")];
                Id value = (packed >> (direction * 4)) & 15u;
                if (value == 15)
                {
                    const auto found = degree_overflow_.find(node);
                    if (found != degree_overflow_.end())
                        value += found->second[direction];
                }
                return value;
            }

            Id global_degree(Id node, unsigned direction) const
            {
                return direction == 0 ? input_.global_in->get(node) : input_.global_out->get(node);
            }

            bool whole_block_candidate(Id source, Id sink, Id back_count, Id unbalanced)
            {
                if (source == invalid || sink == invalid || source == sink)
                    return false;
                const bool source_balanced = local_degree(source, 0) == global_degree(source, 0) &&
                                             local_degree(source, 1) == global_degree(source, 1);
                const bool sink_balanced = local_degree(sink, 0) == global_degree(sink, 0) &&
                                           local_degree(sink, 1) == global_degree(sink, 1);
                if (unbalanced !=
                    static_cast<Id>(!source_balanced) + static_cast<Id>(!sink_balanced))
                {
                    return false;
                }
                if (local_degree(source, 0) != back_count ||
                    local_degree(source, 1) != global_degree(source, 1) ||
                    local_degree(sink, 1) != back_count ||
                    local_degree(sink, 0) != global_degree(sink, 0))
                {
                    return false;
                }
                result_.bubbles.emplace_back(source, sink);
                result_.risky.emplace_back(source, sink);
                return true;
            }

            void collect_whole_block_candidate()
            {
                Id source = invalid;
                Id sink = invalid;
                Id unbalanced = 0;
                for (Id position = 0; position < input_.selected_node_count(); ++position)
                {
                    const Id node = input_.node_id(position);
                    if (node >= input_.node_count)
                    {
                        throw std::runtime_error("wide weak-SPQR block node is out of range");
                    }
                    const Id local_in = local_degree(node, 0);
                    const Id local_out = local_degree(node, 1);
                    if (local_in == 0 && local_out == 0)
                        continue;
                    const Id global_in_value = global_degree(node, 0);
                    const Id global_out_value = global_degree(node, 1);
                    if (local_in != global_in_value || local_out != global_out_value)
                        ++unbalanced;
                    const bool is_source = local_in == 0 && local_out == global_out_value;
                    const bool is_sink = local_out == 0 && local_in == global_in_value;
                    if (is_source != is_sink)
                    {
                        Id &endpoint = is_source ? source : sink;
                        if (endpoint != invalid)
                            endpoint = input_.node_count;
                        else
                            endpoint = node;
                    }
                }
                if (source < input_.node_count && sink < input_.node_count &&
                    whole_block_candidate(source, sink, 0, unbalanced))
                {
                    return;
                }
                for (Id position = 0; position < input_.edge_count(); ++position)
                {
                    const Id edge = input_.edge_id(position);
                    const Id reverse_source = edge_target(edge);
                    const Id reverse_sink = edge_source(edge);
                    if (local_degree(reverse_source, 0) == 1 &&
                        local_degree(reverse_sink, 1) == 1 &&
                        whole_block_candidate(reverse_source, reverse_sink, 1, unbalanced))
                    {
                        return;
                    }
                }
            }

            void build_compression()
            {
                const std::size_t nodes =
                    checked_size(input_.node_count, "too many wide weak-SPQR nodes");
                degree_bytes_.reset(static_cast<std::uint8_t *>(std::calloc(nodes, 1)));
                if (degree_bytes_ == nullptr)
                    throw std::bad_alloc();
                for (Id position = 0; position < input_.edge_count(); ++position)
                {
                    const Id edge = input_.edge_id(position);
                    if (edge >= input_.source->size())
                    {
                        throw std::runtime_error("wide weak-SPQR edge is out of range");
                    }
                    const Id source = edge_source(edge);
                    const Id target = edge_target(edge);
                    if (source >= input_.node_count || target >= input_.node_count)
                    {
                        throw std::runtime_error("wide weak-SPQR endpoint is out of range");
                    }
                    add_local_degree(source, 1);
                    add_local_degree(target, 0);
                    if (source == target)
                        forced_anchors_.push_back(source);
                }
                collect_whole_block_candidate();

                bool has_anchor = false;
                for (Id position = 0; position < input_.selected_node_count(); ++position)
                {
                    const Id node = input_.node_id(position);
                    const Id degree = local_degree(node, 0) + local_degree(node, 1);
                    degree_bytes_[static_cast<std::size_t>(node)] = degree == 2 ? 1 : 0;
                    if (degree != 0 && degree != 2)
                        has_anchor = true;
                }
                for (const Id node : forced_anchors_)
                {
                    degree_bytes_[checked_size(node, "wide weak-SPQR loop node")] = 0;
                    has_anchor = true;
                }
                std::vector<Id>().swap(forced_anchors_);
                if (!has_anchor && input_.edge_count() != 0)
                {
                    degree_bytes_[checked_size(edge_source(input_.edge_id(0)),
                                               "wide weak-SPQR anchor")] = 0;
                }
                std::unordered_map<Id, std::array<Id, 2>>().swap(degree_overflow_);

                SpCompressHandle *handle = nullptr;
                const Id edges = input_.edge_count();
                SpCompressEdgeSelection selection{};
                if (input_.block_edges != nullptr)
                {
                    selection.packed_u40_low_ptr = input_.block_edges->low;
                    selection.packed_u40_high_ptr = input_.block_edges->high;
                    selection.packed_u64_ptr = input_.block_edges->values;
                    selection.identity_prefix_len = input_.block_edges->identity_prefix;
                    selection.total_len = input_.block_edges->length;
                    selection.begin = input_.block_edge_begin;
                    selection.count = edges;
                }
                if (input_.source->uses_u64())
                {
                    handle = input_.block_edges == nullptr
                                 ? sp_compress_indexed_ffi_u64(
                                       input_.node_count, input_.source->u64_data(),
                                       input_.target->u64_data(), edges, degree_bytes_.get(),
                                       input_.node_count, 1)
                                 : sp_compress_indexed_subset_ffi_u64(
                                       input_.node_count, input_.source->u64_data(),
                                       input_.target->u64_data(), input_.source->size(), &selection,
                                       degree_bytes_.get(), input_.node_count, 1);
                }
                else
                {
                    handle = input_.block_edges == nullptr
                                 ? sp_compress_indexed_ffi_u40(
                                       input_.node_count, input_.source->low_data(),
                                       input_.target->low_data(), input_.source->high_data(),
                                       input_.target->high_data(), edges, degree_bytes_.get(),
                                       input_.node_count, 1)
                                 : sp_compress_indexed_subset_ffi_u40(
                                       input_.node_count, input_.source->low_data(),
                                       input_.target->low_data(), input_.source->high_data(),
                                       input_.target->high_data(), input_.source->size(),
                                       &selection, degree_bytes_.get(), input_.node_count, 1);
                }
                view_.emplace(handle);
                degree_bytes_.reset();
            }

            Count global_in(Id node) const { return clamp_count(input_.global_in->get(node)); }

            Count global_out(Id node) const { return clamp_count(input_.global_out->get(node)); }

            Id edge_source(Id edge) const noexcept { return input_.source_at(edge); }
            Id edge_target(Id edge) const noexcept { return input_.target_at(edge); }

            static bool is_macro(Id child) noexcept { return SP_COMPRESS_CHILD_IS_MACRO64(child); }

            static Id macro_id(Id child) noexcept { return SP_COMPRESS_CHILD_AS_MACRO64(child); }

            static Id edge_id(Id child) noexcept { return SP_COMPRESS_CHILD_AS_EDGE64(child); }

            static void reset_state(State &state, Id source, Id sink)
            {
                state = State{};
                state.source = source;
                state.sink = sink;
            }

            static void merge_state(State &state, const State &sub)
            {
                if (sub.source == state.source)
                {
                    state.local_out_source =
                        add_count(state.local_out_source, sub.local_out_source);
                    state.local_in_source = add_count(state.local_in_source, sub.local_in_source);
                }
                else if (sub.sink == state.source)
                {
                    state.local_out_source = add_count(state.local_out_source, sub.local_out_sink);
                    state.local_in_source = add_count(state.local_in_source, sub.local_in_sink);
                }
                if (sub.source == state.sink)
                {
                    state.local_out_sink = add_count(state.local_out_sink, sub.local_out_source);
                    state.local_in_sink = add_count(state.local_in_sink, sub.local_in_source);
                }
                else if (sub.sink == state.sink)
                {
                    state.local_out_sink = add_count(state.local_out_sink, sub.local_out_sink);
                    state.local_in_sink = add_count(state.local_in_sink, sub.local_in_sink);
                }
                if (sub.source == state.source && sub.sink == state.sink)
                {
                    state.direct_forward = state.direct_forward || sub.direct_forward;
                    state.direct_reverse = state.direct_reverse || sub.direct_reverse;
                }
                else if (sub.source == state.sink && sub.sink == state.source)
                {
                    state.direct_forward = state.direct_forward || sub.direct_reverse;
                    state.direct_reverse = state.direct_reverse || sub.direct_forward;
                }
                state.acyclic = state.acyclic && sub.acyclic;
                state.global_source_sink = state.global_source_sink || sub.global_source_sink;
                state.leakage = state.leakage || sub.leakage;
            }

            void add_edge_to_state(State &state, Id edge) const
            {
                const Id source = edge_source(edge);
                const Id sink = edge_target(edge);
                if (source == state.source)
                    state.local_out_source = add_count(state.local_out_source, 1);
                if (sink == state.source)
                    state.local_in_source = add_count(state.local_in_source, 1);
                if (source == state.sink)
                    state.local_out_sink = add_count(state.local_out_sink, 1);
                if (sink == state.sink)
                    state.local_in_sink = add_count(state.local_in_sink, 1);
                if (source == state.source && sink == state.sink)
                    state.direct_forward = true;
                if (source == state.sink && sink == state.source)
                    state.direct_reverse = true;
            }

            EndpointDegree endpoint_degree(Id child) const
            {
                EndpointDegree out;
                if (!is_macro(child))
                {
                    const Id edge = edge_id(child);
                    out.first = edge_source(edge);
                    out.second = edge_target(edge);
                    out.out_first = 1;
                    out.in_second = 1;
                    return out;
                }
                const State &state =
                    macro_states_.at(checked_size(macro_id(child), "wide macro id"));
                out.first = state.source;
                out.second = state.sink;
                out.out_first = state.local_out_source;
                out.in_first = state.local_in_source;
                out.out_second = state.local_out_sink;
                out.in_second = state.local_in_sink;
                return out;
            }

            bool series_leakage_path(const SpCompressNode64 &macro, State &state) const
            {
                if (macro.children_count == 0)
                    return true;

                Id current = macro.left;
                Count pending_out = 0;
                Count pending_in = 0;
                const auto check_internal = [&](Id node, Count out, Count in)
                {
                    if (node == macro.left || node == macro.right)
                        return;
                    if (global_in(node) != in || global_out(node) != out)
                        state.leakage = true;
                    if (global_in(node) == 0 || global_out(node) == 0)
                        state.global_source_sink = true;
                };

                for (Id index = 0; index < macro.children_count; ++index)
                {
                    const Id child = macro_view().children_ptr[macro.children_offset + index];
                    const EndpointDegree degree = endpoint_degree(child);
                    Id next = invalid;
                    Count entry_out = 0;
                    Count entry_in = 0;
                    Count exit_out = 0;
                    Count exit_in = 0;
                    if (degree.first == current)
                    {
                        next = degree.second;
                        entry_out = degree.out_first;
                        entry_in = degree.in_first;
                        exit_out = degree.out_second;
                        exit_in = degree.in_second;
                    }
                    else if (degree.second == current)
                    {
                        next = degree.first;
                        entry_out = degree.out_second;
                        entry_in = degree.in_second;
                        exit_out = degree.out_first;
                        exit_in = degree.in_first;
                    }
                    else
                    {
                        return false;
                    }
                    pending_out = add_count(pending_out, entry_out);
                    pending_in = add_count(pending_in, entry_in);
                    check_internal(current, pending_out, pending_in);
                    current = next;
                    pending_out = exit_out;
                    pending_in = exit_in;
                }
                return current == macro.right;
            }

            void series_leakage_fallback(const SpCompressNode64 &macro, State &state)
            {
                series_degrees_.clear();
                const std::size_t children =
                    checked_size(macro.children_count, "wide macro children");
                if (children > std::numeric_limits<std::size_t>::max() / 2)
                {
                    throw std::overflow_error("too many wide macro endpoints");
                }
                series_degrees_.reserve(children * 2);
                for (Id index = 0; index < macro.children_count; ++index)
                {
                    const Id child = macro_view().children_ptr[macro.children_offset + index];
                    if (!is_macro(child))
                    {
                        const Id edge = edge_id(child);
                        series_degrees_.emplace_back(edge_source(edge), 1, 0);
                        series_degrees_.emplace_back(edge_target(edge), 0, 1);
                        continue;
                    }
                    const State &sub =
                        macro_states_.at(checked_size(macro_id(child), "wide macro id"));
                    series_degrees_.emplace_back(sub.source, sub.local_out_source,
                                                 sub.local_in_source);
                    series_degrees_.emplace_back(sub.sink, sub.local_out_sink, sub.local_in_sink);
                }
                std::sort(series_degrees_.begin(), series_degrees_.end(),
                          [](const auto &left, const auto &right)
                          { return std::get<0>(left) < std::get<0>(right); });
                for (std::size_t index = 0; index < series_degrees_.size();)
                {
                    const Id node = std::get<0>(series_degrees_[index]);
                    Count out = 0;
                    Count in = 0;
                    while (index < series_degrees_.size() &&
                           std::get<0>(series_degrees_[index]) == node)
                    {
                        out = add_count(out, std::get<1>(series_degrees_[index]));
                        in = add_count(in, std::get<2>(series_degrees_[index]));
                        ++index;
                    }
                    if (node == macro.left || node == macro.right)
                        continue;
                    if (global_in(node) != in || global_out(node) != out)
                        state.leakage = true;
                    if (global_in(node) == 0 || global_out(node) == 0)
                        state.global_source_sink = true;
                }
            }

            void compute_macro_states()
            {
                const auto &view = macro_view();
                macro_states_.resize(checked_size(view.macros_len, "too many wide macros"));
                for (Id macro_id_value = 0; macro_id_value < view.macros_len; ++macro_id_value)
                {
                    const SpCompressNode64 &macro = view.macros_ptr[macro_id_value];
                    State &state = macro_states_[checked_size(macro_id_value, "wide macro id")];
                    reset_state(state, macro.left, macro.right);
                    bool parallel_forward = false;
                    bool parallel_reverse = false;
                    for (Id index = 0; index < macro.children_count; ++index)
                    {
                        const Id child = view.children_ptr[macro.children_offset + index];
                        if (!is_macro(child))
                        {
                            const Id edge = edge_id(child);
                            add_edge_to_state(state, edge);
                            const Id source = edge_source(edge);
                            const Id sink = edge_target(edge);
                            if (source == state.source && sink == state.sink)
                                parallel_forward = true;
                            if (source == state.sink && sink == state.source)
                                parallel_reverse = true;
                            continue;
                        }
                        const Id child_id = macro_id(child);
                        if (child_id >= macro_id_value)
                        {
                            throw std::runtime_error("wide macro tree is not bottom-up");
                        }
                        const State &sub = macro_states_[checked_size(child_id, "wide macro id")];
                        merge_state(state, sub);
                        int direction = sub.direction();
                        if (sub.source == state.sink && sub.sink == state.source)
                            direction = -direction;
                        if (direction > 0)
                            parallel_forward = true;
                        if (direction < 0)
                            parallel_reverse = true;
                    }
                    if (macro.kind == SP_COMPRESS_KIND_PARALLEL && parallel_forward &&
                        parallel_reverse)
                    {
                        state.acyclic = false;
                    }
                    if (macro.kind == SP_COMPRESS_KIND_SERIES && !series_leakage_path(macro, state))
                    {
                        series_leakage_fallback(macro, state);
                    }
                }
            }

            const spqr_index::WideSpCompressView::CoreColumns &core_columns() const
            {
                return *core_.columns;
            }

            Id core_node(Id tree, Id local) const
            {
                const auto &core = core_columns();
                const Id begin = core.node_mapping_offsets[tree];
                const Id end = core.node_mapping_offsets[tree + 1];
                if (local >= end - begin)
                    throw std::runtime_error("wide core local node is out of range");
                const Id mapped = core.node_mapping_values[begin + local];
                if (mapped >= core_.inverse_size)
                {
                    throw std::runtime_error("wide core node mapping is out of range");
                }
                return core_.inverse[mapped];
            }

            bool core_child(const SkeletonEdge64 &edge, Id &child) const
            {
                const auto &view = macro_view();
                if (edge.real_edge == SPQR_INVALID_U64 || edge.real_edge >= view.core_edges_len)
                {
                    return false;
                }
                child = view.core_edges_ptr[edge.real_edge].child;
                return true;
            }

            bool core_twin(const SkeletonEdge64 &edge, Id &other) const
            {
                if (edge.real_edge != SPQR_INVALID_U64 ||
                    edge.twin_tree_node >= core_columns().tree_nodes)
                {
                    return false;
                }
                other = edge.twin_tree_node;
                return true;
            }

            Id local_endpoint(Id tree, const SkeletonEdge64 &edge, Id block_node) const
            {
                if (core_node(tree, edge.src) == block_node)
                    return edge.src;
                if (core_node(tree, edge.dst) == block_node)
                    return edge.dst;
                return invalid;
            }

            void add_child_state(State &state, Id child) const
            {
                if (is_macro(child))
                {
                    merge_state(state,
                                macro_states_[checked_size(macro_id(child), "wide macro id")]);
                }
                else
                {
                    add_edge_to_state(state, edge_id(child));
                }
            }

            static void add_state_degrees(const State &state, Id source, Id sink,
                                          std::vector<Count> &in, std::vector<Count> &out)
            {
                out[checked_size(source, "wide skeleton node")] = add_count(
                    out[checked_size(source, "wide skeleton node")], state.local_out_source);
                in[checked_size(source, "wide skeleton node")] = add_count(
                    in[checked_size(source, "wide skeleton node")], state.local_in_source);
                out[checked_size(sink, "wide skeleton node")] =
                    add_count(out[checked_size(sink, "wide skeleton node")], state.local_out_sink);
                in[checked_size(sink, "wide skeleton node")] =
                    add_count(in[checked_size(sink, "wide skeleton node")], state.local_in_sink);
            }

            Id add_state_graph(const State &state, Id tree, const SkeletonEdge64 &edge,
                               FlatGraph &graph, std::vector<Count> &in, std::vector<Count> &out,
                               bool zero_forward) const
            {
                const Id source = local_endpoint(tree, edge, state.source);
                const Id sink = local_endpoint(tree, edge, state.sink);
                if (source == invalid || sink == invalid)
                    return invalid;
                Id forward = invalid;
                const int direction = state.direction();
                if (direction == 1 || (direction == 0 && zero_forward))
                {
                    forward = graph.add_edge(source, sink);
                }
                else if (direction == -1)
                {
                    graph.add_edge(sink, source);
                }
                add_state_degrees(state, source, sink, in, out);
                return forward;
            }

            Id add_child_graph(Id child, Id tree, const SkeletonEdge64 &skeleton, FlatGraph &graph,
                               std::vector<Count> &in, std::vector<Count> &out,
                               bool zero_forward) const
            {
                if (is_macro(child))
                {
                    return add_state_graph(
                        macro_states_[checked_size(macro_id(child), "wide macro id")], tree,
                        skeleton, graph, in, out, zero_forward);
                }
                const Id edge = edge_id(child);
                const Id source = local_endpoint(tree, skeleton, edge_source(edge));
                const Id sink = local_endpoint(tree, skeleton, edge_target(edge));
                if (source == invalid || sink == invalid)
                    return invalid;
                out[checked_size(source, "wide skeleton node")] =
                    add_count(out[checked_size(source, "wide skeleton node")], 1);
                in[checked_size(sink, "wide skeleton node")] =
                    add_count(in[checked_size(sink, "wide skeleton node")], 1);
                return graph.add_edge(source, sink);
            }

            static void bump(std::uint8_t &count, Id &last, Id node)
            {
                if (count != std::numeric_limits<std::uint8_t>::max())
                    ++count;
                last = node;
            }

            void try_bubble(const State &current, const State &back, bool swap,
                            bool additional_check)
            {
                if (current.source == invalid || current.sink == invalid ||
                    back.source == invalid || back.sink == invalid)
                {
                    return;
                }
                const Id source = swap ? current.sink : current.source;
                const Id sink = swap ? current.source : current.sink;
                Count out_source = swap ? current.local_out_sink : current.local_out_source;
                Count out_sink = swap ? current.local_out_source : current.local_out_sink;
                Count in_source = swap ? current.local_in_sink : current.local_in_source;
                Count in_sink = swap ? current.local_in_source : current.local_in_sink;

                if (back.direct_forward && !swap)
                {
                    out_source = add_count(out_source, 1);
                    in_sink = add_count(in_sink, 1);
                }
                if (back.direct_reverse && swap)
                {
                    out_source = add_count(out_source, 1);
                    in_sink = add_count(in_sink, 1);
                }

                const bool pass = current.acyclic && !current.global_source_sink &&
                                  !current.leakage && out_source != 0 && in_sink != 0 &&
                                  in_source == 0 && out_sink == 0 &&
                                  global_out(source) == out_source && global_in(sink) == in_sink;
                if (!pass)
                    return;

                if (!additional_check)
                {
                    if (back.global_source_sink && back.acyclic && !back.leakage)
                    {
                        result_.risky.emplace_back(source, sink);
                    }
                    result_.bubbles.emplace_back(source, sink);
                }
                else if ((!swap && back.direct_forward) || (swap && back.direct_reverse))
                {
                    result_.bubbles.emplace_back(source, sink);
                }
            }

            void try_macro_parallel(Id macro_id_value)
            {
                const auto &view = macro_view();
                const SpCompressNode64 &macro = view.macros_ptr[macro_id_value];
                if (macro.kind != SP_COMPRESS_KIND_PARALLEL)
                    return;

                Id source = macro.left;
                Id sink = macro.right;
                const State &whole = macro_states_[checked_size(macro_id_value, "wide macro id")];
                const bool first_possible = whole.local_out_source == global_out(source) &&
                                            whole.local_in_sink == global_in(sink);
                const bool second_possible = whole.local_out_sink == global_out(sink) &&
                                             whole.local_in_source == global_in(source);
                if (!first_possible && !second_possible)
                    return;

                Count direct_forward = 0;
                Count direct_reverse = 0;
                for (Id index = 0; index < macro.children_count; ++index)
                {
                    const Id child = view.children_ptr[macro.children_offset + index];
                    if (is_macro(child))
                        continue;
                    const Id edge = edge_id(child);
                    if (edge_source(edge) == source && edge_target(edge) == sink)
                    {
                        direct_forward = add_count(direct_forward, 1);
                    }
                    else
                    {
                        direct_reverse = add_count(direct_reverse, 1);
                    }
                }

                for (unsigned pass = 0; pass < 2; ++pass)
                {
                    if ((pass == 0 && !first_possible) || (pass == 1 && !second_possible))
                    {
                        std::swap(direct_forward, direct_reverse);
                        std::swap(source, sink);
                        continue;
                    }
                    Count good_source_count = 0;
                    Id single_good = invalid;
                    Count out_sum = direct_forward;
                    Count in_sum = direct_forward;
                    bool good = true;
                    bool same_set = true;
                    Count bad_source_pole_without_back = 0;
                    Count bad_sink_pole_without_back = 0;
                    Count bad_acyclic_without_back = 0;
                    Count bad_global_source_sink = 0;
                    Count bad_leakage = 0;

                    for (Id index = 0; index < macro.children_count; ++index)
                    {
                        const Id child = view.children_ptr[macro.children_offset + index];
                        if (!is_macro(child))
                            continue;
                        const State &state =
                            macro_states_[checked_size(macro_id(child), "wide macro id")];
                        const Count local_out =
                            state.source == source ? state.local_out_source : state.local_out_sink;
                        const Count local_in =
                            state.sink == sink ? state.local_in_sink : state.local_in_source;
                        out_sum = add_count(out_sum, local_out);
                        in_sum = add_count(in_sum, local_in);
                        const Count reverse_in =
                            state.source == source ? state.local_in_source : state.local_in_sink;
                        const Count reverse_out =
                            state.sink == sink ? state.local_out_sink : state.local_out_source;
                        const bool weak_back = local_out == 0 && local_in == 0 && reverse_in != 0 &&
                                               reverse_out != 0 && state.acyclic &&
                                               !state.global_source_sink && !state.leakage;
                        if (weak_back)
                            continue;
                        const bool has_source = local_out != 0;
                        const bool has_sink = local_in != 0;
                        same_set = same_set && has_source == has_sink;
                        if (has_source)
                        {
                            good_source_count = add_count(good_source_count, 1);
                            single_good = index;
                        }
                        if ((state.source == source && state.local_in_source != 0) ||
                            (state.source == sink && state.local_in_sink != 0))
                        {
                            good = false;
                            if (!state.direct_forward && !state.direct_reverse)
                            {
                                bad_source_pole_without_back =
                                    add_count(bad_source_pole_without_back, 1);
                            }
                        }
                        if ((state.sink == sink && state.local_out_sink != 0) ||
                            (state.sink == source && state.local_out_source != 0))
                        {
                            good = false;
                            if (!state.direct_forward && !state.direct_reverse)
                            {
                                bad_sink_pole_without_back =
                                    add_count(bad_sink_pole_without_back, 1);
                            }
                        }
                        if (!state.acyclic)
                        {
                            good = false;
                            if (!state.direct_forward && !state.direct_reverse)
                            {
                                bad_acyclic_without_back = add_count(bad_acyclic_without_back, 1);
                            }
                        }
                        if (state.global_source_sink)
                        {
                            good = false;
                            bad_global_source_sink = add_count(bad_global_source_sink, 1);
                        }
                        if (state.leakage)
                        {
                            good = false;
                            bad_leakage = add_count(bad_leakage, 1);
                        }
                    }
                    const bool non_empty = good_source_count != 0 || direct_forward > 1;
                    bool singleton = true;
                    if (good_source_count == 1 && single_good != invalid)
                    {
                        const Id child = view.children_ptr[macro.children_offset + single_good];
                        if (is_macro(child))
                        {
                            singleton =
                                view.macros_ptr[macro_id(child)].kind != SP_COMPRESS_KIND_SERIES ||
                                direct_forward != 0;
                        }
                    }
                    const bool counts_good =
                        out_sum == global_out(source) && in_sum == global_in(sink);
                    good = good && same_set && non_empty && singleton && counts_good;
                    const bool only_weak_back_failures =
                        bad_global_source_sink == 0 && bad_leakage == 0 &&
                        bad_acyclic_without_back == 0 && bad_source_pole_without_back == 0 &&
                        bad_sink_pole_without_back == 0;
                    if (!good && counts_good && same_set && non_empty && singleton &&
                        good_source_count > 1 && only_weak_back_failures)
                    {
                        good = true;
                    }
                    if (good)
                        result_.bubbles.emplace_back(source, sink);
                    std::swap(direct_forward, direct_reverse);
                    std::swap(source, sink);
                }
            }

            void collect_macro_candidates()
            {
                for (Id macro = 0; macro < macro_view().macros_len; ++macro)
                {
                    try_macro_parallel(macro);
                }
            }

            const SpCompressTreeView64 &macro_view() const noexcept { return view_->view(); }

            void build_core_context()
            {
                core_.columns = &view_->core_columns();
                core_.inverse = view_->core_node_inv();
                core_.inverse_size = view_->core_node_inv_size();
                const auto &core = core_columns();
                if (core.tree_nodes == 0 || core.root >= core.tree_nodes)
                {
                    throw std::runtime_error("empty wide core SPQR tree");
                }
                const std::size_t trees = checked_size(core.tree_nodes, "too many wide core trees");
                std::vector<std::uint8_t> entered(trees, 0);
                std::vector<Id> stack;
                stack.reserve(trees);
                core_.postorder.clear();
                core_.postorder.reserve(trees);
                stack.push_back(core.root);
                while (!stack.empty())
                {
                    const Id tree = stack.back();
                    const std::size_t index = checked_size(tree, "wide core tree node");
                    if (!entered[index])
                    {
                        entered[index] = 1;
                        for (Id child = core.children_offsets[tree];
                             child < core.children_offsets[tree + 1]; ++child)
                        {
                            const Id next = core.child_nodes[child];
                            if (next >= core.tree_nodes)
                            {
                                throw std::runtime_error("wide core child is out of range");
                            }
                            stack.push_back(next);
                        }
                    }
                    else
                    {
                        stack.pop_back();
                        core_.postorder.push_back(tree);
                    }
                }
                if (core_.postorder.size() != trees)
                {
                    throw std::runtime_error("wide core SPQR tree is disconnected");
                }
            }

            void compute_core_down()
            {
                const auto &core = core_columns();
                const std::size_t trees = checked_size(core.tree_nodes, "too many wide core trees");
                down_.assign(trees, State{});
                up_.assign(trees, State{});
                node_states_.assign(trees, NodeState{});

                for (const Id tree : core_.postorder)
                {
                    if (tree == core.root)
                        continue;
                    const Id parent = core.node_parents[tree];
                    const Id begin = core.skeleton_offsets[tree];
                    const Id end = core.skeleton_offsets[tree + 1];
                    Id parent_edge = invalid;
                    for (Id edge = begin; edge < end; ++edge)
                    {
                        Id other = invalid;
                        if (core_twin(core.skeleton[edge], other) && other == parent)
                        {
                            parent_edge = edge;
                            break;
                        }
                    }
                    if (parent_edge == invalid)
                    {
                        throw std::runtime_error("wide core tree edge has no skeleton twin");
                    }

                    const SkeletonEdge64 &pole = core.skeleton[parent_edge];
                    State &state = down_[checked_size(tree, "wide core tree node")];
                    reset_state(state, core_node(tree, pole.dst), core_node(tree, pole.src));
                    const Id local_nodes =
                        core.node_mapping_offsets[tree + 1] - core.node_mapping_offsets[tree];
                    const std::size_t local_size =
                        checked_size(local_nodes, "wide core skeleton nodes");
                    in_.assign(local_size, 0);
                    out_.assign(local_size, 0);
                    graph_.reset(local_nodes, end - begin);

                    for (Id edge = begin; edge < end; ++edge)
                    {
                        if (edge == parent_edge)
                            continue;
                        const SkeletonEdge64 &skeleton = core.skeleton[edge];
                        Id child = invalid;
                        if (core_child(skeleton, child))
                        {
                            add_child_state(state, child);
                            add_child_graph(child, tree, skeleton, graph_, in_, out_, true);
                            if (core.node_types[tree] == SPQR_NODE_TYPE_P && !is_macro(child))
                            {
                                const Id real = edge_id(child);
                                const Id source = edge_source(real);
                                const Id sink = edge_target(real);
                                if (source == state.source && sink == state.sink)
                                {
                                    state.direct_forward = true;
                                }
                                if (source == state.sink && sink == state.source)
                                {
                                    state.direct_reverse = true;
                                }
                            }
                        }
                        else
                        {
                            Id subtree = invalid;
                            if (!core_twin(skeleton, subtree))
                                continue;
                            const State &child_state =
                                down_[checked_size(subtree, "wide core child")];
                            merge_state(state, child_state);
                            add_state_graph(child_state, tree, skeleton, graph_, in_, out_, false);
                        }
                    }

                    state.local_out_source = out_[checked_size(pole.dst, "wide core pole")];
                    state.local_in_source = in_[checked_size(pole.dst, "wide core pole")];
                    state.local_out_sink = out_[checked_size(pole.src, "wide core pole")];
                    state.local_in_sink = in_[checked_size(pole.src, "wide core pole")];
                    for (Id local = 0; local < local_nodes; ++local)
                    {
                        const Id node = core_node(tree, local);
                        if (node == state.source || node == state.sink)
                            continue;
                        if (global_in(node) != in_[static_cast<std::size_t>(local)] ||
                            global_out(node) != out_[static_cast<std::size_t>(local)])
                        {
                            state.leakage = true;
                        }
                        if (global_in(node) == 0 || global_out(node) == 0)
                        {
                            state.global_source_sink = true;
                        }
                    }
                    if (state.acyclic)
                        state.acyclic = graph_.is_acyclic();

                    NodeState &parent_state =
                        node_states_[checked_size(parent, "wide core parent")];
                    if (!state.acyclic)
                        bump(parent_state.cycles, parent_state.last_cycle, tree);
                    if (state.global_source_sink)
                    {
                        bump(parent_state.source_sinks, parent_state.last_source_sink, tree);
                    }
                    if (state.leakage)
                        bump(parent_state.leakages, parent_state.last_leakage, tree);
                }
            }

            void mark_parent_problem(CoreRef &ref, Id tree, std::uint8_t NodeState::*count,
                                     Id NodeState::*last, bool State::*flag)
            {
                NodeState &state = node_states_[checked_size(ref.other, "wide core neighbor")];
                if (!(ref.update->*flag))
                    bump(state.*count, state.*last, tree);
                ref.update->*flag = true;
            }

            void compute_core_up()
            {
                const auto &core = core_columns();
                for (auto order = core_.postorder.rbegin(); order != core_.postorder.rend();
                     ++order)
                {
                    const Id tree = *order;
                    const Id local_nodes =
                        core.node_mapping_offsets[tree + 1] - core.node_mapping_offsets[tree];
                    const std::size_t local_size =
                        checked_size(local_nodes, "wide core skeleton nodes");
                    const Id begin = core.skeleton_offsets[tree];
                    const Id end = core.skeleton_offsets[tree + 1];
                    in_.assign(local_size, 0);
                    out_.assign(local_size, 0);
                    source_sink_.assign(local_size, 0);
                    leaking_.assign(local_size, 0);
                    graph_.reset(local_nodes, end - begin);
                    refs_.clear();

                    for (Id edge = begin; edge < end; ++edge)
                    {
                        const SkeletonEdge64 &skeleton = core.skeleton[edge];
                        Id child = invalid;
                        if (core_child(skeleton, child))
                        {
                            add_child_graph(child, tree, skeleton, graph_, in_, out_, true);
                            continue;
                        }
                        Id other = invalid;
                        if (!core_twin(skeleton, other))
                            continue;
                        const bool parent_branch = other == core.node_parents[tree];
                        const State *opposite =
                            parent_branch ? &up_[checked_size(tree, "wide core tree")]
                                          : &down_[checked_size(other, "wide core child")];
                        State *update = parent_branch
                                            ? &down_[checked_size(tree, "wide core tree")]
                                            : &up_[checked_size(other, "wide core child")];
                        if (!parent_branch)
                        {
                            reset_state(*update,
                                        down_[checked_size(other, "wide core child")].source,
                                        down_[checked_size(other, "wide core child")].sink);
                        }
                        const Id source = local_endpoint(tree, skeleton, opposite->source);
                        const Id sink = local_endpoint(tree, skeleton, opposite->sink);
                        const Id forward =
                            add_state_graph(*opposite, tree, skeleton, graph_, in_, out_, true);
                        if (source != invalid && sink != invalid)
                        {
                            refs_.push_back({other, update, opposite, source, sink, forward});
                        }
                    }
                    if (refs_.empty())
                        continue;

                    Id local_source_sinks = 0;
                    Id local_leakages = 0;
                    for (Id local = 0; local < local_nodes; ++local)
                    {
                        const Id node = core_node(tree, local);
                        if (global_in(node) == 0 || global_out(node) == 0)
                        {
                            source_sink_[static_cast<std::size_t>(local)] = 1;
                            ++local_source_sinks;
                        }
                        if (global_in(node) != in_[static_cast<std::size_t>(local)] ||
                            global_out(node) != out_[static_cast<std::size_t>(local)])
                        {
                            leaking_[static_cast<std::size_t>(local)] = 1;
                            ++local_leakages;
                        }
                    }

                    if (core.node_types[tree] == SPQR_NODE_TYPE_P && local_nodes >= 2)
                    {
                        const Id pole0 = core_node(tree, 0);
                        const Id pole1 = core_node(tree, 1);
                        Count forward = 0;
                        Count reverse = 0;
                        for (Id edge = begin; edge < end; ++edge)
                        {
                            Id child = invalid;
                            if (!core_child(core.skeleton[edge], child) || is_macro(child))
                                continue;
                            const Id real = edge_id(child);
                            if (edge_source(real) == pole0 && edge_target(real) == pole1)
                            {
                                forward = add_count(forward, 1);
                            }
                            else if (edge_source(real) == pole1 && edge_target(real) == pole0)
                            {
                                reverse = add_count(reverse, 1);
                            }
                        }
                        for (CoreRef &ref : refs_)
                        {
                            if (ref.update->source == pole0 && ref.update->sink == pole1)
                            {
                                ref.update->direct_forward |= forward != 0;
                                ref.update->direct_reverse |= reverse != 0;
                            }
                            else if (ref.update->source == pole1 && ref.update->sink == pole0)
                            {
                                ref.update->direct_forward |= reverse != 0;
                                ref.update->direct_reverse |= forward != 0;
                            }
                        }
                    }

                    const NodeState current = node_states_[checked_size(tree, "wide core tree")];
                    if (current.cycles >= 2)
                    {
                        for (CoreRef &ref : refs_)
                        {
                            if (ref.update->acyclic)
                            {
                                NodeState &neighbor =
                                    node_states_[checked_size(ref.other, "wide core neighbor")];
                                bump(neighbor.cycles, neighbor.last_cycle, tree);
                            }
                            ref.update->acyclic = false;
                        }
                    }
                    else if (current.cycles == 1)
                    {
                        for (CoreRef &ref : refs_)
                        {
                            const bool acyclic = ref.other == current.last_cycle &&
                                                 graph_.is_acyclic(ref.forward_edge);
                            if (ref.update->acyclic && !acyclic)
                            {
                                NodeState &neighbor =
                                    node_states_[checked_size(ref.other, "wide core neighbor")];
                                bump(neighbor.cycles, neighbor.last_cycle, tree);
                            }
                            ref.update->acyclic = ref.update->acyclic && acyclic;
                        }
                    }
                    else if (!graph_.is_acyclic())
                    {
                        for (CoreRef &ref : refs_)
                        {
                            const bool acyclic =
                                ref.forward_edge != invalid && graph_.is_acyclic(ref.forward_edge);
                            if (ref.update->acyclic && !acyclic)
                            {
                                NodeState &neighbor =
                                    node_states_[checked_size(ref.other, "wide core neighbor")];
                                bump(neighbor.cycles, neighbor.last_cycle, tree);
                            }
                            ref.update->acyclic = ref.update->acyclic && acyclic;
                        }
                    }

                    for (CoreRef &ref : refs_)
                    {
                        if (current.source_sinks >= 2 ||
                            (current.source_sinks == 1 && ref.other != current.last_source_sink) ||
                            static_cast<Id>(
                                source_sink_[checked_size(ref.source, "wide core node")]) +
                                    source_sink_[checked_size(ref.sink, "wide core node")] <
                                local_source_sinks)
                        {
                            mark_parent_problem(ref, tree, &NodeState::source_sinks,
                                                &NodeState::last_source_sink,
                                                &State::global_source_sink);
                        }
                        if (current.leakages >= 2 ||
                            (current.leakages == 1 && ref.other != current.last_leakage) ||
                            static_cast<Id>(leaking_[checked_size(ref.source, "wide core node")]) +
                                    leaking_[checked_size(ref.sink, "wide core node")] <
                                local_leakages)
                        {
                            mark_parent_problem(ref, tree, &NodeState::leakages,
                                                &NodeState::last_leakage, &State::leakage);
                        }
                        ref.update->local_in_source =
                            subtract_count(in_[checked_size(ref.source, "wide core node")],
                                           ref.opposite->local_in_source);
                        ref.update->local_out_source =
                            subtract_count(out_[checked_size(ref.source, "wide core node")],
                                           ref.opposite->local_out_source);
                        ref.update->local_in_sink =
                            subtract_count(in_[checked_size(ref.sink, "wide core node")],
                                           ref.opposite->local_in_sink);
                        ref.update->local_out_sink =
                            subtract_count(out_[checked_size(ref.sink, "wide core node")],
                                           ref.opposite->local_out_sink);
                    }
                }
            }

            void compute_core_states()
            {
                compute_core_down();
                compute_core_up();
            }

            void try_core_parallel(Id tree)
            {
                const auto &core = core_columns();
                if (core.node_types[tree] != SPQR_NODE_TYPE_P ||
                    core.node_mapping_offsets[tree + 1] - core.node_mapping_offsets[tree] < 2)
                {
                    return;
                }
                Id source = core_node(tree, 0);
                Id sink = core_node(tree, 1);
                const Id begin = core.skeleton_offsets[tree];
                const Id end = core.skeleton_offsets[tree + 1];
                Count direct_forward = 0;
                Count direct_reverse = 0;
                for (Id edge = begin; edge < end; ++edge)
                {
                    Id child = invalid;
                    if (!core_child(core.skeleton[edge], child) || is_macro(child))
                        continue;
                    const Id real = edge_id(child);
                    if (edge_source(real) == source && edge_target(real) == sink)
                    {
                        direct_forward = add_count(direct_forward, 1);
                    }
                    else if (edge_source(real) == sink && edge_target(real) == source)
                    {
                        direct_reverse = add_count(direct_reverse, 1);
                    }
                }

                for (unsigned pass = 0; pass < 2; ++pass)
                {
                    Count good_sources = 0;
                    Count out_sum = direct_forward;
                    Count in_sum = direct_forward;
                    bool good = true;
                    bool same_set = true;
                    bool bad_global = false;
                    bool bad_leakage = false;
                    Count bad_source_without_back = 0;
                    Count bad_sink_without_back = 0;
                    Count bad_cycle_without_back = 0;
                    Branch single;

                    const auto add_branch = [&](const State &state, Branch branch)
                    {
                        const Count local_out =
                            state.source == source ? state.local_out_source : state.local_out_sink;
                        const Count local_in =
                            state.sink == sink ? state.local_in_sink : state.local_in_source;
                        out_sum = add_count(out_sum, local_out);
                        in_sum = add_count(in_sum, local_in);
                        const Count reverse_in =
                            state.source == source ? state.local_in_source : state.local_in_sink;
                        const Count reverse_out =
                            state.sink == sink ? state.local_out_sink : state.local_out_source;
                        if (local_out == 0 && local_in == 0 && reverse_in != 0 &&
                            reverse_out != 0 && state.acyclic && !state.global_source_sink &&
                            !state.leakage)
                        {
                            return;
                        }
                        const bool has_source = local_out != 0;
                        const bool has_sink = local_in != 0;
                        same_set = same_set && has_source == has_sink;
                        if (has_source)
                        {
                            good_sources = add_count(good_sources, 1);
                            single = branch;
                            if (reverse_in != 0)
                            {
                                good = false;
                                if (!state.direct_forward && !state.direct_reverse)
                                {
                                    bad_source_without_back = add_count(bad_source_without_back, 1);
                                }
                            }
                        }
                        if (has_sink && reverse_out != 0)
                        {
                            good = false;
                            if (!state.direct_forward && !state.direct_reverse)
                            {
                                bad_sink_without_back = add_count(bad_sink_without_back, 1);
                            }
                        }
                        if ((has_source || has_sink) && !state.acyclic)
                        {
                            good = false;
                            if (!state.direct_forward && !state.direct_reverse)
                            {
                                bad_cycle_without_back = add_count(bad_cycle_without_back, 1);
                            }
                        }
                        if (has_source || has_sink)
                        {
                            bad_global = bad_global || state.global_source_sink;
                            bad_leakage = bad_leakage || state.leakage;
                            good = good && !state.global_source_sink && !state.leakage;
                        }
                    };

                    for (Id edge = begin; edge < end; ++edge)
                    {
                        const SkeletonEdge64 &skeleton = core.skeleton[edge];
                        Id child = invalid;
                        if (core_child(skeleton, child))
                        {
                            if (!is_macro(child))
                                continue;
                            const Id macro = macro_id(child);
                            add_branch(macro_states_[checked_size(macro, "wide macro id")],
                                       {Branch::Kind::macro, macro});
                            continue;
                        }
                        Id other = invalid;
                        if (!core_twin(skeleton, other))
                            continue;
                        const State &state = core.node_parents[other] == tree
                                                 ? down_[checked_size(other, "wide core child")]
                                                 : up_[checked_size(tree, "wide core tree")];
                        add_branch(state, {Branch::Kind::tree, other});
                    }

                    const bool non_empty = good_sources != 0 || direct_forward > 1;
                    bool singleton = true;
                    if (good_sources == 1 && single.kind == Branch::Kind::tree)
                    {
                        singleton =
                            single.id < core.tree_nodes &&
                            (core.node_types[single.id] != SPQR_NODE_TYPE_S || direct_forward != 0);
                    }
                    else if (good_sources == 1 && single.kind == Branch::Kind::macro)
                    {
                        singleton =
                            single.id < macro_view().macros_len &&
                            (macro_view().macros_ptr[single.id].kind != SP_COMPRESS_KIND_SERIES ||
                             direct_forward != 0);
                    }
                    const bool counts_good =
                        out_sum == global_out(source) && in_sum == global_in(sink);
                    good = good && same_set && non_empty && singleton && counts_good;
                    const bool only_back_failures =
                        !bad_global && !bad_leakage && bad_cycle_without_back == 0 &&
                        bad_source_without_back == 0 && bad_sink_without_back == 0;
                    if (!good && counts_good && same_set && non_empty && singleton &&
                        good_sources > 1 && only_back_failures)
                    {
                        good = true;
                    }
                    if (good)
                        result_.bubbles.emplace_back(source, sink);
                    std::swap(source, sink);
                    std::swap(direct_forward, direct_reverse);
                }
            }

            void collect_core_candidates()
            {
                const auto &core = core_columns();
                for (Id child = 0; child < core.tree_nodes; ++child)
                {
                    if (child == core.root)
                        continue;
                    const Id parent = core.node_parents[child];
                    if (parent >= core.tree_nodes)
                        continue;
                    const State &down = down_[checked_size(child, "wide core child")];
                    const State &up = up_[checked_size(child, "wide core child")];
                    const std::uint8_t child_type = core.node_types[child];
                    const std::uint8_t parent_type = core.node_types[parent];
                    if ((child_type == SPQR_NODE_TYPE_R && parent_type != SPQR_NODE_TYPE_P) ||
                        (child_type == SPQR_NODE_TYPE_P && parent_type == SPQR_NODE_TYPE_S))
                    {
                        const bool check = child_type == SPQR_NODE_TYPE_P;
                        try_bubble(down, up, false, check);
                        try_bubble(down, up, true, check);
                    }
                    if (child_type == SPQR_NODE_TYPE_S && parent_type == SPQR_NODE_TYPE_P)
                    {
                        try_bubble(down, up, false, true);
                        try_bubble(down, up, true, true);
                    }
                    if ((parent_type == SPQR_NODE_TYPE_R && child_type != SPQR_NODE_TYPE_P) ||
                        (parent_type == SPQR_NODE_TYPE_P && child_type == SPQR_NODE_TYPE_S))
                    {
                        const bool check = parent_type == SPQR_NODE_TYPE_P;
                        try_bubble(up, down, false, check);
                        try_bubble(up, down, true, check);
                    }
                    if (parent_type == SPQR_NODE_TYPE_S && child_type == SPQR_NODE_TYPE_P)
                    {
                        try_bubble(up, down, false, true);
                        try_bubble(up, down, true, true);
                    }
                }
                for (Id tree = 0; tree < core.tree_nodes; ++tree)
                    try_core_parallel(tree);
                collect_macro_candidates();
            }

            const Input &input_;
            struct FreeBytes
            {
                void operator()(std::uint8_t *value) const noexcept { std::free(value); }
            };

            std::unique_ptr<std::uint8_t[], FreeBytes> degree_bytes_;
            std::unordered_map<Id, std::array<Id, 2>> degree_overflow_;
            std::vector<Id> forced_anchors_;
            std::optional<spqr_index::WideSpCompressView> view_;
            std::vector<State> macro_states_;
            std::vector<std::tuple<Id, Count, Count>> series_degrees_;
            CoreContext core_;
            std::vector<State> down_;
            std::vector<State> up_;
            std::vector<NodeState> node_states_;
            std::vector<Count> in_;
            std::vector<Count> out_;
            std::vector<std::uint8_t> source_sink_;
            std::vector<std::uint8_t> leaking_;
            std::vector<CoreRef> refs_;
            FlatGraph graph_;
            Result result_;
        };

    }

    Result solve(const Input &input)
    {
        return Kernel(input).run();
    }

}

// Finds superbubbles in a directed graph with 64 bit node ids, using several threads.
namespace wide_clsd
{
    namespace
    {

        constexpr Vertex none = std::numeric_limits<Vertex>::max();

        enum State : std::uint8_t
        {
            clean,
            cycle_search_state,
            cycle_finished,
            cycle,
            path,
            path_finished,
            detect_state,
            finished,
        };

        std::size_t as_size(Vertex value, const char *what)
        {
            if (value > static_cast<Vertex>(std::numeric_limits<std::size_t>::max()))
            {
                throw std::runtime_error(what);
            }
            return static_cast<std::size_t>(value);
        }

        std::size_t checked_count(Vertex value, const char *what)
        {
            const std::size_t count = as_size(value, what);
            if (count > std::vector<Vertex>().max_size())
                throw std::runtime_error(what);
            return count;
        }

        Vertex checked_add(Vertex left, Vertex right, const char *what)
        {
            if (right > std::numeric_limits<Vertex>::max() - left)
            {
                throw std::runtime_error(what);
            }
            return left + right;
        }

        IdColumn::Width column_width(Vertex value)
        {
            constexpr Vertex max_u32 = std::numeric_limits<std::uint32_t>::max();
            constexpr Vertex max_u40 = (Vertex{1} << 40) - 1;
            return value <= max_u32   ? IdColumn::Width::u32
                   : value <= max_u40 ? IdColumn::Width::u40
                                      : IdColumn::Width::u64;
        }

    }

    Tree::Tree(const Tree &other) : entrance(other.entrance), exit(other.exit)
    {
        nested_tree::copy_children(other, *this);
    }

    Tree &Tree::operator=(Tree other)
    {
        swap(other);
        return *this;
    }

    Tree::~Tree()
    {
        nested_tree::clear_children(*this);
    }

    void Tree::swap(Tree &other) noexcept
    {
        nested_tree::swap_members(*this, other);
    }

    IdColumn::IdColumn(std::vector<Vertex> values)
    {
        assign(std::move(values));
    }

    void IdColumn::assign(std::vector<Vertex> values)
    {
        Vertex maximum = 0;
        for (const Vertex value : values)
            maximum = std::max(maximum, value);

        const Width width = column_width(maximum);
        u32_ = {};
        u40_ = {};
        u64_ = {};
        width_ = width;
        size_ = 0;
        if (width == Width::u64)
        {
            u64_ = std::move(values);
            size_ = static_cast<Vertex>(u64_.size());
            return;
        }
        reserve(static_cast<Vertex>(values.size()));
        for (const Vertex value : values)
            append(value);
    }

    void IdColumn::reserve(Vertex count)
    {
        const std::size_t size = as_size(count, "wide CLSD column size overflows size_t");
        switch (width_)
        {
        case Width::u32:
            u32_.reserve(size);
            return;
        case Width::u40:
            if (size > std::numeric_limits<std::size_t>::max() / 5)
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u40_.reserve(size * 5);
            return;
        case Width::u64:
            u64_.reserve(size);
            return;
        }
    }

    void IdColumn::resize(Vertex count, Vertex max_value_hint)
    {
        const std::size_t size = as_size(count, "wide CLSD column size overflows size_t");
        const Width width = column_width(max_value_hint);
        u32_ = {};
        u40_ = {};
        u64_ = {};
        width_ = width;
        size_ = count;
        switch (width_)
        {
        case Width::u32:
            if (size > std::vector<std::uint32_t>().max_size())
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u32_.assign(size, 0);
            return;
        case Width::u40:
            if (size > std::numeric_limits<std::size_t>::max() / 5 ||
                size * 5 > std::vector<std::uint8_t>().max_size())
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u40_.assign(size * 5, 0);
            return;
        case Width::u64:
            if (size > std::vector<Vertex>().max_size())
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u64_.assign(size, 0);
            return;
        }
    }

    void IdColumn::push_back(Vertex value)
    {
        constexpr Vertex max_u32 = std::numeric_limits<std::uint32_t>::max();
        constexpr Vertex max_u40 = (Vertex{1} << 40) - 1;
        if (width_ == Width::u32 && value > max_u32)
        {
            promote(value <= max_u40 ? Width::u40 : Width::u64);
        }
        else if (width_ == Width::u40 && value > max_u40)
        {
            promote(Width::u64);
        }
        append(value);
    }

    void IdColumn::set(Vertex index, Vertex value)
    {
        if (index >= size_)
            throw std::runtime_error("wide CLSD column index is out of range");
        const std::size_t offset = as_size(index, "wide CLSD column index overflows size_t");
        constexpr Vertex max_u32 = std::numeric_limits<std::uint32_t>::max();
        constexpr Vertex max_u40 = (Vertex{1} << 40) - 1;
        switch (width_)
        {
        case Width::u32:
            if (value > max_u32)
                break;
            u32_[offset] = static_cast<std::uint32_t>(value);
            return;
        case Width::u40:
            if (value > max_u40)
                break;
            u40_[offset * 5] = static_cast<std::uint8_t>(value);
            u40_[offset * 5 + 1] = static_cast<std::uint8_t>(value >> 8);
            u40_[offset * 5 + 2] = static_cast<std::uint8_t>(value >> 16);
            u40_[offset * 5 + 3] = static_cast<std::uint8_t>(value >> 24);
            u40_[offset * 5 + 4] = static_cast<std::uint8_t>(value >> 32);
            return;
        case Width::u64:
            u64_[offset] = value;
            return;
        }
        throw std::runtime_error("wide CLSD column max_value_hint is too small");
    }

    Vertex IdColumn::operator[](Vertex index) const
    {
        const std::size_t offset = as_size(index, "wide CLSD column index overflows size_t");
        switch (width_)
        {
        case Width::u32:
            return u32_[offset];
        case Width::u40:
        {
            const std::size_t byte = offset * 5;
            return static_cast<Vertex>(u40_[byte]) | (static_cast<Vertex>(u40_[byte + 1]) << 8) |
                   (static_cast<Vertex>(u40_[byte + 2]) << 16) |
                   (static_cast<Vertex>(u40_[byte + 3]) << 24) |
                   (static_cast<Vertex>(u40_[byte + 4]) << 32);
        }
        case Width::u64:
            return u64_[offset];
        }
        return 0;
    }

    void IdColumn::promote(Width width)
    {
        if (width == width_)
            return;
        const std::size_t size = as_size(size_, "wide CLSD column size overflows size_t");
        if (width == Width::u40)
        {
            if (size > std::numeric_limits<std::size_t>::max() / 5)
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            std::vector<std::uint8_t> values(size * 5);
            for (std::size_t i = 0; i < size; ++i)
            {
                const Vertex value = u32_[i];
                const std::size_t byte = i * 5;
                values[byte] = static_cast<std::uint8_t>(value);
                values[byte + 1] = static_cast<std::uint8_t>(value >> 8);
                values[byte + 2] = static_cast<std::uint8_t>(value >> 16);
                values[byte + 3] = static_cast<std::uint8_t>(value >> 24);
                values[byte + 4] = static_cast<std::uint8_t>(value >> 32);
            }
            u32_ = {};
            u40_ = std::move(values);
            width_ = width;
            return;
        }

        std::vector<Vertex> values(size);
        for (std::size_t i = 0; i < size; ++i)
            values[i] = (*this)[static_cast<Vertex>(i)];
        u32_ = {};
        u40_ = {};
        u64_ = std::move(values);
        width_ = Width::u64;
    }

    void IdColumn::append(Vertex value)
    {
        if (size_ == std::numeric_limits<Vertex>::max())
        {
            throw std::runtime_error("wide CLSD column size overflows uint64_t");
        }
        switch (width_)
        {
        case Width::u32:
            u32_.push_back(static_cast<std::uint32_t>(value));
            break;
        case Width::u40:
            if (size_ > static_cast<Vertex>(std::numeric_limits<std::size_t>::max() / 5 - 1))
            {
                throw std::runtime_error("wide CLSD column is too large");
            }
            u40_.resize((static_cast<std::size_t>(size_) + 1) * 5);
            u40_[static_cast<std::size_t>(size_) * 5] = static_cast<std::uint8_t>(value);
            u40_[static_cast<std::size_t>(size_) * 5 + 1] = static_cast<std::uint8_t>(value >> 8);
            u40_[static_cast<std::size_t>(size_) * 5 + 2] = static_cast<std::uint8_t>(value >> 16);
            u40_[static_cast<std::size_t>(size_) * 5 + 3] = static_cast<std::uint8_t>(value >> 24);
            u40_[static_cast<std::size_t>(size_) * 5 + 4] = static_cast<std::uint8_t>(value >> 32);
            break;
        case Width::u64:
            u64_.push_back(value);
            break;
        }
        ++size_;
    }

    namespace
    {

        std::size_t worker_count(Vertex count, std::size_t requested)
        {
            if (count < 2 || requested == 1)
                return 1;
            if (requested == 0)
                requested = std::thread::hardware_concurrency();
            if (requested == 0)
                requested = 1;
            const Vertex limit =
                std::min(count, static_cast<Vertex>(std::numeric_limits<std::size_t>::max()));
            return std::max<std::size_t>(1, std::min(requested, static_cast<std::size_t>(limit)));
        }

        template <class Function>
        void parallel_for_indexed(Vertex count, std::size_t requested, const Function &function)
        {
            const std::size_t workers = worker_count(count, requested);
            if (workers == 1)
            {
                function(0, count, 0);
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            util::thread_group threads;
            threads.reserve(workers);
            const Vertex block = count / workers;
            const Vertex remainder = count % workers;
            Vertex begin = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const Vertex length = block + (worker < remainder ? 1 : 0);
                const Vertex end = begin + length;
                threads.emplace_back(
                    [&, begin, end, worker]
                    {
                        try
                        {
                            function(begin, end, worker);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error)
                                error = std::current_exception();
                        }
                    });
                begin = end;
            }
            for (std::thread &thread : threads)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        template <class Function>
        void parallel_for(Vertex count, std::size_t requested, const Function &function)
        {
            parallel_for_indexed(count, requested, [&](Vertex begin, Vertex end, std::size_t)
                                 { function(begin, end); });
        }

        struct EdgeRange
        {
            Vertex begin;
            Vertex end;
        };

        template <class Function>
        void parallel_ranges(const std::vector<EdgeRange> &ranges, const Function &function)
        {
            if (ranges.size() < 2)
            {
                if (!ranges.empty())
                    function(ranges.front());
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            util::thread_group threads;
            threads.reserve(ranges.size());
            for (const EdgeRange range : ranges)
            {
                threads.emplace_back(
                    [&, range]
                    {
                        try
                        {
                            function(range);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error)
                                error = std::current_exception();
                        }
                    });
            }
            for (std::thread &thread : threads)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        std::vector<EdgeRange> sorted_ranges(const IdColumn &owners, std::size_t requested)
        {
            const Vertex count = owners.size();
            const std::size_t workers = worker_count(count, requested);
            if (workers == 1)
                return {{0, count}};

            std::vector<EdgeRange> ranges;
            ranges.reserve(workers);
            Vertex begin = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const std::size_t remaining_workers = workers - worker;
                Vertex end =
                    worker + 1 == workers ? count : begin + (count - begin) / remaining_workers;
                if (end == begin)
                    ++end;
                if (end != count)
                {
                    while (end < count && owners[end - 1] == owners[end])
                        ++end;
                }
                if (end != begin)
                    ranges.push_back({begin, end});
                begin = end;
                if (begin == count)
                    break;
            }
            if (ranges.empty())
                ranges.push_back({0, count});
            return ranges;
        }

        struct Csr
        {
            std::vector<Vertex> offsets;
            IdColumn neighbors;

            Vertex begin(Vertex vertex) const
            {
                return offsets[as_size(vertex, "wide CLSD vertex index overflows size_t")];
            }

            Vertex end(Vertex vertex) const
            {
                return offsets[as_size(vertex + 1, "wide CLSD vertex index overflows size_t")];
            }
        };

        struct Validation
        {
            bool source_sorted;
            bool target_sorted;
        };

        struct ValidationSlice
        {
            bool source_sorted = true;
            bool target_sorted = true;
            Vertex first_source = 0;
            Vertex last_source = 0;
            Vertex first_target = 0;
            Vertex last_target = 0;
        };

        Validation check_columns(const EdgeList &edges, std::size_t threads)
        {
            if (edges.source.size() != edges.target.size())
            {
                throw std::runtime_error("wide CLSD source and target columns differ in size");
            }
            if (edges.node_count == none)
            {
                throw std::runtime_error("wide CLSD vertex count is too large");
            }
            checked_count(edges.node_count, "wide CLSD vertex count overflows size_t");
            const std::size_t workers = worker_count(edges.source.size(), threads);
            if (workers == 1)
            {
                for (Vertex edge = 0; edge < edges.source.size(); ++edge)
                {
                    if (edges.source[edge] >= edges.node_count ||
                        edges.target[edge] >= edges.node_count)
                    {
                        throw std::runtime_error("wide CLSD edge endpoint is out of range");
                    }
                }
                return {false, false};
            }

            std::vector<ValidationSlice> slices(workers);
            parallel_for_indexed(
                edges.source.size(), threads,
                [&](Vertex begin, Vertex end, std::size_t worker)
                {
                    ValidationSlice &slice = slices[worker];
                    slice.first_source = edges.source[begin];
                    slice.first_target = edges.target[begin];
                    Vertex previous_source = slice.first_source;
                    Vertex previous_target = slice.first_target;
                    for (Vertex edge = begin; edge < end; ++edge)
                    {
                        const Vertex source = edges.source[edge];
                        const Vertex target = edges.target[edge];
                        if (source >= edges.node_count || target >= edges.node_count)
                        {
                            throw std::runtime_error("wide CLSD edge endpoint is out of range");
                        }
                        if (edge != begin)
                        {
                            slice.source_sorted = slice.source_sorted && previous_source <= source;
                            slice.target_sorted = slice.target_sorted && previous_target <= target;
                        }
                        previous_source = source;
                        previous_target = target;
                    }
                    slice.last_source = previous_source;
                    slice.last_target = previous_target;
                });

            Validation result{true, true};
            for (std::size_t worker = 0; worker < slices.size(); ++worker)
            {
                result.source_sorted = result.source_sorted && slices[worker].source_sorted;
                result.target_sorted = result.target_sorted && slices[worker].target_sorted;
                if (worker != 0)
                {
                    result.source_sorted = result.source_sorted && slices[worker - 1].last_source <=
                                                                       slices[worker].first_source;
                    result.target_sorted = result.target_sorted && slices[worker - 1].last_target <=
                                                                       slices[worker].first_target;
                }
            }
            return result;
        }

        Csr make_csr(const EdgeList &edges, bool outgoing, bool owner_sorted, std::size_t threads)
        {
            const std::size_t vertex_size =
                checked_count(edges.node_count, "wide CLSD vertex count overflows size_t");
            if (vertex_size == std::numeric_limits<std::size_t>::max())
            {
                throw std::runtime_error("wide CLSD vertex count is too large");
            }
            const Vertex edge_count = edges.source.size();
            const IdColumn &owners = outgoing ? edges.source : edges.target;
            const IdColumn &values = outgoing ? edges.target : edges.source;
            const std::vector<EdgeRange> ranges = owner_sorted
                                                      ? sorted_ranges(owners, threads)
                                                      : std::vector<EdgeRange>{{0, edge_count}};
            Csr graph;
            graph.offsets.assign(vertex_size + 1, 0);

            parallel_ranges(
                ranges,
                [&](EdgeRange range)
                {
                    for (Vertex edge = range.begin; edge < range.end; ++edge)
                    {
                        Vertex &count = graph.offsets[as_size(
                            owners[edge] + 1, "wide CLSD vertex index overflows size_t")];
                        count = checked_add(count, 1, "wide CLSD degree overflows uint64_t");
                    }
                });
            for (std::size_t vertex = 1; vertex < graph.offsets.size(); ++vertex)
            {
                graph.offsets[vertex] =
                    checked_add(graph.offsets[vertex], graph.offsets[vertex - 1],
                                "wide CLSD edge count overflows uint64_t");
            }

            graph.neighbors.resize(edge_count, edges.node_count - 1);
            parallel_ranges(
                ranges,
                [&](EdgeRange range)
                {
                    for (Vertex edge = range.end; edge != range.begin; --edge)
                    {
                        const Vertex index = edge - 1;
                        Vertex &cursor = graph.offsets[as_size(
                            owners[index] + 1, "wide CLSD vertex index overflows size_t")];
                        graph.neighbors.set(--cursor, values[index]);
                    }
                });

            for (std::size_t vertex = 0; vertex < vertex_size; ++vertex)
            {
                graph.offsets[vertex] = graph.offsets[vertex + 1];
            }
            graph.offsets.back() = edge_count;

            std::unordered_set<Vertex> seen;
            Vertex raw_begin = 0;
            Vertex write = 0;
            for (Vertex vertex = 0; vertex < edges.node_count; ++vertex)
            {
                const std::size_t offset =
                    as_size(vertex, "wide CLSD vertex index overflows size_t");
                const Vertex raw_end = graph.offsets[offset + 1];
                const Vertex degree = raw_end - raw_begin;
                if (degree <= 1)
                {
                    if (degree == 1)
                        graph.neighbors.set(write++, graph.neighbors[raw_begin]);
                }
                else
                {
                    if (degree > static_cast<Vertex>(seen.bucket_count()))
                    {
                        seen.reserve(as_size(std::min<Vertex>(degree, 1u << 20),
                                             "wide CLSD degree overflows size_t"));
                    }
                    seen.clear();
                    for (Vertex edge = raw_begin; edge < raw_end; ++edge)
                    {
                        const Vertex neighbor = graph.neighbors[edge];
                        if (seen.insert(neighbor).second)
                            graph.neighbors.set(write++, neighbor);
                    }
                }
                raw_begin = raw_end;
                graph.offsets[offset + 1] = write;
            }
            return graph;
        }

        struct Frame
        {
            Vertex vertex;
            Vertex child;
            Vertex end;
            Vertex position = 0;
        };

        class Detector
        {
          public:
            Detector(std::uint64_t vertex_count, Csr &&outgoing, Csr &&incoming, Options options,
                     std::vector<Tree> *trees)
                : vertex_count_(vertex_count), outgoing_(std::move(outgoing)),
                  incoming_(std::move(incoming)), include_weak_(options.include_weak),
                  include_trivial_(options.include_trivial),
                  state_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  value_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  next_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  other_(checked_count(vertex_count, "wide CLSD vertex count overflows size_t")),
                  trees_(trees)
            {
                if (trees_ != nullptr)
                {
                    trees_->clear();
                    entrance_.assign(
                        checked_count(vertex_count_, "wide CLSD vertex count overflows size_t"), 0);
                    exit_.assign(
                        checked_count(vertex_count_, "wide CLSD vertex count overflows size_t"), 0);
                }
                parallel_for(vertex_count_, options.threads,
                             [&](Vertex begin, Vertex end)
                             {
                                 for (Vertex vertex = begin; vertex < end; ++vertex)
                                 {
                                     const std::size_t offset = index(vertex);
                                     state_[offset] = clean;
                                     value_[offset] = none;
                                     next_[offset] = none;
                                     other_[offset] = none;
                                 }
                             });
            }

            std::vector<Bubble> run()
            {
                for (Vertex vertex = 0; vertex < vertex_count_; ++vertex)
                {
                    if (incoming_.begin(vertex) != incoming_.end(vertex))
                        continue;
                    Vertex start = none;
                    create_postorder(vertex, start);
                    add_order(start, vertex, false);
                    detect(start, vertex);
                    finish(start, vertex, false);
                }

                for (Vertex vertex = 0; vertex < vertex_count_; ++vertex)
                {
                    if (state(vertex) == clean)
                        cycle_search(vertex);
                }

                if (trees_ != nullptr)
                    build_trees();
                return std::move(bubbles_);
            }

          private:
            State state(Vertex vertex) const { return static_cast<State>(state_[index(vertex)]); }

            void set_state(Vertex vertex, State value) { state_[index(vertex)] = value; }

            std::size_t index(Vertex vertex) const
            {
                return as_size(vertex, "wide CLSD vertex index overflows size_t");
            }

            Vertex postorder(Vertex vertex) const { return value_[index(vertex)]; }
            void set_postorder(Vertex vertex, Vertex position) { value_[index(vertex)] = position; }
            Vertex cycle_position(Vertex vertex) const { return value_[index(vertex)]; }
            void set_cycle_position(Vertex vertex, Vertex position)
            {
                value_[index(vertex)] = position;
            }
            Vertex lowlink(Vertex vertex) const { return value_[index(vertex)]; }
            void set_lowlink(Vertex vertex, Vertex position) { value_[index(vertex)] = position; }
            void reset_counter(Vertex vertex)
            {
                value_[index(vertex)] = none;
                next_[index(vertex)] = none;
                other_[index(vertex)] = none;
            }

            Vertex next(Vertex vertex) const { return next_[index(vertex)]; }
            void set_next(Vertex vertex, Vertex value) { next_[index(vertex)] = value; }
            Vertex max_parent(Vertex vertex) const { return other_[index(vertex)]; }
            void set_max_parent(Vertex vertex, Vertex value) { other_[index(vertex)] = value; }
            Vertex cmin(Vertex vertex) const { return next_[index(vertex)]; }
            void set_cmin(Vertex vertex, Vertex value) { next_[index(vertex)] = value; }
            Vertex cmax(Vertex vertex) const { return other_[index(vertex)]; }
            void set_cmax(Vertex vertex, Vertex value) { other_[index(vertex)] = value; }

            bool is_source(Vertex vertex) const
            {
                return incoming_.begin(vertex) == incoming_.end(vertex);
            }

            bool is_sink(Vertex vertex) const
            {
                return outgoing_.begin(vertex) == outgoing_.end(vertex);
            }

            Vertex out_neighbor(Vertex, Vertex edge) const { return outgoing_.neighbors[edge]; }
            Vertex in_neighbor(Vertex, Vertex edge) const { return incoming_.neighbors[edge]; }

            void add_bubble(Vertex entrance, Vertex exit)
            {
                if (trees_ != nullptr)
                {
                    this->entrance_[index(entrance)] = 1;
                    this->exit_[index(exit)] = 1;
                }
                if (!include_trivial_)
                {
                    const Vertex begin = outgoing_.begin(entrance);
                    const Vertex end = outgoing_.end(entrance);
                    if (begin != end)
                    {
                        const Vertex only = outgoing_.neighbors[begin];
                        bool one_neighbor = only == exit;
                        for (Vertex edge = begin + 1; one_neighbor && edge < end; ++edge)
                        {
                            one_neighbor = outgoing_.neighbors[edge] == only;
                        }
                        if (one_neighbor)
                            return;
                    }
                }
                bubbles_.emplace_back(entrance, exit);
            }

            void add_order(Vertex start, Vertex end, bool cut)
            {
                if (trees_ != nullptr)
                    orders_.push_back({start, end, cut});
            }

            void build_trees()
            {
                struct Node
                {
                    Vertex entrance = none;
                    Vertex exit = none;
                    std::vector<std::size_t> children;
                };
                std::vector<Node> nodes;
                std::vector<std::size_t> stack;
                std::vector<std::size_t> roots;
                nodes.reserve(bubbles_.size());
                stack.reserve(bubbles_.size());

                for (const Order &order : orders_)
                {
                    Vertex vertex = order.start;
                    bool first = order.cut;
                    while (true)
                    {
                        if (entrance_[index(vertex)] != 0 && !(vertex == order.end && first))
                        {
                            if (stack.empty())
                            {
                                throw std::runtime_error(
                                    "wide CLSD tree has an unmatched entrance");
                            }
                            nodes[stack.back()].entrance = vertex;
                            if (stack.size() == 1)
                                roots.push_back(stack.back());
                            stack.pop_back();
                        }
                        if (exit_[index(vertex)] != 0 && !(vertex == order.end && !first))
                        {
                            const std::size_t child = nodes.size();
                            nodes.push_back({none, vertex, {}});
                            if (!stack.empty())
                                nodes[stack.back()].children.push_back(child);
                            stack.push_back(child);
                        }
                        if (vertex == order.end)
                        {
                            if (first)
                                first = false;
                            else
                                break;
                        }
                        vertex = next(vertex);
                    }
                }

                struct CopyFrame
                {
                    std::size_t node, child;
                    Tree *output;
                };
                trees_->reserve(roots.size());
                std::vector<CopyFrame> copy;
                copy.reserve(nodes.size());
                for (const std::size_t root : roots)
                {
                    trees_->emplace_back(nodes[root].entrance, nodes[root].exit);
                    trees_->back().children.reserve(nodes[root].children.size());
                    copy.push_back({root, 0, &trees_->back()});
                    while (!copy.empty())
                    {
                        CopyFrame &frame = copy.back();
                        if (frame.child == nodes[frame.node].children.size())
                        {
                            copy.pop_back();
                            continue;
                        }
                        const std::size_t child = nodes[frame.node].children[frame.child++];
                        frame.output->children.emplace_back(nodes[child].entrance,
                                                            nodes[child].exit);
                        Tree *output = &frame.output->children.back();
                        output->children.reserve(nodes[child].children.size());
                        copy.push_back({child, 0, output});
                    }
                }
            }

            void create_postorder(Vertex current, Vertex &start)
            {
                std::vector<Frame> stack;
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});
                set_state(current, detect_state);
                bool first = true;
                Vertex last = none;

                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (frame.child != frame.end)
                    {
                        const Vertex child = out_neighbor(frame.vertex, frame.child++);
                        if (state(child) < detect_state)
                        {
                            set_state(child, detect_state);
                            stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                        }
                        continue;
                    }

                    const Vertex vertex = frame.vertex;
                    if (first)
                    {
                        first = false;
                        set_postorder(vertex, 0);
                        start = vertex;
                    }
                    else
                    {
                        set_postorder(vertex,
                                      checked_add(postorder(last), 1,
                                                  "wide CLSD postorder overflows uint64_t"));
                        set_next(last, vertex);
                    }
                    last = vertex;
                    stack.pop_back();
                }
            }

            void create_postorder(Vertex current, Vertex &start, Vertex &alternate_position)
            {
                std::vector<Frame> stack;
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});
                set_state(current, detect_state);
                bool first = true;
                bool first_alternate = true;
                Vertex last = none;

                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (frame.child != frame.end)
                    {
                        const Vertex child = out_neighbor(frame.vertex, frame.child);
                        if (state(child) < detect_state)
                        {
                            ++frame.child;
                            set_state(child, detect_state);
                            stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                            continue;
                        }
                        if (child == current && first_alternate)
                        {
                            first_alternate = false;
                            if (first)
                            {
                                first = false;
                                set_postorder(current, 0);
                                alternate_position = 0;
                                start = current;
                            }
                            else
                            {
                                const Vertex position = checked_add(
                                    postorder(last), 1, "wide CLSD postorder overflows uint64_t");
                                set_postorder(current, position);
                                alternate_position = position;
                                set_next(last, current);
                            }
                            last = current;
                        }
                        ++frame.child;
                        continue;
                    }

                    const Vertex vertex = frame.vertex;
                    if (first)
                    {
                        first = false;
                        set_postorder(vertex, 0);
                        start = vertex;
                    }
                    else
                    {
                        set_postorder(vertex,
                                      checked_add(postorder(last), 1,
                                                  "wide CLSD postorder overflows uint64_t"));
                        set_next(last, vertex);
                    }
                    last = vertex;
                    stack.pop_back();
                }
            }

            Vertex out_child(Vertex current, bool &discard) const
            {
                if (discard || is_sink(current))
                {
                    discard = true;
                    return none;
                }
                Vertex minimum = none;
                for (Vertex edge = outgoing_.begin(current); edge < outgoing_.end(current); ++edge)
                {
                    const Vertex child = out_neighbor(current, edge);
                    if (state(child) != detect_state || postorder(child) >= postorder(current))
                    {
                        discard = true;
                        return none;
                    }
                    if (minimum == none || postorder(child) < postorder(minimum))
                        minimum = child;
                }
                return minimum;
            }

            Vertex out_parent(Vertex current, bool &discard) const
            {
                if (is_source(current))
                {
                    discard = true;
                    return none;
                }
                Vertex maximum = none;
                for (Vertex edge = incoming_.begin(current); edge < incoming_.end(current); ++edge)
                {
                    const Vertex parent = in_neighbor(current, edge);
                    if (state(parent) != detect_state || postorder(parent) <= postorder(current))
                    {
                        discard = true;
                        return none;
                    }
                    if (maximum == none || postorder(parent) > postorder(maximum))
                        maximum = parent;
                }
                return maximum;
            }

            void detect(Vertex start, Vertex end)
            {
                std::vector<Vertex> exits;
                Vertex last = none;
                bool discard = false;

                while (true)
                {
                    const Vertex child = out_child(start, discard);
                    if (discard)
                    {
                        exits.clear();
                        discard = false;
                    }
                    else
                    {
                        if (last != none && postorder(child) == postorder(last))
                        {
                            exits.push_back(last);
                        }
                        else
                        {
                            while (!exits.empty() && postorder(exits.back()) > postorder(child))
                            {
                                const Vertex maximum = max_parent(exits.back());
                                exits.pop_back();
                                if (!exits.empty() &&
                                    postorder(max_parent(exits.back())) < postorder(maximum))
                                {
                                    set_max_parent(exits.back(), maximum);
                                }
                            }
                        }
                        if (!exits.empty() && max_parent(exits.back()) == start)
                        {
                            bool weak = false;
                            for (Vertex edge = outgoing_.begin(exits.back());
                                 edge < outgoing_.end(exits.back()); ++edge)
                            {
                                if (out_neighbor(exits.back(), edge) == start)
                                {
                                    weak = true;
                                    break;
                                }
                            }
                            if (!weak || include_weak_)
                                add_bubble(start, exits.back());
                            exits.pop_back();
                        }
                    }

                    const Vertex parent = out_parent(start, discard);
                    if (!discard)
                    {
                        set_max_parent(start, parent);
                        if (!exits.empty() &&
                            postorder(max_parent(exits.back())) < postorder(parent))
                        {
                            set_max_parent(exits.back(), parent);
                        }
                    }
                    if (start == end)
                        break;
                    last = start;
                    start = next(start);
                }
            }

            Vertex first_position(Vertex current, Vertex end, Vertex alternate_position) const
            {
                return current == end ? alternate_position : postorder(current);
            }

            Vertex out_child(Vertex current, bool &discard, Vertex end, bool first,
                             Vertex alternate_position) const
            {
                if (discard || is_sink(current))
                {
                    discard = true;
                    return none;
                }
                const Vertex current_position =
                    first ? first_position(current, end, alternate_position) : postorder(current);
                Vertex minimum = none;
                for (Vertex edge = outgoing_.begin(current); edge < outgoing_.end(current); ++edge)
                {
                    const Vertex child = out_neighbor(current, edge);
                    const Vertex child_position = first_position(child, end, alternate_position);
                    if (state(child) != detect_state || child_position >= current_position)
                    {
                        discard = true;
                        return none;
                    }
                    if (minimum == none ||
                        child_position < first_position(minimum, end, alternate_position))
                    {
                        minimum = child;
                    }
                }
                return minimum;
            }

            Vertex out_parent(Vertex current, bool &discard, Vertex end, bool first,
                              Vertex alternate_position) const
            {
                const Vertex current_position =
                    first ? first_position(current, end, alternate_position) : postorder(current);
                Vertex maximum = none;
                for (Vertex edge = incoming_.begin(current); edge < incoming_.end(current); ++edge)
                {
                    const Vertex parent = in_neighbor(current, edge);
                    if (state(parent) != detect_state || postorder(parent) <= current_position)
                    {
                        discard = true;
                        return none;
                    }
                    if (maximum == none || postorder(parent) > postorder(maximum))
                        maximum = parent;
                }
                return maximum;
            }

            void detect(Vertex start, Vertex end, Vertex alternate_position)
            {
                std::vector<Vertex> exits;
                bool first = true;
                Vertex last = none;
                bool discard = false;

                while (true)
                {
                    const Vertex child = out_child(start, discard, end, first, alternate_position);
                    if (discard)
                    {
                        exits.clear();
                        discard = false;
                    }
                    else
                    {
                        if (last != none && first_position(child, end, alternate_position) ==
                                                first_position(last, end, alternate_position))
                        {
                            exits.push_back(last);
                        }
                        else
                        {
                            while (!exits.empty() &&
                                   first_position(exits.back(), end, alternate_position) >
                                       first_position(child, end, alternate_position))
                            {
                                const Vertex maximum = max_parent(exits.back());
                                exits.pop_back();
                                // Parents use the position of the cut vertex's entrance side
                                // The other side can miss an outside parent and report a false superbubble
                                if (!exits.empty() &&
                                    postorder(max_parent(exits.back())) < postorder(maximum))
                                {
                                    set_max_parent(exits.back(), maximum);
                                }
                            }
                        }
                        if (!exits.empty() && max_parent(exits.back()) == start)
                        {
                            if (start != exits.back())
                            {
                                bool weak = false;
                                for (Vertex edge = outgoing_.begin(exits.back());
                                     edge < outgoing_.end(exits.back()); ++edge)
                                {
                                    if (out_neighbor(exits.back(), edge) == start)
                                    {
                                        weak = true;
                                        break;
                                    }
                                }
                                if (!weak || include_weak_)
                                    add_bubble(start, exits.back());
                            }
                            exits.pop_back();
                        }
                    }

                    const Vertex parent =
                        out_parent(start, discard, end, first, alternate_position);
                    if (!discard)
                    {
                        set_max_parent(start, parent);
                        if (!exits.empty() &&
                            postorder(max_parent(exits.back())) < postorder(parent))
                        {
                            set_max_parent(exits.back(), parent);
                        }
                    }
                    if (start == end)
                    {
                        if (first)
                            first = false;
                        else
                            break;
                    }
                    last = start;
                    start = next(start);
                }
            }

            void finish(Vertex start, Vertex end, bool first)
            {
                while (true)
                {
                    set_state(start, finished);
                    if (start == end)
                    {
                        if (first)
                            first = false;
                        else
                            break;
                    }
                    start = next(start);
                }
            }

            Vertex cycle_distance(Vertex first, Vertex second, Vertex size) const
            {
                if (cycle_position(first) < cycle_position(second))
                {
                    return cycle_position(second) - cycle_position(first);
                }
                return (size - cycle_position(first)) + cycle_position(second);
            }

            std::vector<Vertex> get_cycle(Vertex start, Vertex end)
            {
                std::vector<Vertex> vertices;
                vertices.push_back(start);
                while (start != end)
                {
                    start = next(start);
                    vertices.push_back(start);
                }
                Vertex position = 0;
                for (auto it = vertices.rbegin(); it != vertices.rend(); ++it)
                {
                    set_state(*it, cycle);
                    set_cycle_position(*it, position++);
                }
                return vertices;
            }

            bool calc_cover_cut(const std::vector<Vertex> &vertices, Vertex &cover_vertex) const
            {
                Vertex maximum = 0;
                std::size_t best = 0;
                for (std::size_t i = 0; i < vertices.size(); ++i)
                {
                    const Vertex distance = cycle_distance(vertices[i], cmax(vertices[i]),
                                                           static_cast<Vertex>(vertices.size()));
                    if (distance > maximum)
                    {
                        maximum = distance;
                        best = i;
                    }
                }
                const Vertex start = vertices[best];
                std::size_t i = best == 0 ? vertices.size() - 1 : best - 1;
                while (true)
                {
                    const Vertex vertex = vertices[i];
                    if (cycle_distance(start, vertex, static_cast<Vertex>(vertices.size())) ==
                        maximum)
                    {
                        cover_vertex = vertex;
                        return false;
                    }
                    if (cycle_distance(start, vertex, static_cast<Vertex>(vertices.size())) >
                        cycle_distance(start, cmax(vertex), static_cast<Vertex>(vertices.size())))
                    {
                        cover_vertex = cmax(start);
                        return true;
                    }
                    const Vertex distance =
                        cycle_distance(start, cmax(vertex), static_cast<Vertex>(vertices.size()));
                    if (distance > maximum)
                        maximum = distance;
                    i = i == 0 ? vertices.size() - 1 : i - 1;
                }
            }

            void finish_subtree(Vertex current)
            {
                std::vector<Frame> stack;
                const Vertex root = current;
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});
                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (frame.child == frame.end)
                    {
                        stack.pop_back();
                        continue;
                    }
                    const Vertex child = out_neighbor(frame.vertex, frame.child++);
                    if (state(child) == path)
                    {
                        set_state(child, path_finished);
                        set_cmax(child, cmax(root));
                        set_cmin(child, cmin(root));
                        stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                    }
                }
            }

            bool path_search(const std::vector<Vertex> &vertices, Vertex &cover_vertex)
            {
                std::vector<Frame> stack;
                const Vertex size = static_cast<Vertex>(vertices.size());
                for (const Vertex cycle_vertex : vertices)
                {
                    Vertex input_position = 0;
                    stack.push_back({cycle_vertex, outgoing_.begin(cycle_vertex),
                                     outgoing_.end(cycle_vertex), input_position++});
                    set_cmax(cycle_vertex, none);

                    while (!stack.empty())
                    {
                        Frame &frame = stack.back();
                        const Vertex vertex = frame.vertex;
                        if (frame.child != frame.end)
                        {
                            const Vertex successor = out_neighbor(vertex, frame.child);
                            if (state(successor) == cycle)
                            {
                                if (cmax(vertex) == none ||
                                    cycle_distance(cycle_vertex, successor, size) >
                                        cycle_distance(cycle_vertex, cmax(vertex), size))
                                {
                                    set_cmax(vertex, successor);
                                }
                                if (state(vertex) != cycle &&
                                    (cmin(vertex) == none ||
                                     cycle_distance(cycle_vertex, successor, size) <
                                         cycle_distance(cycle_vertex, cmin(vertex), size)))
                                {
                                    set_cmin(vertex, successor);
                                }
                                ++frame.child;
                            }
                            else if (state(successor) == path)
                            {
                                if (lowlink(successor) < lowlink(vertex))
                                    set_lowlink(vertex, lowlink(successor));
                                if (cmax(successor) != none)
                                {
                                    if (cmin(vertex) == none ||
                                        cycle_distance(cycle_vertex, cmax(successor), size) >
                                            cycle_distance(cycle_vertex, cmax(vertex), size))
                                    {
                                        set_cmax(vertex, cmax(successor));
                                    }
                                    if (state(vertex) != cycle &&
                                        (cmin(vertex) == none ||
                                         cycle_distance(cycle_vertex, cmin(successor), size) <
                                             cycle_distance(cycle_vertex, cmin(vertex), size)))
                                    {
                                        set_cmin(vertex, cmin(successor));
                                    }
                                }
                                ++frame.child;
                            }
                            else if (state(successor) == path_finished && cmax(successor) != none)
                            {
                                if (cycle_distance(cycle_vertex, cmax(successor), size) <
                                    cycle_distance(cycle_vertex, cmin(successor), size))
                                {
                                    cover_vertex = cmax(successor);
                                    return true;
                                }
                                if (cmin(vertex) == none ||
                                    cycle_distance(cycle_vertex, cmax(successor), size) >
                                        cycle_distance(cycle_vertex, cmax(vertex), size))
                                {
                                    set_cmax(vertex, cmax(successor));
                                }
                                if (state(vertex) != cycle &&
                                    (cmin(vertex) == none ||
                                     cycle_distance(cycle_vertex, cmin(successor), size) <
                                         cycle_distance(cycle_vertex, cmin(vertex), size)))
                                {
                                    set_cmin(vertex, cmin(successor));
                                }
                                ++frame.child;
                            }
                            else if (state(successor) < path)
                            {
                                reset_counter(successor);
                                set_state(successor, path);
                                set_lowlink(successor, input_position);
                                stack.push_back({successor, outgoing_.begin(successor),
                                                 outgoing_.end(successor), input_position++});
                            }
                            else
                            {
                                ++frame.child;
                            }
                            continue;
                        }

                        if (state(vertex) != cycle && lowlink(vertex) == frame.position)
                        {
                            set_state(vertex, path_finished);
                            finish_subtree(vertex);
                        }
                        stack.pop_back();
                    }
                    finish_subtree(cycle_vertex);
                }
                return false;
            }

            void cycle_search(Vertex current)
            {
                std::vector<Frame> stack;
                set_state(current, cycle_search_state);
                stack.push_back({current, outgoing_.begin(current), outgoing_.end(current)});

                while (!stack.empty())
                {
                    Frame &frame = stack.back();
                    if (state(frame.vertex) != cycle_search_state)
                    {
                        stack.pop_back();
                        continue;
                    }
                    if (frame.child == frame.end)
                    {
                        set_state(frame.vertex, cycle_finished);
                        stack.pop_back();
                        continue;
                    }

                    const Vertex child = out_neighbor(frame.vertex, frame.child);
                    if (state(child) == clean)
                    {
                        set_next(child, frame.vertex);
                        set_state(child, cycle_search_state);
                        ++frame.child;
                        stack.push_back({child, outgoing_.begin(child), outgoing_.end(child)});
                    }
                    else if (state(child) == cycle_search_state)
                    {
                        const std::vector<Vertex> vertices = get_cycle(frame.vertex, child);
                        Vertex cover_vertex = none;
                        bool cover = path_search(vertices, cover_vertex);
                        if (!cover)
                            cover = calc_cover_cut(vertices, cover_vertex);

                        Vertex start = none;
                        if (cover)
                        {
                            create_postorder(cover_vertex, start);
                            add_order(start, cover_vertex, false);
                            detect(start, cover_vertex);
                            finish(start, cover_vertex, false);
                        }
                        else
                        {
                            Vertex alternate_position = none;
                            create_postorder(cover_vertex, start, alternate_position);
                            add_order(start, cover_vertex, true);
                            detect(start, cover_vertex, alternate_position);
                            finish(start, cover_vertex, true);
                        }
                        stack.pop_back();
                    }
                    else
                    {
                        ++frame.child;
                    }
                }
            }

            Vertex vertex_count_;
            Csr outgoing_;
            Csr incoming_;
            bool include_weak_;
            bool include_trivial_;
            std::vector<std::uint8_t> state_;
            std::vector<Vertex> value_;
            std::vector<Vertex> next_;
            std::vector<Vertex> other_;
            std::vector<Bubble> bubbles_;
            struct Order
            {
                Vertex start;
                Vertex end;
                bool cut;
            };
            std::vector<Tree> *trees_;
            std::vector<std::uint8_t> entrance_;
            std::vector<std::uint8_t> exit_;
            std::vector<Order> orders_;
        };

    }

    std::vector<Bubble> detect_edges(const EdgeList &edges, EdgeList *owned, Options options,
                                     std::vector<Tree> *trees)
    {
        const Validation validation = check_columns(edges, options.threads);
        if (edges.node_count == 0 || edges.source.empty())
        {
            if (trees != nullptr)
                trees->clear();
            return {};
        }
        Csr outgoing = make_csr(edges, true, validation.source_sorted, options.threads);
        Csr incoming = make_csr(edges, false, validation.target_sorted, options.threads);
        const Vertex node_count = edges.node_count;
        if (owned != nullptr)
            *owned = {};
        return Detector(node_count, std::move(outgoing), std::move(incoming), options, trees).run();
    }

    std::vector<Bubble> detect(const EdgeList &edges, Options options, std::vector<Tree> *trees)
    {
        return detect_edges(edges, nullptr, options, trees);
    }

    std::vector<Bubble> detect(EdgeList &&edges, Options options, std::vector<Tree> *trees)
    {
        return detect_edges(edges, &edges, options, trees);
    }

}

// Finds ultrabubbles in big graphs and puts them in one standard order.
namespace wide_bubbles
{
    namespace
    {

        using Vertex = std::uint64_t;

        std::size_t as_size(Vertex value, const char *message)
        {
            if (value > std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(message);
            }
            return static_cast<std::size_t>(value);
        }

        Vertex checked_add(Vertex left, Vertex right, const char *message)
        {
            if (right > std::numeric_limits<Vertex>::max() - left)
            {
                throw std::overflow_error(message);
            }
            return left + right;
        }

        Vertex checked_multiply(Vertex value, Vertex factor, const char *message)
        {
            if (factor != 0 && value > std::numeric_limits<Vertex>::max() / factor)
            {
                throw std::overflow_error(message);
            }
            return value * factor;
        }

        template <class Function>
        void parallel_ranges(Vertex count, std::size_t requested, const Function &function)
        {
            if (count == 0)
                return;
            if (requested == 0)
                requested = std::thread::hardware_concurrency();
            const std::size_t workers = std::max<std::size_t>(
                1, std::min<std::size_t>(requested == 0 ? 1 : requested,
                                         as_size(count, "wide bubble range is too large")));
            if (workers == 1)
            {
                function(0, count);
                return;
            }

            std::exception_ptr error;
            std::mutex error_mutex;
            util::thread_group pool;
            pool.reserve(workers);
            const Vertex base = count / workers;
            const Vertex extra = count % workers;
            Vertex begin = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const Vertex end = begin + base + (worker < extra ? 1 : 0);
                pool.emplace_back(
                    [&, begin, end]
                    {
                        try
                        {
                            function(begin, end);
                        }
                        catch (...)
                        {
                            std::lock_guard<std::mutex> lock(error_mutex);
                            if (!error)
                                error = std::current_exception();
                        }
                    });
                begin = end;
            }
            for (auto &thread : pool)
                thread.join();
            if (error)
                std::rethrow_exception(error);
        }

        class ComponentEdges
        {
          public:
            ComponentEdges(gfa_wide::Partition &partition, std::size_t component)
                : partition_(partition), range_(partition.components.at(component))
            {
                const std::size_t begin = as_size(range_.edge_begin, "too many component edges");
                const std::size_t count = as_size(range_.edge_count, "too many component edges");
                if (range_.uses_u32_local_ids)
                {
                    if (begin > partition_.local_sources.size() ||
                        count > partition_.local_sources.size() - begin ||
                        partition_.local_targets.size() != partition_.local_sources.size() ||
                        partition_.local_orientations.size() != partition_.local_sources.size())
                    {
                        throw std::runtime_error("invalid local component edge range");
                    }
                }
                else if (begin > partition_.wide_edge_indices.size() ||
                         count > partition_.wide_edge_indices.size() - begin ||
                         partition_.wide_edge_indices.target.size() !=
                             partition_.wide_edge_indices.size() ||
                         partition_.wide_edge_indices.orientation.size() !=
                             partition_.wide_edge_indices.size())
                {
                    throw std::runtime_error("invalid wide component edge range");
                }
            }

            Vertex size() const { return range_.edge_count; }
            Vertex nodes() const { return range_.node_count; }
            bool is_u32() const { return range_.uses_u32_local_ids; }
            bool uses_u64() const
            {
                return !is_u32() && partition_.wide_edge_indices.source.uses_u64();
            }

            Vertex source(Vertex edge) const
            {
                const std::size_t index = absolute(edge);
                return is_u32() ? partition_.local_sources[index]
                                : partition_.wide_edge_indices.source[index];
            }

            Vertex target(Vertex edge) const
            {
                const std::size_t index = absolute(edge);
                return is_u32() ? partition_.local_targets[index]
                                : partition_.wide_edge_indices.target[index];
            }

            std::uint8_t orientation(Vertex edge) const
            {
                const std::size_t index = absolute(edge);
                return is_u32() ? partition_.local_orientations[index]
                                : partition_.wide_edge_indices.orientation[index];
            }

            const std::uint32_t *u32_sources() const
            {
                return partition_.local_sources.data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint32_t *u32_targets() const
            {
                return partition_.local_targets.data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint32_t *source_low() const
            {
                return partition_.wide_edge_indices.source.low_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint8_t *source_high() const
            {
                return partition_.wide_edge_indices.source.high_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint32_t *target_low() const
            {
                return partition_.wide_edge_indices.target.low_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint8_t *target_high() const
            {
                return partition_.wide_edge_indices.target.high_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint64_t *u64_sources() const
            {
                return partition_.wide_edge_indices.source.u64_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            const std::uint64_t *u64_targets() const
            {
                return partition_.wide_edge_indices.target.u64_data() +
                       as_size(range_.edge_begin, "too many edges");
            }

            void release_if_owned()
            {
                if (range_.edge_begin != 0)
                    return;
                if (is_u32() && range_.edge_count == partition_.local_sources.size())
                {
                    std::vector<std::uint32_t>().swap(partition_.local_sources);
                    std::vector<std::uint32_t>().swap(partition_.local_targets);
                    std::vector<std::uint8_t>().swap(partition_.local_orientations);
                }
                else if (!is_u32() && range_.edge_count == partition_.wide_edge_indices.size())
                {
                    partition_.wide_edge_indices.clear();
                }
            }

          private:
            std::size_t absolute(Vertex edge) const
            {
                if (edge >= range_.edge_count)
                    throw std::runtime_error("component edge is out of range");
                return as_size(range_.edge_begin + edge, "too many component edges");
            }

            gfa_wide::Partition &partition_;
            const gfa_wide::ComponentRange &range_;
        };

        std::uint8_t source_sign(std::uint8_t orientation)
        {
            return static_cast<std::uint8_t>(orientation & 1u);
        }

        std::uint8_t target_sign(std::uint8_t orientation)
        {
            return static_cast<std::uint8_t>((orientation & 2u) == 0 ? 1u : 0u);
        }

        template <class Mapper>
        void map_clsd_trees(const std::vector<wide_clsd::Tree> &source, std::vector<Tree> &target,
                            Mapper mapper)
        {
            struct Frame
            {
                const wide_clsd::Tree *source;
                Tree *parent;
            };
            target.clear();
            target.reserve(source.size());
            std::vector<Frame> stack;
            stack.reserve(source.size());
            for (auto root = source.rbegin(); root != source.rend(); ++root)
            {
                stack.push_back({&*root, nullptr});
            }
            while (!stack.empty())
            {
                const Frame frame = stack.back();
                stack.pop_back();
                Tree *parent = frame.parent;
                auto endpoints = mapper(*frame.source);
                if (endpoints)
                {
                    if (parent == nullptr)
                    {
                        target.emplace_back(endpoints->first, endpoints->second);
                        parent = &target.back();
                    }
                    else
                    {
                        parent->children.emplace_back(endpoints->first, endpoints->second);
                        parent = &parent->children.back();
                    }
                    parent->children.reserve(frame.source->children.size());
                }
                for (auto child = frame.source->children.rbegin();
                     child != frame.source->children.rend(); ++child)
                {
                    stack.push_back({&*child, parent});
                }
            }
        }

        template <bool release_input>
        std::vector<Bubble> oriented_double(ComponentEdges &input, bool directed, bool weak,
                                            bool include_trivial, std::size_t threads,
                                            std::vector<Tree> *trees)
        {
            const Vertex raw_nodes = input.nodes();
            const Vertex node_count = checked_multiply(raw_nodes, 2, "too many oriented nodes");
            const Vertex copies = directed ? 1 : 2;
            const Vertex edge_count =
                checked_multiply(input.size(), copies, "too many oriented edges");

            wide_clsd::EdgeList edges;
            edges.node_count = node_count;
            edges.source.resize(edge_count, node_count == 0 ? 0 : node_count - 1);
            edges.target.resize(edge_count, node_count == 0 ? 0 : node_count - 1);
            parallel_ranges(input.size(), threads,
                            [&](Vertex begin, Vertex end)
                            {
                                for (Vertex edge = begin; edge < end; ++edge)
                                {
                                    const Vertex source = input.source(edge);
                                    const Vertex target = input.target(edge);
                                    if (source >= raw_nodes || target >= raw_nodes)
                                    {
                                        throw std::runtime_error(
                                            "component edge endpoint is out of range");
                                    }
                                    const std::uint8_t orientation = input.orientation(edge);
                                    const Vertex from = source * 2 + ((orientation & 1u) != 0);
                                    const Vertex to = target * 2 + ((orientation & 2u) != 0);
                                    const Vertex output = edge * copies;
                                    edges.source.set(output, from);
                                    edges.target.set(output, to);
                                    if (!directed)
                                    {
                                        edges.source.set(output + 1, to ^ 1u);
                                        edges.target.set(output + 1, from ^ 1u);
                                    }
                                }
                            });
            if constexpr (release_input)
                input.release_if_owned();

            std::vector<wide_clsd::Tree> clsd_trees;
            auto result = wide_clsd::detect(std::move(edges),
                                            wide_clsd::Options{weak, include_trivial, threads},
                                            trees == nullptr ? nullptr : &clsd_trees);
            std::vector<Bubble> bubbles;
            bubbles.reserve(result.size());
            for (const auto &pair : result)
            {
                if (pair.first >= node_count || pair.second >= node_count)
                    continue;
                bubbles.push_back({{pair.first >> 1u, (pair.first & 1u) == 0},
                                   {pair.second >> 1u, (pair.second & 1u) == 0}});
            }
            if (trees != nullptr)
            {
                map_clsd_trees(clsd_trees, *trees,
                               [](const wide_clsd::Tree &source)
                               {
                                   return std::make_optional(std::make_pair(
                                       Endpoint{source.entrance >> 1u, (source.entrance & 1u) == 0},
                                       Endpoint{source.exit >> 1u, (source.exit & 1u) == 0}));
                               });
            }
            return bubbles;
        }

        std::vector<Bubble> oriented_graph(ComponentEdges &input, bool include_trivial,
                                           std::size_t threads, std::vector<Tree> *trees)
        {
            const Vertex node_count = input.nodes();
            wide_clsd::EdgeList edges;
            edges.node_count = node_count;
            edges.source.resize(input.size(), node_count == 0 ? 0 : node_count - 1);
            edges.target.resize(input.size(), node_count == 0 ? 0 : node_count - 1);
            parallel_ranges(
                input.size(), threads,
                [&](Vertex begin, Vertex end)
                {
                    for (Vertex edge = begin; edge < end; ++edge)
                    {
                        const Vertex source = input.source(edge);
                        const Vertex target = input.target(edge);
                        if (source >= node_count || target >= node_count)
                        {
                            throw std::runtime_error("component edge endpoint is out of range");
                        }
                        if (input.orientation(edge) != 0)
                        {
                            throw std::runtime_error("oriented graph edge has an orientation");
                        }
                        edges.source.set(edge, source);
                        edges.target.set(edge, target);
                    }
                });
            input.release_if_owned();
            std::vector<wide_clsd::Tree> clsd_trees;
            auto result = wide_clsd::detect(std::move(edges),
                                            wide_clsd::Options{false, include_trivial, threads},
                                            trees == nullptr ? nullptr : &clsd_trees);
            std::vector<Bubble> bubbles;
            bubbles.reserve(result.size());
            for (const auto &pair : result)
            {
                if (pair.first < node_count && pair.second < node_count)
                {
                    bubbles.push_back({{pair.first, true}, {pair.second, true}});
                }
            }
            if (trees != nullptr)
            {
                map_clsd_trees(clsd_trees, *trees,
                               [](const wide_clsd::Tree &source)
                               {
                                   return std::make_optional(
                                       std::make_pair(Endpoint{source.entrance, true},
                                                      Endpoint{source.exit, true}));
                               });
            }
            return bubbles;
        }

        struct RawCsr
        {
            std::vector<Vertex> offsets;
            wide_clsd::IdColumn neighbors;
            std::vector<std::uint8_t> signs;
            std::vector<std::uint8_t> endpoint_masks;

            Vertex begin(Vertex node) const
            {
                return offsets[as_size(node, "node is out of range")];
            }
            Vertex end(Vertex node) const
            {
                return offsets[as_size(node + 1, "node is out of range")];
            }

            void clear()
            {
                std::vector<Vertex>().swap(offsets);
                neighbors = {};
                std::vector<std::uint8_t>().swap(signs);
                std::vector<std::uint8_t>().swap(endpoint_masks);
            }
        };

        void parallel_prefix(std::vector<Vertex> &offsets, std::size_t requested)
        {
            const Vertex nodes = offsets.empty() ? 0 : offsets.size() - 1;
            if (nodes == 0)
                return;
            if (requested == 0)
                requested = std::thread::hardware_concurrency();
            const std::size_t workers = std::max<std::size_t>(
                1, std::min<std::size_t>(requested == 0 ? 1 : requested,
                                         as_size(nodes, "too many CSR nodes")));
            std::vector<Vertex> totals(workers, 0);
            parallel_ranges(workers, workers,
                            [&](Vertex first, Vertex last)
                            {
                                for (Vertex worker = first; worker < last; ++worker)
                                {
                                    const Vertex begin = nodes * worker / workers;
                                    const Vertex end = nodes * (worker + 1) / workers;
                                    Vertex sum = 0;
                                    for (Vertex node = begin; node < end; ++node)
                                    {
                                        sum = checked_add(
                                            sum, offsets[as_size(node + 1, "too many CSR nodes")],
                                            "CSR degree sum overflow");
                                        offsets[as_size(node + 1, "too many CSR nodes")] = sum;
                                    }
                                    totals[as_size(worker, "too many CSR workers")] = sum;
                                }
                            });
            Vertex base = 0;
            for (std::size_t worker = 0; worker < workers; ++worker)
            {
                const Vertex total = totals[worker];
                totals[worker] = base;
                base = checked_add(base, total, "CSR degree sum overflow");
            }
            parallel_ranges(workers, workers,
                            [&](Vertex first, Vertex last)
                            {
                                for (Vertex worker = first; worker < last; ++worker)
                                {
                                    const Vertex begin = nodes * worker / workers;
                                    const Vertex end = nodes * (worker + 1) / workers;
                                    const Vertex add =
                                        totals[as_size(worker, "too many CSR workers")];
                                    for (Vertex node = begin; node < end; ++node)
                                    {
                                        offsets[as_size(node + 1, "too many CSR nodes")] += add;
                                    }
                                }
                            });
        }

        RawCsr build_raw_csr(const ComponentEdges &input, std::size_t threads)
        {
            const Vertex nodes = input.nodes();
            const Vertex entries = checked_multiply(input.size(), 2, "too many adjacency entries");
            RawCsr graph;
            graph.offsets.assign(
                as_size(checked_add(nodes, 1, "too many CSR nodes"), "too many CSR nodes"), 0);
            graph.endpoint_masks.assign(as_size(nodes, "too many CSR nodes"), 0);

            parallel_ranges(
                input.size(), threads,
                [&](Vertex begin, Vertex end)
                {
                    for (Vertex edge = begin; edge < end; ++edge)
                    {
                        const Vertex source = input.source(edge);
                        const Vertex target = input.target(edge);
                        if (source >= nodes || target >= nodes)
                        {
                            throw std::runtime_error("component edge endpoint is out of range");
                        }
                        const std::uint8_t orientation = input.orientation(edge);
                        __atomic_fetch_add(
                            &graph.offsets[as_size(source + 1, "node is out of range")], Vertex{1},
                            __ATOMIC_RELAXED);
                        __atomic_fetch_add(
                            &graph.offsets[as_size(target + 1, "node is out of range")], Vertex{1},
                            __ATOMIC_RELAXED);
                        __atomic_fetch_or(
                            &graph.endpoint_masks[as_size(source, "node is out of range")],
                            static_cast<std::uint8_t>(1u << source_sign(orientation)),
                            __ATOMIC_RELAXED);
                        __atomic_fetch_or(
                            &graph.endpoint_masks[as_size(target, "node is out of range")],
                            static_cast<std::uint8_t>(1u << target_sign(orientation)),
                            __ATOMIC_RELAXED);
                    }
                });
            parallel_prefix(graph.offsets, threads);
            graph.neighbors.resize(entries, nodes == 0 ? 0 : nodes - 1);
            graph.signs.resize(as_size(entries, "too many adjacency entries"));
            parallel_ranges(input.size(), threads,
                            [&](Vertex begin, Vertex end)
                            {
                                for (Vertex edge = begin; edge < end; ++edge)
                                {
                                    const Vertex source = input.source(edge);
                                    const Vertex target = input.target(edge);
                                    const std::uint8_t orientation = input.orientation(edge);
                                    const std::uint8_t at_source = source_sign(orientation);
                                    const std::uint8_t at_target = target_sign(orientation);
                                    const Vertex source_pos = __atomic_sub_fetch(
                                        &graph.offsets[as_size(source + 1, "node is out of range")],
                                        Vertex{1}, __ATOMIC_RELAXED);
                                    const Vertex target_pos = __atomic_sub_fetch(
                                        &graph.offsets[as_size(target + 1, "node is out of range")],
                                        Vertex{1}, __ATOMIC_RELAXED);
                                    graph.neighbors.set(source_pos, target);
                                    graph.neighbors.set(target_pos, source);
                                    graph.signs[as_size(source_pos, "too many adjacency entries")] =
                                        static_cast<std::uint8_t>(at_source | (at_target << 1u));
                                    graph.signs[as_size(target_pos, "too many adjacency entries")] =
                                        static_cast<std::uint8_t>(at_target | (at_source << 1u));
                                }
                            });
            for (Vertex node = 0; node < nodes; ++node)
            {
                graph.offsets[as_size(node, "too many CSR nodes")] =
                    graph.offsets[as_size(node + 1, "too many CSR nodes")];
            }
            graph.offsets.back() = entries;
            return graph;
        }

        void sort_raw_csr(RawCsr &graph, std::size_t threads)
        {
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            struct Adjacency
            {
                Vertex neighbor;
                std::uint8_t signs;
            };
            parallel_ranges(
                nodes, threads,
                [&](Vertex first, Vertex last)
                {
                    std::vector<Adjacency> values;
                    for (Vertex node = first; node < last; ++node)
                    {
                        const Vertex begin = graph.begin(node);
                        const Vertex end = graph.end(node);
                        values.clear();
                        values.reserve(as_size(end - begin, "too many adjacency entries"));
                        for (Vertex edge = begin; edge < end; ++edge)
                        {
                            values.push_back(
                                {graph.neighbors[edge],
                                 graph.signs[as_size(edge, "adjacency is out of range")]});
                        }
                        std::sort(values.begin(), values.end(),
                                  [node](const Adjacency &left, const Adjacency &right)
                                  {
                                      if (left.neighbor != right.neighbor)
                                          return left.neighbor < right.neighbor;
                                      const auto signs = [node](const Adjacency &value)
                                      {
                                          const std::uint8_t here = value.signs & 1u;
                                          const std::uint8_t there = (value.signs >> 1u) & 1u;
                                          return value.neighbor < node ? std::pair{there, here}
                                                                       : std::pair{here, there};
                                      };
                                      return signs(left) < signs(right);
                                  });
                        for (Vertex edge = begin; edge < end; ++edge)
                        {
                            const auto &value =
                                values[as_size(edge - begin, "adjacency is out of range")];
                            graph.neighbors.set(edge, value.neighbor);
                            graph.signs[as_size(edge, "adjacency is out of range")] = value.signs;
                        }
                    }
                });
        }

        template <class Function>
        void for_each_canonical_edge(const RawCsr &graph, const Function &function)
        {
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            for (Vertex node = 0; node < nodes; ++node)
            {
                bool has_previous = false;
                Vertex previous_neighbor = 0;
                std::uint8_t previous_signs = 0;
                for (Vertex edge = graph.begin(node); edge < graph.end(node); ++edge)
                {
                    const Vertex neighbor = graph.neighbors[edge];
                    if (node >= neighbor)
                        continue;
                    const std::uint8_t signs =
                        graph.signs[as_size(edge, "adjacency is out of range")];
                    if (has_previous && neighbor == previous_neighbor && signs == previous_signs)
                        continue;
                    has_previous = true;
                    previous_neighbor = neighbor;
                    previous_signs = signs;
                    function(node, neighbor, signs);
                }
            }
        }

        struct CanonicalTopology
        {
            gfa_wide::PackedEdgeIndices source;
            gfa_wide::PackedEdgeIndices target;
            std::vector<std::uint8_t> signs;

            Vertex size() const { return source.size(); }
        };

        CanonicalTopology canonical_topology(const RawCsr &graph)
        {
            Vertex count = 0;
            for_each_canonical_edge(graph, [&](Vertex, Vertex, std::uint8_t)
                                    { count = checked_add(count, 1, "too many canonical edges"); });
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            const Vertex max_node = nodes == 0 ? 0 : nodes - 1;
            CanonicalTopology topology;
            topology.source.resize(as_size(count, "too many canonical edges"), max_node);
            topology.target.resize(as_size(count, "too many canonical edges"), max_node);
            topology.signs.resize(as_size(count, "too many canonical edges"));
            Vertex output = 0;
            for_each_canonical_edge(graph,
                                    [&](Vertex source, Vertex target, std::uint8_t signs)
                                    {
                                        const std::size_t index =
                                            as_size(output++, "too many canonical edges");
                                        topology.source[index] = source;
                                        topology.target[index] = target;
                                        topology.signs[index] = signs;
                                    });
            return topology;
        }

        bool cut_start_from_topology(const CanonicalTopology &input, Vertex cut,
                                     const spqr_index::WideBlocks &blocks)
        {
            std::size_t plus = 0;
            std::size_t minus = 0;
            for (std::size_t block = 0; block + 1 < blocks.edge_offsets.size(); ++block)
            {
                bool saw_plus = false;
                bool saw_minus = false;
                for (Vertex position = blocks.edge_offsets[block];
                     position < blocks.edge_offsets[block + 1] && !(saw_plus && saw_minus);
                     ++position)
                {
                    const Vertex edge = blocks.edges[as_size(position, "too many block edges")];
                    const std::size_t index = as_size(edge, "canonical edge is out of range");
                    if (input.source[index] == cut)
                    {
                        ((input.signs[index] & 1u) == 0 ? saw_plus : saw_minus) = true;
                    }
                    if (input.target[index] == cut)
                    {
                        (((input.signs[index] >> 1u) & 1u) == 0 ? saw_plus : saw_minus) = true;
                    }
                }
                plus += saw_plus;
                minus += saw_minus;
            }
            return !(plus == 1 && minus > 1);
        }

        bool cut_start_from_blocks(const ComponentEdges &input, Vertex cut,
                                   const spqr_index::WideBlocks &blocks)
        {
            std::size_t plus = 0;
            std::size_t minus = 0;
            for (std::size_t block = 0; block + 1 < blocks.edge_offsets.size(); ++block)
            {
                bool saw_plus = false;
                bool saw_minus = false;
                for (Vertex position = blocks.edge_offsets[block];
                     position < blocks.edge_offsets[block + 1] && !(saw_plus && saw_minus);
                     ++position)
                {
                    const Vertex edge = blocks.edges[as_size(position, "too many block edges")];
                    const std::uint8_t orientation = input.orientation(edge);
                    if (input.source(edge) == cut)
                    {
                        (source_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                    if (input.target(edge) == cut)
                    {
                        (target_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                }
                plus += saw_plus;
                minus += saw_minus;
            }
            return !(plus == 1 && minus > 1);
        }

        bool cut_start_u32(const ComponentEdges &input, Vertex cut, const SpqrBCTreeFFI *blocks)
        {
            std::size_t plus = 0;
            std::size_t minus = 0;
            const std::uint32_t block_count = spqr_bc_num_blocks(blocks);
            for (std::uint32_t block = 0; block < block_count; ++block)
            {
                std::uint32_t count = 0;
                const std::uint32_t *edges = spqr_bc_block_edges(blocks, block, &count);
                bool saw_plus = false;
                bool saw_minus = false;
                for (std::uint32_t i = 0; i < count && !(saw_plus && saw_minus); ++i)
                {
                    const Vertex edge = edges[i];
                    const std::uint8_t orientation = input.orientation(edge);
                    if (input.source(edge) == cut)
                    {
                        (source_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                    if (input.target(edge) == cut)
                    {
                        (target_sign(orientation) == 0 ? saw_plus : saw_minus) = true;
                    }
                }
                plus += saw_plus;
                minus += saw_minus;
            }
            return !(plus == 1 && minus > 1);
        }

        std::vector<Vertex> component_order(const RawCsr &graph)
        {
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            std::vector<Vertex> order;
            order.reserve(as_size(nodes, "too many ultrabubble nodes"));
            std::vector<std::uint8_t> seen(as_size(nodes, "too many ultrabubble nodes"), 0);
            std::vector<Vertex> stack;
            stack.reserve(1024);
            for (Vertex start = 0; start < nodes; ++start)
            {
                if (seen[as_size(start, "node is out of range")])
                    continue;
                seen[as_size(start, "node is out of range")] = 1;
                stack.push_back(start);
                while (!stack.empty())
                {
                    const Vertex node = stack.back();
                    stack.pop_back();
                    order.push_back(node);
                    for (Vertex edge = graph.begin(node); edge < graph.end(node); ++edge)
                    {
                        const Vertex neighbor = graph.neighbors[edge];
                        auto &visited = seen[as_size(neighbor, "node is out of range")];
                        if (!visited)
                        {
                            visited = 1;
                            stack.push_back(neighbor);
                        }
                    }
                }
            }
            return order;
        }

        std::pair<Vertex, bool> canonical_orientation_start(const RawCsr &graph,
                                                            const std::vector<Vertex> &order,
                                                            const std::vector<Vertex> &rank)
        {
            Vertex first_tip = std::numeric_limits<Vertex>::max();
            for (const Vertex node : order)
            {
                if (graph.endpoint_masks[as_size(node, "node is out of range")] != 3u)
                {
                    first_tip = node;
                    break;
                }
            }
            if (!order.empty() && first_tip == order.front())
                return {first_tip, true};

            CanonicalTopology topology = canonical_topology(graph);
            const Vertex nodes = graph.offsets.empty() ? 0 : graph.offsets.size() - 1;
            spqr_index::WideBlocks blocks =
                topology.source.uses_u64()
                    ? spqr_index::build_wide_blocks(nodes, topology.source.u64_data(),
                                                    topology.target.u64_data(), topology.size())
                    : spqr_index::build_wide_blocks(
                          nodes, topology.source.low_data(), topology.source.high_data(),
                          topology.target.low_data(), topology.target.high_data(), topology.size());

            Vertex cut = std::numeric_limits<Vertex>::max();
            Vertex cut_rank = std::numeric_limits<Vertex>::max();
            for (std::size_t i = 0; i < blocks.cut_vertices.size(); ++i)
            {
                const Vertex candidate = blocks.cut_vertices[i];
                const Vertex candidate_rank =
                    rank[as_size(candidate, "cut vertex is out of range")];
                if (candidate_rank < cut_rank)
                {
                    cut = candidate;
                    cut_rank = candidate_rank;
                }
            }
            if (first_tip != std::numeric_limits<Vertex>::max() &&
                rank[as_size(first_tip, "tip is out of range")] < cut_rank)
            {
                return {first_tip, true};
            }
            if (cut == std::numeric_limits<Vertex>::max())
            {
                throw std::runtime_error("ultrabubble component has no tip or cut vertex");
            }
            return {cut, cut_start_from_topology(topology, cut, blocks)};
        }

        std::pair<Vertex, bool> orientation_start(const ComponentEdges &input, const RawCsr &graph,
                                                  const std::vector<Vertex> *order = nullptr,
                                                  const std::vector<Vertex> *rank = nullptr)
        {
            Vertex first_tip = std::numeric_limits<Vertex>::max();
            if (order == nullptr)
            {
                for (Vertex node = 0; node < input.nodes(); ++node)
                {
                    if (graph.endpoint_masks[as_size(node, "node is out of range")] != 3u)
                    {
                        return {node, true};
                    }
                }
            }
            else
            {
                for (const Vertex node : *order)
                {
                    if (graph.endpoint_masks[as_size(node, "node is out of range")] != 3u)
                    {
                        first_tip = node;
                        break;
                    }
                }
                if (!order->empty() && first_tip == order->front())
                    return {first_tip, true};
            }

            if (input.is_u32())
            {
                if (input.nodes() > std::numeric_limits<std::uint32_t>::max() ||
                    input.size() > std::numeric_limits<std::uint32_t>::max())
                {
                    throw std::overflow_error("component does not fit the u32 BC-tree builder");
                }
                spqr_ffi::GraphPtr raw(spqr_graph_from_arrays(
                    static_cast<std::uint32_t>(input.nodes()), input.u32_sources(),
                    input.u32_targets(), static_cast<std::uint32_t>(input.size())));
                if (!raw)
                    throw std::runtime_error("cannot build ultrabubble graph");
                auto blocks = spqr_ffi::build_bc_tree(raw.get());
                if (!blocks)
                    throw std::runtime_error("cannot build ultrabubble BC tree");
                std::uint32_t count = 0;
                const std::uint32_t *cuts = spqr_bc_cut_vertices(blocks.get(), &count);
                Vertex cut;
                if (order == nullptr)
                {
                    if (count == 0)
                    {
                        throw std::runtime_error("ultrabubble component has no tip or cut vertex");
                    }
                    cut = *std::min_element(cuts, cuts + count);
                }
                else
                {
                    cut = std::numeric_limits<Vertex>::max();
                    Vertex cut_rank = std::numeric_limits<Vertex>::max();
                    for (std::uint32_t i = 0; i < count; ++i)
                    {
                        const Vertex candidate = cuts[i];
                        const Vertex candidate_rank =
                            (*rank)[as_size(candidate, "cut vertex is out of range")];
                        if (candidate_rank < cut_rank)
                        {
                            cut = candidate;
                            cut_rank = candidate_rank;
                        }
                    }
                    if (first_tip != std::numeric_limits<Vertex>::max() &&
                        (*rank)[as_size(first_tip, "tip is out of range")] < cut_rank)
                    {
                        return {first_tip, true};
                    }
                }
                if (cut == std::numeric_limits<Vertex>::max())
                {
                    throw std::runtime_error("ultrabubble component has no tip or cut vertex");
                }
                return {cut, cut_start_u32(input, cut, blocks.get())};
            }

            auto blocks = input.uses_u64()
                              ? spqr_index::build_wide_blocks(input.nodes(), input.u64_sources(),
                                                              input.u64_targets(), input.size())
                              : spqr_index::build_wide_blocks(
                                    input.nodes(), input.source_low(), input.source_high(),
                                    input.target_low(), input.target_high(), input.size(), true);
            Vertex cut;
            if (order == nullptr)
            {
                if (blocks.cut_vertices.empty())
                {
                    throw std::runtime_error("ultrabubble component has no tip or cut vertex");
                }
                cut = blocks.cut_vertices[0];
                for (std::size_t i = 1; i < blocks.cut_vertices.size(); ++i)
                {
                    cut = std::min(cut, blocks.cut_vertices[i]);
                }
            }
            else
            {
                cut = std::numeric_limits<Vertex>::max();
                Vertex cut_rank = std::numeric_limits<Vertex>::max();
                for (std::size_t i = 0; i < blocks.cut_vertices.size(); ++i)
                {
                    const Vertex candidate = blocks.cut_vertices[i];
                    const Vertex candidate_rank =
                        (*rank)[as_size(candidate, "cut vertex is out of range")];
                    if (candidate_rank < cut_rank)
                    {
                        cut = candidate;
                        cut_rank = candidate_rank;
                    }
                }
                if (first_tip != std::numeric_limits<Vertex>::max() &&
                    (*rank)[as_size(first_tip, "tip is out of range")] < cut_rank)
                {
                    return {first_tip, true};
                }
            }
            if (cut == std::numeric_limits<Vertex>::max())
            {
                throw std::runtime_error("ultrabubble component has no tip or cut vertex");
            }
            return {cut, cut_start_from_blocks(input, cut, blocks)};
        }

        struct DirectedBuilder
        {
            Vertex next_node;
            wide_clsd::EdgeList edges;

            DirectedBuilder(Vertex nodes, Vertex raw_edges) : next_node(nodes)
            {
                const Vertex max_node =
                    checked_add(nodes, checked_multiply(raw_edges, 2, "too many conflict nodes"),
                                "too many conflict nodes");
                const Vertex reserve = checked_multiply(raw_edges, 4, "too many directed edges");
                edges.source.resize(0, max_node);
                edges.target.resize(0, max_node);
                edges.source.reserve(reserve);
                edges.target.reserve(reserve);
            }

            Vertex intermediate()
            {
                if (next_node == std::numeric_limits<Vertex>::max())
                {
                    throw std::overflow_error("too many conflict nodes");
                }
                return next_node++;
            }

            void add(Vertex source, Vertex target)
            {
                edges.source.push_back(source);
                edges.target.push_back(target);
            }
        };

        template <class Builder>
        void emit_oriented(Vertex node, Vertex neighbor, std::uint8_t at_node,
                           std::uint8_t at_neighbor,
                           const std::vector<std::uint8_t> &plus_direction, Builder &output)
        {
            if (node > neighbor)
                return;
            const bool inconsistent = ((at_neighbor == at_node) ==
                                       (plus_direction[as_size(node, "node is out of range")] ==
                                        plus_direction[as_size(neighbor, "node is out of range")]));
            const bool forward =
                (plus_direction[as_size(node, "node is out of range")] == 1) == (at_node == 0);
            if (inconsistent)
            {
                const Vertex middle = output.intermediate();
                if (forward)
                {
                    output.add(node, middle);
                    output.add(neighbor, middle);
                }
                else
                {
                    output.add(middle, node);
                    output.add(middle, neighbor);
                }
            }
            else if (forward)
            {
                output.add(node, neighbor);
            }
            else
            {
                output.add(neighbor, node);
            }
        }

        template <class Builder>
        void orient(const RawCsr &graph, Vertex start, bool plus_enter,
                    std::vector<std::uint8_t> &plus_direction, Builder &output)
        {
            struct Frame
            {
                Vertex node;
                std::uint8_t order[2];
                unsigned order_index = 0;
                Vertex edge = 0;
                bool pending = false;
                Vertex pending_neighbor = 0;
                std::uint8_t pending_self = 0;
                std::uint8_t pending_other = 0;
                bool has_previous = false;
                Vertex previous_neighbor = 0;
                std::uint8_t previous_signs = 0;
                unsigned duplicate_count = 0;
            };
            auto frame = [&](Vertex node, bool enter_plus)
            {
                Frame value;
                value.node = node;
                value.order[0] = 0;
                value.order[1] = 1;
                if (enter_plus)
                    std::swap(value.order[0], value.order[1]);
                value.edge = graph.begin(node);
                return value;
            };

            std::vector<Frame> stack;
            stack.reserve(1024);
            stack.push_back(frame(start, plus_enter));
            while (!stack.empty())
            {
                Frame &current = stack.back();
                const Vertex node = current.node;
                if (current.pending)
                {
                    emit_oriented(node, current.pending_neighbor, current.pending_self,
                                  current.pending_other, plus_direction, output);
                    current.pending = false;
                    continue;
                }
                if (current.order_index == 2)
                {
                    stack.pop_back();
                    continue;
                }

                const std::uint8_t wanted = current.order[current.order_index];
                const Vertex end = graph.end(node);
                while (current.edge < end)
                {
                    const Vertex edge = current.edge++;
                    const std::uint8_t signs =
                        graph.signs[as_size(edge, "adjacency is out of range")];
                    const Vertex neighbor = graph.neighbors[edge];
                    if (current.has_previous && current.previous_neighbor == neighbor &&
                        current.previous_signs == signs)
                    {
                        ++current.duplicate_count;
                        const bool symmetric_loop =
                            neighbor == node && (signs & 1u) == ((signs >> 1u) & 1u);
                        if (current.duplicate_count > (symmetric_loop ? 2u : 1u))
                            continue;
                    }
                    else
                    {
                        current.has_previous = true;
                        current.previous_neighbor = neighbor;
                        current.previous_signs = signs;
                        current.duplicate_count = 1;
                    }
                    const std::uint8_t at_node = static_cast<std::uint8_t>(signs & 1u);
                    if (at_node != wanted)
                        continue;
                    const std::uint8_t at_neighbor = static_cast<std::uint8_t>((signs >> 1u) & 1u);
                    std::uint8_t &direction =
                        plus_direction[as_size(neighbor, "node is out of range")];
                    if (direction == 0)
                    {
                        const std::uint8_t here =
                            plus_direction[as_size(node, "node is out of range")];
                        direction = here == 1
                                        ? static_cast<std::uint8_t>(1u + (at_node == at_neighbor))
                                        : static_cast<std::uint8_t>(1u + (at_node != at_neighbor));
                        current.pending = true;
                        current.pending_neighbor = neighbor;
                        current.pending_self = at_node;
                        current.pending_other = at_neighbor;
                        stack.push_back(frame(neighbor, at_neighbor == 0));
                        break;
                    }
                    emit_oriented(node, neighbor, at_node, at_neighbor, plus_direction, output);
                }
                if (current.pending)
                    continue;
                ++current.order_index;
                current.edge = graph.begin(node);
                current.has_previous = false;
                current.duplicate_count = 0;
            }
        }

        struct PackedDirectedBuilder
        {
            Vertex next_node;
            const std::vector<Vertex> &raw_to_local;
            gfa_wide::PackedEdgeIndices source;
            gfa_wide::PackedEdgeIndices target;

            PackedDirectedBuilder(Vertex nodes, Vertex raw_edges,
                                  const std::vector<Vertex> &mapping)
                : next_node(nodes), raw_to_local(mapping)
            {
                const Vertex max_node =
                    checked_add(nodes, checked_multiply(raw_edges, 2, "too many conflict nodes"),
                                "too many conflict nodes");
                const std::size_t reserve =
                    as_size(checked_multiply(raw_edges, 4, "too many directed edges"),
                            "too many directed edges");
                source.resize(0, max_node);
                target.resize(0, max_node);
                source.reserve(reserve);
                target.reserve(reserve);
            }

            Vertex intermediate()
            {
                if (next_node == std::numeric_limits<Vertex>::max())
                {
                    throw std::overflow_error("too many conflict nodes");
                }
                return next_node++;
            }

            void add(Vertex from, Vertex to)
            {
                if (from < raw_to_local.size())
                    from = raw_to_local[as_size(from, "node is out of range")];
                if (to < raw_to_local.size())
                    to = raw_to_local[as_size(to, "node is out of range")];
                source.push_back(from);
                target.push_back(to);
            }
        };

        bool endpoint_less(const Endpoint &left, const Endpoint &right)
        {
            return left.node < right.node || (left.node == right.node && left.plus < right.plus);
        }

        bool bubble_less(const Bubble &left, const Bubble &right)
        {
            return endpoint_less(left.first, right.first) ||
                   (!endpoint_less(right.first, left.first) &&
                    endpoint_less(left.second, right.second));
        }

        bool bubble_equal(const Bubble &left, const Bubble &right)
        {
            return left.first.node == right.first.node && left.first.plus == right.first.plus &&
                   left.second.node == right.second.node && left.second.plus == right.second.plus;
        }

        Bubble canonical_ultrabubble(Bubble bubble)
        {
            if (bubble.second.node < bubble.first.node)
                std::swap(bubble.first, bubble.second);
            Bubble mirror = bubble;
            mirror.first.plus = !mirror.first.plus;
            mirror.second.plus = !mirror.second.plus;
            return bubble_less(mirror, bubble) ? mirror : bubble;
        }

        std::vector<Bubble> light_ultrabubbles(ComponentEdges &input, bool include_trivial,
                                               std::size_t threads, std::vector<Tree> *trees)
        {
            RawCsr graph = build_raw_csr(input, threads);
            const auto [start, plus_enter] = orientation_start(input, graph);
            input.release_if_owned();

            std::vector<std::uint8_t> plus_direction(
                as_size(input.nodes(), "too many ultrabubble nodes"), 0);
            plus_direction[as_size(start, "ultrabubble start is out of range")] =
                plus_enter ? 1 : 2;
            DirectedBuilder directed(input.nodes(), input.size());
            orient(graph, start, plus_enter, plus_direction, directed);
            graph.clear();
            if (std::find(plus_direction.begin(), plus_direction.end(), 0) != plus_direction.end())
            {
                throw std::runtime_error("ultrabubble orientation left an unvisited node");
            }

            directed.edges.node_count = directed.next_node;
            std::vector<wide_clsd::Tree> clsd_trees;
            auto result = wide_clsd::detect(std::move(directed.edges),
                                            wide_clsd::Options{true, include_trivial, threads},
                                            trees == nullptr ? nullptr : &clsd_trees);
            std::vector<Bubble> bubbles;
            bubbles.reserve(result.size());
            for (const auto &pair : result)
            {
                if (pair.first >= input.nodes() || pair.second >= input.nodes())
                    continue;
                Bubble bubble{
                    {pair.first, plus_direction[as_size(pair.first, "node is out of range")] == 1},
                    {pair.second,
                     plus_direction[as_size(pair.second, "node is out of range")] != 1}};
                bubbles.push_back(bubble);
            }
            if (trees != nullptr)
            {
                map_clsd_trees(
                    clsd_trees, *trees,
                    [&](const wide_clsd::Tree &source)
                        -> std::optional<std::pair<Endpoint, Endpoint>>
                    {
                        if (source.entrance >= input.nodes() || source.exit >= input.nodes())
                        {
                            return {};
                        }
                        return std::make_pair(
                            Endpoint{
                                source.entrance,
                                plus_direction[as_size(source.entrance, "node is out of range")] ==
                                    1},
                            Endpoint{source.exit,
                                     plus_direction[as_size(source.exit, "node is out of range")] !=
                                         1});
                    });
            }
            return bubbles;
        }

    }

    Tree::Tree(const Tree &other) : entrance(other.entrance), exit(other.exit)
    {
        nested_tree::copy_children(other, *this);
    }

    Tree &Tree::operator=(Tree other)
    {
        swap(other);
        return *this;
    }

    Tree::~Tree()
    {
        nested_tree::clear_children(*this);
    }

    void Tree::swap(Tree &other) noexcept
    {
        nested_tree::swap_members(*this, other);
    }

    Bubble canonicalize_ultrabubble(Bubble bubble)
    {
        return canonical_ultrabubble(std::move(bubble));
    }

    std::vector<Snarl> find_cut_snarls(gfa_wide::Partition &partition, std::size_t component,
                                       const std::vector<std::uint64_t> &cut_vertices,
                                       const std::vector<std::uint64_t> &bad_cut_vertices,
                                       std::size_t threads)
    {
        ComponentEdges input(partition, component);
        RawCsr graph = build_raw_csr(input, threads);
        const Vertex nodes = input.nodes();
        std::uint64_t previous = 0;
        std::size_t bad = 0;
        for (std::size_t cut = 0; cut < cut_vertices.size(); ++cut)
        {
            const Vertex node = cut_vertices[cut];
            if (node >= nodes || (cut != 0 && node <= previous))
            {
                throw std::runtime_error("invalid cut vertex list");
            }
            while (bad < bad_cut_vertices.size() && bad_cut_vertices[bad] < node)
                ++bad;
            if (bad == bad_cut_vertices.size() || bad_cut_vertices[bad] != node)
            {
                graph.endpoint_masks[as_size(node, "cut vertex is out of range")] |= 4u;
            }
            previous = node;
        }
        previous = 0;
        for (std::size_t i = 0; i < bad_cut_vertices.size(); ++i)
        {
            if (bad_cut_vertices[i] >= nodes || (i != 0 && bad_cut_vertices[i] <= previous) ||
                !std::binary_search(cut_vertices.begin(), cut_vertices.end(), bad_cut_vertices[i]))
            {
                throw std::runtime_error("invalid bad cut vertex list");
            }
            previous = bad_cut_vertices[i];
        }
        for (Vertex node = 0; node < nodes; ++node)
        {
            auto &mask = graph.endpoint_masks[as_size(node, "node is out of range")];
            if ((mask & 3u) != 3u)
                mask |= 4u;
        }
        const Vertex state_count = checked_multiply(nodes, 2, "too many endpoint states");
        std::vector<std::uint64_t> seen(
            as_size(state_count / 64 + (state_count % 64 != 0), "too many endpoint states"), 0);
        const auto visited = [&](Vertex state)
        {
            return (seen[as_size(state / 64, "endpoint state is out of range")] &
                    (std::uint64_t(1) << (state % 64))) != 0;
        };
        const auto mark = [&](Vertex state)
        {
            seen[as_size(state / 64, "endpoint state is out of range")] |= std::uint64_t(1)
                                                                           << (state % 64);
        };
        std::vector<Vertex> stack;
        stack.reserve(1024);
        std::vector<Snarl> snarls;
        for (Vertex start = 0; start < state_count; ++start)
        {
            if (visited(start))
                continue;
            Snarl snarl;
            Vertex traversed = 0;
            stack.clear();
            stack.push_back(start);
            while (!stack.empty())
            {
                const Vertex state = stack.back();
                stack.pop_back();
                if (visited(state))
                    continue;
                const Vertex node = state >> 1u;
                const std::uint8_t sign = static_cast<std::uint8_t>(state & 1u);
                const bool stop =
                    (graph.endpoint_masks[as_size(node, "node is out of range")] & 4u) != 0;
                mark(state);
                if (!stop)
                    mark(state ^ 1u);
                else
                    snarl.endpoints.push_back({node, sign == 0});
                for (Vertex at = graph.begin(node); at < graph.end(node); ++at)
                {
                    const std::uint8_t signs = graph.signs[as_size(at, "edge is out of range")];
                    const std::uint8_t from = signs & 1u;
                    if (stop && from != sign)
                        continue;
                    ++traversed;
                    const Vertex next = graph.neighbors[at] * 2u + (signs >> 1u);
                    if (!visited(next))
                        stack.push_back(next);
                }
            }
            if (snarl.endpoints.size() >= 2)
            {
                snarl.trivial = traversed == 2;
                snarls.push_back(std::move(snarl));
            }
        }
        return snarls;
    }

    OrientedGraph orient_ultrabubble_graph(gfa_wide::Partition &partition, std::size_t component,
                                           std::size_t threads)
    {
        ComponentEdges input(partition, component);
        RawCsr graph = build_raw_csr(input, threads);
        sort_raw_csr(graph, threads);
        std::vector<Vertex> local_to_raw = component_order(graph);
        std::vector<Vertex> raw_to_local(local_to_raw.size());
        for (Vertex local = 0; local < local_to_raw.size(); ++local)
        {
            raw_to_local[as_size(local_to_raw[as_size(local, "node is out of range")],
                                 "node is out of range")] = local;
        }
        input.release_if_owned();
        const auto [start, plus_enter] =
            canonical_orientation_start(graph, local_to_raw, raw_to_local);

        OrientedGraph result;
        result.original_node_count = input.nodes();
        std::vector<std::uint8_t> raw_plus_direction(
            as_size(input.nodes(), "too many ultrabubble nodes"), 0);
        raw_plus_direction[as_size(start, "ultrabubble start is out of range")] =
            plus_enter ? 1 : 2;
        PackedDirectedBuilder directed(input.nodes(), input.size(), raw_to_local);
        orient(graph, start, plus_enter, raw_plus_direction, directed);
        if (std::find(raw_plus_direction.begin(), raw_plus_direction.end(), 0) !=
            raw_plus_direction.end())
        {
            throw std::runtime_error("ultrabubble orientation left an unvisited node");
        }
        result.node_count = directed.next_node;
        result.source = std::move(directed.source);
        result.target = std::move(directed.target);
        result.original_nodes = std::move(local_to_raw);
        result.plus_direction.resize(raw_plus_direction.size());
        for (Vertex local = 0; local < result.original_nodes.size(); ++local)
        {
            result.plus_direction[as_size(local, "node is out of range")] =
                raw_plus_direction[as_size(
                    result.original_nodes[as_size(local, "node is out of range")],
                    "node is out of range")];
        }
        return result;
    }

    void sort_oriented_edges(OrientedGraph &graph)
    {
        if (graph.source.size() != graph.target.size())
        {
            throw std::runtime_error("oriented ultrabubble edge columns differ in size");
        }
        const std::size_t count = graph.source.size();
        if (count > (std::numeric_limits<std::uint64_t>::max() >> 1u))
        {
            throw std::overflow_error("too many oriented ultrabubble edges");
        }

        std::vector<std::uint64_t> order(count);
        std::iota(order.begin(), order.end(), std::uint64_t{0});
        std::sort(order.begin(), order.end(),
                  [&](std::uint64_t left, std::uint64_t right)
                  {
                      const auto leftEnds = std::pair{graph.source[static_cast<std::size_t>(left)],
                                                      graph.target[static_cast<std::size_t>(left)]};
                      const auto rightEnds =
                          std::pair{graph.source[static_cast<std::size_t>(right)],
                                    graph.target[static_cast<std::size_t>(right)]};
                      return leftEnds == rightEnds ? left < right : leftEnds < rightEnds;
                  });

        constexpr std::uint64_t visited = std::uint64_t(1) << 63u;
        constexpr std::uint64_t indexMask = ~visited;
        for (std::size_t first = 0; first < count; ++first)
        {
            if (order[first] & visited)
                continue;
            const std::uint64_t firstSource = graph.source[first];
            const std::uint64_t firstTarget = graph.target[first];
            std::size_t current = first;
            while (true)
            {
                const std::uint64_t encoded = order[current];
                const std::size_t next = static_cast<std::size_t>(encoded & indexMask);
                order[current] = encoded | visited;
                if (next == first)
                {
                    graph.source[current] = firstSource;
                    graph.target[current] = firstTarget;
                    break;
                }
                graph.source[current] = graph.source[next];
                graph.target[current] = graph.target[next];
                current = next;
            }
        }

        std::size_t kept = 0;
        for (std::size_t edge = 0; edge < count; ++edge)
        {
            const std::uint64_t source = graph.source[edge];
            const std::uint64_t target = graph.target[edge];
            if (kept != 0 && graph.source[kept - 1] == source && graph.target[kept - 1] == target)
            {
                continue;
            }
            graph.source[kept] = source;
            graph.target[kept] = target;
            ++kept;
        }
        graph.source.truncate(kept);
        graph.target.truncate(kept);
        graph.source.reverse();
        graph.target.reverse();
    }

    std::vector<std::pair<std::uint64_t, std::uint64_t>>
    reject_closed_cyclic_candidates(const OrientedGraph &graph,
                                    std::vector<std::pair<std::uint64_t, std::uint64_t>> candidates)
    {
        if (graph.source.size() != graph.target.size())
        {
            throw std::runtime_error("oriented ultrabubble edge columns differ in size");
        }
        const std::size_t nodes = as_size(graph.node_count, "too many oriented ultrabubble nodes");
        const std::size_t edges = graph.source.size();
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                        [&](const auto &pair) {
                                            return pair.first >= nodes || pair.second >= nodes ||
                                                   pair.first == pair.second;
                                        }),
                         candidates.end());
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
        if (candidates.empty() || edges == 0)
            return {};

        std::vector<std::uint64_t> by_target(edges);
        std::iota(by_target.begin(), by_target.end(), std::uint64_t{0});
        std::sort(by_target.begin(), by_target.end(),
                  [&](std::uint64_t left, std::uint64_t right)
                  {
                      const std::size_t left_index = static_cast<std::size_t>(left);
                      const std::size_t right_index = static_cast<std::size_t>(right);
                      const auto left_target = graph.target[left_index];
                      const auto right_target = graph.target[right_index];
                      if (left_target != right_target)
                          return left_target < right_target;
                      const auto left_source = graph.source[left_index];
                      const auto right_source = graph.source[right_index];
                      return left_source == right_source ? left < right
                                                         : left_source < right_source;
                  });

        const auto source_range = [&](std::uint64_t node)
        {
            std::size_t first = 0;
            std::size_t last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.source[middle] > node)
                    first = middle + 1;
                else
                    last = middle;
            }
            const std::size_t begin = first;
            last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.source[middle] >= node)
                    first = middle + 1;
                else
                    last = middle;
            }
            return std::pair{begin, first};
        };
        const auto target_range = [&](std::uint64_t node)
        {
            std::size_t first = 0;
            std::size_t last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.target[static_cast<std::size_t>(by_target[middle])] < node)
                    first = middle + 1;
                else
                    last = middle;
            }
            const std::size_t begin = first;
            last = edges;
            while (first < last)
            {
                const std::size_t middle = first + (last - first) / 2;
                if (graph.target[static_cast<std::size_t>(by_target[middle])] <= node)
                    first = middle + 1;
                else
                    last = middle;
            }
            return std::pair{begin, first};
        };

        struct Scratch
        {
            explicit Scratch(std::size_t size) : forward(size, 0), backward(size, 0) {}

            std::vector<std::uint8_t> forward;
            std::vector<std::uint8_t> backward;
            std::vector<std::uint64_t> queue;
            std::vector<std::uint64_t> backward_seen;
            std::vector<std::uint64_t> region;
            std::vector<std::uint64_t> dense_indegree;
        } scratch(nodes);

        const auto rejects = [&](std::uint64_t source, std::uint64_t target)
        {
            scratch.queue.clear();
            scratch.backward_seen.clear();
            scratch.region.clear();
            scratch.forward[source] = 1;
            scratch.queue.push_back(source);
            for (std::size_t index = 0; index < scratch.queue.size(); ++index)
            {
                const auto node = scratch.queue[index];
                if (node == target)
                    continue;
                const auto [begin, end] = source_range(node);
                for (std::size_t edge = begin; edge < end; ++edge)
                {
                    const auto next = graph.target[edge];
                    if (!scratch.forward[next])
                    {
                        scratch.forward[next] = 1;
                        scratch.queue.push_back(next);
                    }
                }
            }

            scratch.backward[target] = 1;
            scratch.backward_seen.push_back(target);
            for (std::size_t index = 0; index < scratch.backward_seen.size(); ++index)
            {
                const auto node = scratch.backward_seen[index];
                if (node == source)
                    continue;
                const auto [begin, end] = target_range(node);
                for (std::size_t position = begin; position < end; ++position)
                {
                    const auto edge = static_cast<std::size_t>(by_target[position]);
                    const auto previous = graph.source[edge];
                    if (!scratch.backward[previous])
                    {
                        scratch.backward[previous] = 1;
                        scratch.backward_seen.push_back(previous);
                    }
                }
            }

            for (const auto node : scratch.queue)
            {
                if (scratch.backward[node])
                {
                    scratch.forward[node] = 2;
                    scratch.region.push_back(node);
                }
                else
                {
                    scratch.forward[node] = 0;
                }
            }
            for (const auto node : scratch.backward_seen)
                scratch.backward[node] = 0;
            scratch.backward_seen.clear();

            const auto clear_region = [&]
            {
                for (const auto node : scratch.region)
                    scratch.forward[node] = 0;
                scratch.region.clear();
            };
            if (scratch.region.empty())
                return false;

            for (const auto node : scratch.region)
            {
                const auto [out_begin, out_end] = source_range(node);
                for (std::size_t edge = out_begin; edge < out_end; ++edge)
                {
                    if (scratch.forward[graph.target[edge]] != 2 && node != target)
                    {
                        clear_region();
                        return false;
                    }
                }
                const auto [in_begin, in_end] = target_range(node);
                for (std::size_t position = in_begin; position < in_end; ++position)
                {
                    const auto edge = static_cast<std::size_t>(by_target[position]);
                    if (scratch.forward[graph.source[edge]] != 2 && node != source)
                    {
                        clear_region();
                        return false;
                    }
                }
            }

            const bool dense = scratch.region.size() >= nodes / 3u;
            scratch.queue.clear();
            if (dense)
            {
                if (scratch.dense_indegree.size() != nodes)
                {
                    scratch.dense_indegree.assign(nodes, 0);
                }
                for (const auto node : scratch.region)
                    scratch.dense_indegree[node] = 0;
                for (const auto node : scratch.region)
                {
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source))
                        {
                            ++scratch.dense_indegree[next];
                        }
                    }
                }
                for (const auto node : scratch.region)
                {
                    if (scratch.dense_indegree[node] == 0)
                        scratch.queue.push_back(node);
                }
                for (std::size_t index = 0; index < scratch.queue.size(); ++index)
                {
                    const auto node = scratch.queue[index];
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source) &&
                            --scratch.dense_indegree[next] == 0)
                        {
                            scratch.queue.push_back(next);
                        }
                    }
                }
            }
            else
            {
                std::unordered_map<std::uint64_t, std::uint64_t> indegree;
                indegree.reserve(scratch.region.size());
                for (const auto node : scratch.region)
                    indegree.emplace(node, 0);
                for (const auto node : scratch.region)
                {
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source))
                        {
                            ++indegree.find(next)->second;
                        }
                    }
                }
                for (const auto node : scratch.region)
                {
                    if (indegree.find(node)->second == 0)
                        scratch.queue.push_back(node);
                }
                for (std::size_t index = 0; index < scratch.queue.size(); ++index)
                {
                    const auto node = scratch.queue[index];
                    const auto [begin, end] = source_range(node);
                    for (std::size_t edge = begin; edge < end; ++edge)
                    {
                        const auto next = graph.target[edge];
                        if (scratch.forward[next] == 2 && !(node == target && next == source) &&
                            --indegree.find(next)->second == 0)
                        {
                            scratch.queue.push_back(next);
                        }
                    }
                }
            }

            const bool rejected = scratch.queue.size() != scratch.region.size();
            clear_region();
            return rejected;
        };

        std::vector<std::pair<std::uint64_t, std::uint64_t>> rejected;
        rejected.reserve(candidates.size());
        for (const auto &candidate : candidates)
        {
            if (rejects(candidate.first, candidate.second))
                rejected.push_back(candidate);
        }
        return rejected;
    }

    void canonicalize_ultrabubbles(std::vector<Bubble> &bubbles)
    {
        for (auto &bubble : bubbles)
            bubble = canonical_ultrabubble(bubble);
        std::sort(bubbles.begin(), bubbles.end(), bubble_less);
        bubbles.erase(std::unique(bubbles.begin(), bubbles.end(), bubble_equal), bubbles.end());
    }

    std::vector<Bubble> find(gfa_wide::Partition &partition, std::size_t component, Mode mode,
                             bool include_trivial, std::size_t threads, std::vector<Tree> *trees)
    {
        ComponentEdges input(partition, component);
        switch (mode)
        {
        case Mode::oriented_superbubbles:
            return oriented_graph(input, include_trivial, threads, trees);
        case Mode::directed_superbubbles:
            return oriented_double<true>(input, true, false, include_trivial, threads, trees);
        case Mode::bidirected_superbubbles:
            return oriented_double<true>(input, false, false, include_trivial, threads, trees);
        case Mode::doubled_ultrabubbles:
            return oriented_double<true>(input, false, true, include_trivial, threads, trees);
        case Mode::ultrabubbles:
            return light_ultrabubbles(input, include_trivial, threads, trees);
        }
        throw std::runtime_error("unknown wide bubble mode");
    }

    std::vector<Bubble> find_preserving_input(gfa_wide::Partition &partition, std::size_t component,
                                              bool include_trivial, std::size_t threads)
    {
        ComponentEdges input(partition, component);
        return oriented_double<false>(input, false, false, include_trivial, threads, nullptr);
    }

}

// Finds the arcs that make a directed graph acyclic when removed, for big graphs.
namespace haplobubble::spqr_topology::query64
{
    namespace
    {

        constexpr std::uint32_t invalid_node = std::numeric_limits<std::uint32_t>::max();

        enum EdgeType : std::uint8_t
        {
            tree_edge = 0,
            back_edge = 1,
            forward_edge = 2,
            cross_edge = 3
        };

        [[noreturn]] void invalid(const char *detail)
        {
            throw std::invalid_argument(std::string("invalid directed feedback-arc CSR: ") +
                                        detail);
        }

        using detail::checked_size;

        // Renumbered ids are in [0, E), so this value never appears
        constexpr std::uint64_t invalid_dense_edge = std::numeric_limits<std::uint64_t>::max();

    }

    struct DirectedFeedbackArcAccess
    {
        static_assert(
            std::is_same_v<decltype(DirectedFeedbackArcWorkspace::scc_edge_ids_)::value_type,
                           std::uint64_t>);
        static_assert(
            std::is_same_v<decltype(DirectedFeedbackArcWorkspace::discovery_time_)::value_type,
                           std::uint64_t>);
        static_assert(
            std::is_same_v<decltype(DirectedFeedbackArcWorkspace::finish_time_)::value_type,
                           std::uint64_t>);
        static_assert(std::is_same_v<decltype(DirectedFeedbackArcWorkspace::indegree_)::value_type,
                                     std::uint64_t>);
        static_assert(
            std::is_same_v<decltype(DirectedFeedbackArcWorkspace::feedback_edge_ids_)::value_type,
                           std::uint64_t>);
        static void validate(const DirectedCsrView &graph, DirectedFeedbackArcWorkspace &workspace)
        {
            const std::uint64_t n = graph.node_count;
            const std::uint64_t m = graph.edge_count;
            (void)detail::checked_column<std::uint64_t>(n + 1u, "node rows");
            (void)detail::checked_column<std::uint64_t>(m, "dense edge columns");
            if (n == 0)
            {
                if (m != 0)
                    invalid("empty graph has edges");
                return;
            }
            if (graph.offsets == nullptr)
                invalid("missing offsets");
            if (graph.offsets[0] != 0 || graph.offsets[n] != m)
            {
                invalid("offset endpoints");
            }
            for (std::uint64_t u = 0; u < n; ++u)
            {
                if (graph.offsets[u] > graph.offsets[u + 1] || graph.offsets[u + 1] > m)
                {
                    invalid("non-monotone offsets");
                }
            }
            if (m == 0)
                return;
            if (graph.targets == nullptr)
                invalid("missing targets");
            if (graph.edge_ids == nullptr)
                invalid("missing edge ids");

            workspace.edge_id_seen_.assign(checked_size(m, "edge-id bitmap"), 0);
            for (std::uint64_t edge = 0; edge < m; ++edge)
            {
                if (graph.targets[edge] >= n)
                    invalid("target outside graph");
                const std::uint64_t id = graph.edge_ids[edge];
                if (id >= m)
                    invalid("edge id outside dense range");
                if (workspace.edge_id_seen_[checked_size(id, "dense edge id")] != 0)
                {
                    invalid("duplicate edge id");
                }
                workspace.edge_id_seen_[checked_size(id, "dense edge id")] = 1;
            }
        }

        static void compute_sccs(const DirectedCsrView &graph,
                                 DirectedFeedbackArcWorkspace &workspace)
        {
            const std::uint32_t n = graph.node_count;
            const std::uint64_t m = graph.edge_count;

            workspace.visited_.assign(n, 0);
            workspace.finish_order_.clear();
            workspace.finish_order_.reserve(n);
            workspace.stack_nodes_.clear();
            workspace.stack_cursors_.clear();
            workspace.stack_nodes_.reserve(n);
            workspace.stack_cursors_.reserve(n);

            for (std::uint32_t root = 0; root < n; ++root)
            {
                if (workspace.visited_[root] != 0)
                    continue;
                workspace.visited_[root] = 1;
                workspace.stack_nodes_.push_back(root);
                workspace.stack_cursors_.push_back(graph.offsets[root]);
                while (!workspace.stack_nodes_.empty())
                {
                    const std::uint32_t u = workspace.stack_nodes_.back();
                    std::uint64_t &cursor = workspace.stack_cursors_.back();
                    if (cursor < graph.offsets[static_cast<std::uint64_t>(u) + 1u])
                    {
                        const std::uint32_t v = graph.targets[cursor++];
                        if (workspace.visited_[v] == 0)
                        {
                            workspace.visited_[v] = 1;
                            workspace.stack_nodes_.push_back(v);
                            workspace.stack_cursors_.push_back(graph.offsets[v]);
                        }
                    }
                    else
                    {
                        workspace.finish_order_.push_back(u);
                        workspace.stack_nodes_.pop_back();
                        workspace.stack_cursors_.pop_back();
                    }
                }
            }

            workspace.reverse_offsets_.assign(
                checked_size(static_cast<std::uint64_t>(n) + 1u, "node rows"), 0);
            for (std::uint64_t edge = 0; edge < m; ++edge)
            {
                ++workspace.reverse_offsets_[static_cast<std::size_t>(graph.targets[edge]) + 1u];
            }
            for (std::uint32_t v = 0; v < n; ++v)
            {
                workspace.reverse_offsets_[static_cast<std::size_t>(v) + 1u] +=
                    workspace.reverse_offsets_[v];
            }
            workspace.reverse_sources_.resize(checked_size(m, "reverse CSR"));
            workspace.reverse_cursor_ = workspace.reverse_offsets_;
            for (std::uint32_t u = 0; u < n; ++u)
            {
                for (std::uint64_t edge = graph.offsets[u];
                     edge < graph.offsets[static_cast<std::uint64_t>(u) + 1u]; ++edge)
                {
                    const std::uint32_t v = graph.targets[edge];
                    workspace.reverse_sources_[checked_size(workspace.reverse_cursor_[v]++,
                                                            "reverse CSR cursor")] = u;
                }
            }

            workspace.component_.assign(n, invalid_node);
            workspace.component_sizes_.clear();
            workspace.stack_nodes_.clear();
            for (auto iter = workspace.finish_order_.rbegin();
                 iter != workspace.finish_order_.rend(); ++iter)
            {
                const std::uint32_t root = *iter;
                if (workspace.component_[root] != invalid_node)
                    continue;
                const std::uint32_t component =
                    static_cast<std::uint32_t>(workspace.component_sizes_.size());
                workspace.component_sizes_.push_back(0);
                workspace.component_[root] = component;
                workspace.stack_nodes_.push_back(root);
                while (!workspace.stack_nodes_.empty())
                {
                    const std::uint32_t u = workspace.stack_nodes_.back();
                    workspace.stack_nodes_.pop_back();
                    ++workspace.component_sizes_[component];
                    for (std::uint64_t edge = workspace.reverse_offsets_[u];
                         edge < workspace.reverse_offsets_[static_cast<std::uint64_t>(u) + 1u];
                         ++edge)
                    {
                        const std::uint32_t v =
                            workspace.reverse_sources_[checked_size(edge, "reverse edge")];
                        if (workspace.component_[v] == invalid_node)
                        {
                            workspace.component_[v] = component;
                            workspace.stack_nodes_.push_back(v);
                        }
                    }
                }
            }

            workspace.component_cyclic_.assign(workspace.component_sizes_.size(), 0);
            for (std::uint32_t component = 0; component < workspace.component_sizes_.size();
                 ++component)
            {
                if (workspace.component_sizes_[component] > 1)
                {
                    workspace.component_cyclic_[component] = 1;
                }
            }
            for (std::uint32_t u = 0; u < n; ++u)
            {
                for (std::uint64_t edge = graph.offsets[u];
                     edge < graph.offsets[static_cast<std::uint64_t>(u) + 1u]; ++edge)
                {
                    if (graph.targets[edge] == u)
                    {
                        workspace.component_cyclic_[workspace.component_[u]] = 1;
                    }
                }
            }
        }

        static void compact_component(const DirectedCsrView &graph, std::uint32_t component,
                                      DirectedFeedbackArcWorkspace &workspace)
        {
            const std::uint32_t n = graph.node_count;
            workspace.node_to_scc_.assign(n, invalid_node);
            workspace.scc_to_node_.clear();
            workspace.scc_to_node_.reserve(workspace.component_sizes_[component]);
            for (std::uint32_t node = 0; node < n; ++node)
            {
                if (workspace.component_[node] != component)
                    continue;
                workspace.node_to_scc_[node] =
                    static_cast<std::uint32_t>(workspace.scc_to_node_.size());
                workspace.scc_to_node_.push_back(node);
            }

            const std::uint32_t scc_nodes =
                static_cast<std::uint32_t>(workspace.scc_to_node_.size());
            workspace.scc_offsets_.assign(
                checked_size(static_cast<std::uint64_t>(scc_nodes) + 1u, "SCC rows"), 0);
            for (std::uint32_t local = 0; local < scc_nodes; ++local)
            {
                const std::uint32_t u = workspace.scc_to_node_[local];
                for (std::uint64_t edge = graph.offsets[u];
                     edge < graph.offsets[static_cast<std::uint64_t>(u) + 1u]; ++edge)
                {
                    if (workspace.component_[graph.targets[edge]] == component)
                    {
                        ++workspace.scc_offsets_[static_cast<std::size_t>(local) + 1u];
                    }
                }
            }
            for (std::uint32_t u = 0; u < scc_nodes; ++u)
            {
                workspace.scc_offsets_[static_cast<std::size_t>(u) + 1u] +=
                    workspace.scc_offsets_[u];
            }
            const std::uint64_t scc_edges = workspace.scc_offsets_.back();
            workspace.scc_targets_.resize(checked_size(scc_edges, "cyclic SCC targets"));
            workspace.scc_edge_ids_.resize(checked_size(scc_edges, "cyclic SCC ids"));
            workspace.scc_cursor_ = workspace.scc_offsets_;
            for (std::uint32_t local = 0; local < scc_nodes; ++local)
            {
                const std::uint32_t u = workspace.scc_to_node_[local];
                for (std::uint64_t edge = graph.offsets[u];
                     edge < graph.offsets[static_cast<std::uint64_t>(u) + 1u]; ++edge)
                {
                    const std::uint32_t target = graph.targets[edge];
                    if (workspace.component_[target] != component)
                        continue;
                    const std::size_t output =
                        checked_size(workspace.scc_cursor_[local]++, "cyclic SCC cursor");
                    workspace.scc_targets_[output] = workspace.node_to_scc_[target];
                    workspace.scc_edge_ids_[output] = graph.edge_ids[edge];
                }
            }
        }

        static bool acyclic_without_interval_tree_edges(std::uint32_t first_dfs,
                                                        std::uint32_t last_dfs,
                                                        DirectedFeedbackArcWorkspace &workspace)
        {
            const std::uint32_t n = static_cast<std::uint32_t>(workspace.scc_to_node_.size());
            workspace.indegree_.assign(n, 0);
            for (std::uint32_t u = 0; u < n; ++u)
            {
                for (std::uint64_t raw_edge = workspace.scc_offsets_[u];
                     raw_edge < workspace.scc_offsets_[static_cast<std::uint64_t>(u) + 1u];
                     ++raw_edge)
                {
                    const std::size_t edge = checked_size(raw_edge, "SCC edge");
                    const std::uint32_t v = workspace.scc_targets_[edge];
                    const bool both_inside = first_dfs <= workspace.dfs_number_[u] &&
                                             workspace.dfs_number_[u] <= last_dfs &&
                                             first_dfs <= workspace.dfs_number_[v] &&
                                             workspace.dfs_number_[v] <= last_dfs;
                    if (both_inside && workspace.edge_type_[edge] == tree_edge)
                    {
                        continue;
                    }
                    ++workspace.indegree_[v];
                }
            }

            workspace.queue_.clear();
            workspace.queue_.reserve(n);
            for (std::uint32_t node = 0; node < n; ++node)
            {
                if (workspace.indegree_[node] == 0)
                {
                    workspace.queue_.push_back(node);
                }
            }
            std::size_t head = 0;
            while (head < workspace.queue_.size())
            {
                const std::uint32_t u = workspace.queue_[head++];
                for (std::uint64_t raw_edge = workspace.scc_offsets_[u];
                     raw_edge < workspace.scc_offsets_[static_cast<std::uint64_t>(u) + 1u];
                     ++raw_edge)
                {
                    const std::size_t edge = checked_size(raw_edge, "SCC edge");
                    const std::uint32_t v = workspace.scc_targets_[edge];
                    const bool both_inside = first_dfs <= workspace.dfs_number_[u] &&
                                             workspace.dfs_number_[u] <= last_dfs &&
                                             first_dfs <= workspace.dfs_number_[v] &&
                                             workspace.dfs_number_[v] <= last_dfs;
                    if (both_inside && workspace.edge_type_[edge] == tree_edge)
                    {
                        continue;
                    }
                    if (--workspace.indegree_[v] == 0)
                    {
                        workspace.queue_.push_back(v);
                    }
                }
            }
            return workspace.queue_.size() == n;
        }

        static void enumerate_in_cyclic_scc(DirectedFeedbackArcWorkspace &workspace)
        {
            const std::uint32_t n = static_cast<std::uint32_t>(workspace.scc_to_node_.size());
            const std::uint64_t m = workspace.scc_offsets_.back();
            if (n == 0)
                return;

            workspace.colour_.assign(n, 0);
            workspace.edge_type_.assign(checked_size(m, "edge types"), tree_edge);
            workspace.discovery_.assign(n, 0);
            workspace.dfs_number_.assign(n, 0);
            workspace.discovery_time_.assign(n, 0);
            workspace.finish_time_.assign(n, 0);
            workspace.parent_.assign(n, invalid_node);
            workspace.dfs_inverse_.clear();
            workspace.dfs_inverse_.reserve(n);
            workspace.dfs_postorder_.clear();
            workspace.dfs_postorder_.reserve(n);
            workspace.stack_nodes_.clear();
            workspace.stack_cursors_.clear();
            workspace.stack_nodes_.reserve(n);
            workspace.stack_cursors_.reserve(n);

            std::uint32_t discovery = 0;
            std::uint64_t clock = 0;
            static_assert(std::is_same_v<decltype(clock), std::uint64_t>);
            auto enter = [&](std::uint32_t node)
            {
                workspace.colour_[node] = 1;
                workspace.discovery_[node] = ++discovery;
                workspace.discovery_time_[node] = ++clock;
                workspace.dfs_number_[node] =
                    static_cast<std::uint32_t>(workspace.dfs_inverse_.size());
                workspace.dfs_inverse_.push_back(node);
                workspace.stack_nodes_.push_back(node);
                workspace.stack_cursors_.push_back(workspace.scc_offsets_[node]);
            };

            enter(0);
            while (!workspace.stack_nodes_.empty())
            {
                const std::uint32_t u = workspace.stack_nodes_.back();
                std::uint64_t &cursor = workspace.stack_cursors_.back();
                if (cursor < workspace.scc_offsets_[static_cast<std::uint64_t>(u) + 1u])
                {
                    const std::size_t edge = checked_size(cursor++, "DFS edge");
                    const std::uint32_t v = workspace.scc_targets_[edge];
                    if (workspace.colour_[v] == 0)
                    {
                        workspace.edge_type_[edge] = tree_edge;
                        workspace.parent_[v] = u;
                        enter(v);
                    }
                    else if (workspace.colour_[v] == 1)
                    {
                        workspace.edge_type_[edge] = back_edge;
                    }
                    else
                    {
                        workspace.edge_type_[edge] =
                            workspace.discovery_[u] < workspace.discovery_[v] ? forward_edge
                                                                              : cross_edge;
                    }
                }
                else
                {
                    workspace.colour_[u] = 2;
                    workspace.finish_time_[u] = ++clock;
                    workspace.dfs_postorder_.push_back(u);
                    workspace.stack_nodes_.pop_back();
                    workspace.stack_cursors_.pop_back();
                }
            }
            if (workspace.dfs_inverse_.size() != n)
            {
                throw std::logic_error("cyclic SCC DFS did not span its component");
            }

            workspace.back_tail_subtree_count_.assign(n, 0);
            std::uint64_t back_count = 0;
            std::uint32_t deepest_head = invalid_node;
            std::uint64_t single_back_id = invalid_dense_edge;
            for (std::uint32_t u = 0; u < n; ++u)
            {
                for (std::uint64_t raw_edge = workspace.scc_offsets_[u];
                     raw_edge < workspace.scc_offsets_[static_cast<std::uint64_t>(u) + 1u];
                     ++raw_edge)
                {
                    const std::size_t edge = checked_size(raw_edge, "classified edge");
                    if (workspace.edge_type_[edge] != back_edge)
                        continue;
                    const std::uint32_t v = workspace.scc_targets_[edge];
                    single_back_id = workspace.scc_edge_ids_[edge];
                    ++back_count;
                    ++workspace.back_tail_subtree_count_[u];
                    if (deepest_head == invalid_node ||
                        workspace.dfs_number_[v] > workspace.dfs_number_[deepest_head])
                    {
                        deepest_head = v;
                    }
                }
            }
            if (back_count == 0 || deepest_head == invalid_node)
            {
                throw std::logic_error("cyclic SCC has no DFS back edge");
            }
            if (back_count == 1)
            {
                workspace.feedback_mark_[checked_size(single_back_id, "single back id")] = 1;
            }

            for (std::size_t index = workspace.dfs_inverse_.size(); index-- > 1;)
            {
                const std::uint32_t u = workspace.dfs_inverse_[index];
                workspace.back_tail_subtree_count_[workspace.parent_[u]] +=
                    workspace.back_tail_subtree_count_[u];
            }
            std::uint32_t common_tail_root = workspace.dfs_inverse_.front();
            for (const std::uint32_t u : workspace.dfs_inverse_)
            {
                if (workspace.back_tail_subtree_count_[u] == back_count)
                {
                    common_tail_root = u;
                }
            }
            if (workspace.dfs_number_[deepest_head] > workspace.dfs_number_[common_tail_root])
            {
                return;
            }

            const std::uint32_t first_dfs = workspace.dfs_number_[deepest_head];
            const std::uint32_t last_dfs = workspace.dfs_number_[common_tail_root];
            if (!acyclic_without_interval_tree_edges(first_dfs, last_dfs, workspace))
            {
                return;
            }

            workspace.maximum_.assign(n, 0);
            workspace.loop_.assign(n, 0);
            for (const std::uint32_t u : workspace.dfs_postorder_)
            {
                for (std::uint64_t raw_edge = workspace.scc_offsets_[u];
                     raw_edge < workspace.scc_offsets_[static_cast<std::uint64_t>(u) + 1u];
                     ++raw_edge)
                {
                    const std::size_t edge = checked_size(raw_edge, "postorder edge");
                    if (workspace.edge_type_[edge] == back_edge)
                        continue;
                    const std::uint32_t v = workspace.scc_targets_[edge];
                    if (first_dfs <= workspace.dfs_number_[u] &&
                        workspace.dfs_number_[u] < last_dfs &&
                        workspace.dfs_number_[u] + 1u == workspace.dfs_number_[v])
                    {
                        continue;
                    }
                    workspace.maximum_[u] =
                        std::max(workspace.maximum_[u], workspace.dfs_number_[v] <= last_dfs
                                                            ? workspace.dfs_number_[v]
                                                            : workspace.maximum_[v]);
                }
                if (common_tail_root != u &&
                    workspace.discovery_time_[common_tail_root] < workspace.discovery_time_[u] &&
                    workspace.finish_time_[u] < workspace.finish_time_[common_tail_root])
                {
                    workspace.loop_[u] = 1;
                }
                else
                {
                    for (std::uint64_t raw_edge = workspace.scc_offsets_[u];
                         raw_edge < workspace.scc_offsets_[static_cast<std::uint64_t>(u) + 1u];
                         ++raw_edge)
                    {
                        const std::size_t edge = checked_size(raw_edge, "loop edge");
                        if (workspace.edge_type_[edge] == back_edge)
                        {
                            continue;
                        }
                        const std::uint32_t v = workspace.scc_targets_[edge];
                        if (workspace.dfs_number_[v] > last_dfs && workspace.loop_[v] != 0)
                        {
                            workspace.loop_[u] = 1;
                        }
                    }
                }
            }

            std::uint32_t v = deepest_head;
            std::int64_t maximum_before = -1;
            for (std::uint32_t index = 0; index < first_dfs; ++index)
            {
                maximum_before = std::max<std::int64_t>(
                    maximum_before, workspace.maximum_[workspace.dfs_inverse_[index]]);
            }
            while (true)
            {
                if (workspace.loop_[v] != 0)
                    break;
                maximum_before = std::max<std::int64_t>(maximum_before, workspace.maximum_[v]);
                if (maximum_before <= workspace.dfs_number_[v])
                {
                    std::uint64_t next_count = 0;
                    static_assert(std::is_same_v<decltype(next_count), std::uint64_t>);
                    std::uint64_t only_edge_id = invalid_dense_edge;
                    for (std::uint64_t raw_edge = workspace.scc_offsets_[v];
                         raw_edge < workspace.scc_offsets_[static_cast<std::uint64_t>(v) + 1u];
                         ++raw_edge)
                    {
                        const std::size_t edge = checked_size(raw_edge, "candidate edge");
                        const std::uint32_t target = workspace.scc_targets_[edge];
                        if (workspace.dfs_number_[v] + 1u != workspace.dfs_number_[target])
                        {
                            continue;
                        }
                        ++next_count;
                        only_edge_id = workspace.scc_edge_ids_[edge];
                    }
                    if (next_count == 1)
                    {
                        workspace.feedback_mark_[checked_size(only_edge_id, "candidate edge id")] =
                            1;
                    }
                }
                const std::uint32_t number = workspace.dfs_number_[v];
                if (last_dfs >= 2u && number < last_dfs - 1u)
                {
                    v = workspace.dfs_inverse_[number + 1u];
                }
                else
                {
                    break;
                }
            }
        }

        static DirectedFeedbackArcResult result(bool acyclic,
                                                DirectedFeedbackArcWorkspace &workspace)
        {
            return {acyclic,
                    workspace.feedback_edge_ids_.empty() ? nullptr
                                                         : workspace.feedback_edge_ids_.data(),
                    static_cast<std::uint64_t>(workspace.feedback_edge_ids_.size())};
        }
    };

    void DirectedFeedbackArcWorkspace::clear() noexcept
    {
        edge_id_seen_.clear();
        visited_.clear();
        finish_order_.clear();
        component_.clear();
        component_sizes_.clear();
        component_cyclic_.clear();
        reverse_offsets_.clear();
        reverse_cursor_.clear();
        reverse_sources_.clear();
        stack_nodes_.clear();
        stack_cursors_.clear();
        node_to_scc_.clear();
        scc_to_node_.clear();
        scc_offsets_.clear();
        scc_cursor_.clear();
        scc_targets_.clear();
        scc_edge_ids_.clear();
        colour_.clear();
        edge_type_.clear();
        discovery_.clear();
        dfs_number_.clear();
        discovery_time_.clear();
        finish_time_.clear();
        parent_.clear();
        dfs_inverse_.clear();
        dfs_postorder_.clear();
        back_tail_subtree_count_.clear();
        maximum_.clear();
        loop_.clear();
        indegree_.clear();
        queue_.clear();
        feedback_mark_.clear();
        feedback_edge_ids_.clear();
    }

    std::size_t DirectedFeedbackArcWorkspace::scratch_bytes() const noexcept
    {
        std::size_t total = 0;
        const auto add = [&total](const auto &values) noexcept
        {
            using Vector = std::decay_t<decltype(values)>;
            constexpr std::size_t width = sizeof(typename Vector::value_type);
            if (values.capacity() > (std::numeric_limits<std::size_t>::max() - total) / width)
            {
                total = std::numeric_limits<std::size_t>::max();
            }
            else
            {
                total += values.capacity() * width;
            }
        };
        add(edge_id_seen_);
        add(visited_);
        add(finish_order_);
        add(component_);
        add(component_sizes_);
        add(component_cyclic_);
        add(reverse_offsets_);
        add(reverse_cursor_);
        add(reverse_sources_);
        add(stack_nodes_);
        add(stack_cursors_);
        add(node_to_scc_);
        add(scc_to_node_);
        add(scc_offsets_);
        add(scc_cursor_);
        add(scc_targets_);
        add(scc_edge_ids_);
        add(colour_);
        add(edge_type_);
        add(discovery_);
        add(dfs_number_);
        add(discovery_time_);
        add(finish_time_);
        add(parent_);
        add(dfs_inverse_);
        add(dfs_postorder_);
        add(back_tail_subtree_count_);
        add(maximum_);
        add(loop_);
        add(indegree_);
        add(queue_);
        add(feedback_mark_);
        add(feedback_edge_ids_);
        return total;
    }

    DirectedFeedbackArcResult
    compute_directed_feedback_arcs(const DirectedCsrView &graph,
                                   DirectedFeedbackArcWorkspace &workspace)
    {
        workspace.feedback_edge_ids_.clear();
        DirectedFeedbackArcAccess::validate(graph, workspace);
        if (graph.node_count == 0 || graph.edge_count == 0)
        {
            return DirectedFeedbackArcAccess::result(true, workspace);
        }

        DirectedFeedbackArcAccess::compute_sccs(graph, workspace);
        std::uint32_t cyclic_component = invalid_node;
        std::uint32_t cyclic_count = 0;
        for (std::uint32_t component = 0; component < workspace.component_cyclic_.size();
             ++component)
        {
            if (workspace.component_cyclic_[component] == 0)
                continue;
            cyclic_component = component;
            ++cyclic_count;
        }
        if (cyclic_count == 0)
        {
            return DirectedFeedbackArcAccess::result(true, workspace);
        }
        if (cyclic_count > 1)
        {
            return DirectedFeedbackArcAccess::result(false, workspace);
        }

        workspace.feedback_mark_.assign(checked_size(graph.edge_count, "feedback bitmap"), 0);
        DirectedFeedbackArcAccess::compact_component(graph, cyclic_component, workspace);
        DirectedFeedbackArcAccess::enumerate_in_cyclic_scc(workspace);

        workspace.feedback_edge_ids_.reserve(checked_size(graph.edge_count, "feedback result"));
        for (std::uint64_t edge = 0; edge < graph.edge_count; ++edge)
        {
            if (workspace.feedback_mark_[edge] != 0)
            {
                workspace.feedback_edge_ids_.push_back(edge);
            }
        }
        return DirectedFeedbackArcAccess::result(false, workspace);
    }

    // Finds feedback edges in a bidirected graph with no tips, so removing them leaves no cycle.
    namespace
    {

        template <class T>
        std::uint64_t vector_capacity_bytes(const std::vector<T> &values) noexcept
        {
            const std::uint64_t capacity = static_cast<std::uint64_t>(values.capacity());
            if (capacity > std::numeric_limits<std::uint64_t>::max() / sizeof(T))
            {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return capacity * sizeof(T);
        }

        void add_scratch(std::uint64_t &total, std::uint64_t amount) noexcept
        {
            if (amount > std::numeric_limits<std::uint64_t>::max() - total)
            {
                total = std::numeric_limits<std::uint64_t>::max();
            }
            else
            {
                total += amount;
            }
        }

    }

    void BidirectedFeedbackEdgeWorkspace::clear() noexcept
    {
        orientation_.clear();
        directed_.clear();
        offsets_.clear();
        cursor_.clear();
        targets_.clear();
        dense_edge_ids_.clear();
        feedback_edge_ids_.clear();
    }

    std::uint64_t BidirectedFeedbackEdgeWorkspace::scratch_bytes() const noexcept
    {
        std::uint64_t result = orientation_.scratch_bytes();
        add_scratch(result, static_cast<std::uint64_t>(directed_.scratch_bytes()));
        add_scratch(result, vector_capacity_bytes(offsets_));
        add_scratch(result, vector_capacity_bytes(cursor_));
        add_scratch(result, vector_capacity_bytes(targets_));
        add_scratch(result, vector_capacity_bytes(dense_edge_ids_));
        add_scratch(result, vector_capacity_bytes(feedback_edge_ids_));
        return result;
    }

    BidirectedFeedbackEdgeResult
    compute_tipless_bidirected_feedback_edges(const BidirectedGraphView &graph,
                                              BidirectedFeedbackEdgeWorkspace &workspace)
    {
        workspace.feedback_edge_ids_.clear();
        const BidirectedOrientationResult orientation =
            orient_bidirected_graph(graph, workspace.orientation_);

        for (std::uint32_t node = 0; node < graph.node_count; ++node)
        {
            if (orientation.incident_sign_masks[node] != 3u)
            {
                throw std::invalid_argument("bidirected feedback-edge input is not tipless");
            }
        }

        if (!orientation.switchable)
        {
            return {false, true, nullptr, 0u};
        }

        const std::size_t edges =
            detail::checked_column<std::uint64_t>(graph.edge_count, "dense edge column");
        workspace.offsets_.assign(
            detail::checked_size(static_cast<std::uint64_t>(graph.node_count) + 1u, "node rows"),
            0u);
        for (std::size_t edge = 0; edge < edges; ++edge)
        {
            ++workspace.offsets_[static_cast<std::size_t>(orientation.directed_sources[edge]) + 1u];
        }
        for (std::size_t node = 1; node < workspace.offsets_.size(); ++node)
        {
            workspace.offsets_[node] += workspace.offsets_[node - 1u];
        }
        workspace.cursor_ = workspace.offsets_;
        workspace.targets_.resize(edges);
        workspace.dense_edge_ids_.resize(edges);
        for (std::uint64_t edge = 0; edge < graph.edge_count; ++edge)
        {
            const std::uint32_t source = orientation.directed_sources[edge];
            const std::size_t slot = static_cast<std::size_t>(workspace.cursor_[source]++);
            workspace.targets_[slot] = orientation.directed_targets[edge];
            workspace.dense_edge_ids_[slot] = edge;
        }

        const DirectedCsrView directed{
            graph.node_count, graph.edge_count, workspace.offsets_.data(),
            workspace.targets_.empty() ? nullptr : workspace.targets_.data(),
            workspace.dense_edge_ids_.empty() ? nullptr : workspace.dense_edge_ids_.data()};
        const DirectedFeedbackArcResult feedback =
            compute_directed_feedback_arcs(directed, workspace.directed_);
        if (feedback.acyclic)
        {
            return {true, false, nullptr, 0u};
        }

        workspace.feedback_edge_ids_.reserve(
            detail::checked_column<std::uint64_t>(feedback.feedback_edge_count, "feedback result"));
        for (std::uint64_t index = 0; index < feedback.feedback_edge_count; ++index)
        {
            const std::uint64_t dense = feedback.feedback_edge_ids[static_cast<std::size_t>(index)];
            workspace.feedback_edge_ids_.push_back(graph.edge_at(dense).edge_id);
        }
        return {false, false,
                workspace.feedback_edge_ids_.empty() ? nullptr
                                                     : workspace.feedback_edge_ids_.data(),
                static_cast<std::uint64_t>(workspace.feedback_edge_ids_.size())};
    }

    // Orients a bidirected skeleton graph and checks that it has no cycle and exactly two tips, at the expected poles.
    namespace
    {

        void validate_graph(const BidirectedGraphView &graph)
        {
            if (graph.edge_count != 0 && graph.edges == nullptr &&
                (graph.indexed_edge == nullptr || graph.edge_context == nullptr))
            {
                throw std::invalid_argument("bidirected graph has edges but no edge column");
            }
            if (graph.edge_count > std::numeric_limits<std::uint64_t>::max() / 2u)
            {
                throw std::overflow_error("bidirected graph incidence count overflows");
            }
            (void)detail::checked_column<std::uint64_t>(
                static_cast<std::uint64_t>(graph.node_count) + 1u, "node rows");
            (void)detail::checked_column<std::uint64_t>(graph.edge_count * 2u, "incidence column");
            (void)detail::checked_column<std::uint32_t>(graph.edge_count, "directed columns");
            if (graph.edges != nullptr)
                (void)detail::checked_column<BidirectedEdge>(graph.edge_count, "AoS edge column");
            for (std::uint64_t index = 0; index < graph.edge_count; ++index)
            {
                const BidirectedEdge &edge = graph.edge_at(index);
                if (edge.first >= graph.node_count || edge.second >= graph.node_count ||
                    edge.first_sign > 1u || edge.second_sign > 1u)
                {
                    throw std::invalid_argument(
                        "bidirected graph edge has an invalid endpoint or sign");
                }
            }
        }

        std::uint8_t single_sign(std::uint8_t mask)
        {
            if (mask == 1u)
                return 0u;
            if (mask == 2u)
                return 1u;
            throw std::logic_error("bidirected tip has no unique sign");
        }

    }

    void BidirectedGraphWorkspace::clear() noexcept
    {
        offsets_.clear();
        cursor_.clear();
        incidence_edges_.clear();
        switches_.clear();
        incident_sign_masks_.clear();
        stack_.clear();
        directed_sources_.clear();
        directed_targets_.clear();
        indegree_.clear();
        queue_.clear();
    }

    std::uint64_t BidirectedGraphWorkspace::scratch_bytes() const noexcept
    {
        std::uint64_t result = 0u;
        add_scratch(result, vector_capacity_bytes(offsets_));
        add_scratch(result, vector_capacity_bytes(cursor_));
        add_scratch(result, vector_capacity_bytes(incidence_edges_));
        add_scratch(result, vector_capacity_bytes(switches_));
        add_scratch(result, vector_capacity_bytes(incident_sign_masks_));
        add_scratch(result, vector_capacity_bytes(stack_));
        add_scratch(result, vector_capacity_bytes(directed_sources_));
        add_scratch(result, vector_capacity_bytes(directed_targets_));
        add_scratch(result, vector_capacity_bytes(indegree_));
        add_scratch(result, vector_capacity_bytes(queue_));
        return result;
    }

    BidirectedOrientationResult orient_bidirected_graph(const BidirectedGraphView &graph,
                                                        BidirectedGraphWorkspace &workspace)
    {
        validate_graph(graph);
        const std::size_t nodes = detail::checked_size(graph.node_count, "node column");
        const std::size_t edges = detail::checked_size(graph.edge_count, "edge column");

        workspace.offsets_.assign(
            detail::checked_size(static_cast<std::uint64_t>(graph.node_count) + 1u, "node rows"),
            0u);
        workspace.incident_sign_masks_.assign(nodes, 0u);
        for (std::size_t index = 0; index < edges; ++index)
        {
            const BidirectedEdge edge = graph.edge_at(index);
            ++workspace.offsets_[static_cast<std::size_t>(edge.first) + 1u];
            ++workspace.offsets_[static_cast<std::size_t>(edge.second) + 1u];
            workspace.incident_sign_masks_[edge.first] |=
                static_cast<std::uint8_t>(1u << edge.first_sign);
            workspace.incident_sign_masks_[edge.second] |=
                static_cast<std::uint8_t>(1u << edge.second_sign);
        }
        for (std::size_t node = 1; node < workspace.offsets_.size(); ++node)
        {
            workspace.offsets_[node] += workspace.offsets_[node - 1u];
        }
        workspace.cursor_ = workspace.offsets_;
        workspace.incidence_edges_.resize(
            detail::checked_size(graph.edge_count * 2u, "incidence column"));
        for (std::uint64_t index = 0; index < graph.edge_count; ++index)
        {
            const BidirectedEdge &edge = graph.edge_at(index);
            workspace.incidence_edges_[static_cast<std::size_t>(workspace.cursor_[edge.first]++)] =
                index << 1u;
            workspace.incidence_edges_[static_cast<std::size_t>(workspace.cursor_[edge.second]++)] =
                (index << 1u) | 1u;
        }

        workspace.switches_.assign(nodes, static_cast<std::int8_t>(-1));
        workspace.stack_.clear();
        workspace.stack_.reserve(nodes);
        bool switchable = true;
        std::uint32_t components = 0;
        for (std::uint32_t seed = 0; seed < graph.node_count; ++seed)
        {
            if (workspace.switches_[seed] != -1)
                continue;
            ++components;
            workspace.switches_[seed] = 0;
            workspace.stack_.push_back(seed);
            while (!workspace.stack_.empty())
            {
                const std::uint32_t here = workspace.stack_.back();
                workspace.stack_.pop_back();
                const std::uint64_t begin = workspace.offsets_[here];
                const std::uint64_t end = workspace.offsets_[here + 1u];
                for (std::uint64_t at = begin; at < end; ++at)
                {
                    const std::uint64_t encoded =
                        workspace.incidence_edges_[static_cast<std::size_t>(at)];
                    const std::uint64_t edge_index = encoded >> 1u;
                    const bool at_second = (encoded & 1u) != 0u;
                    const BidirectedEdge &edge = graph.edge_at(edge_index);
                    const std::uint32_t other = at_second ? edge.first : edge.second;
                    const std::int8_t required =
                        static_cast<std::int8_t>(edge.first_sign ^ edge.second_sign ^ 1u);
                    const std::int8_t proposed =
                        static_cast<std::int8_t>(workspace.switches_[here] ^ required);
                    if (workspace.switches_[other] == -1)
                    {
                        workspace.switches_[other] = proposed;
                        workspace.stack_.push_back(other);
                    }
                    else if (workspace.switches_[other] != proposed)
                    {
                        switchable = false;
                    }
                }
            }
        }

        workspace.directed_sources_.clear();
        workspace.directed_targets_.clear();
        if (switchable)
        {
            workspace.directed_sources_.resize(edges);
            workspace.directed_targets_.resize(edges);
            for (std::size_t index = 0; index < edges; ++index)
            {
                const BidirectedEdge edge = graph.edge_at(index);
                const std::uint8_t first_sign =
                    static_cast<std::uint8_t>(edge.first_sign ^ workspace.switches_[edge.first]);
                const std::uint8_t second_sign =
                    static_cast<std::uint8_t>(edge.second_sign ^ workspace.switches_[edge.second]);
                if ((first_sign ^ second_sign) != 1u)
                {
                    throw std::logic_error("bidirected switching invariant was violated");
                }
                if (first_sign == 0u)
                {
                    workspace.directed_sources_[index] = edge.first;
                    workspace.directed_targets_[index] = edge.second;
                }
                else
                {
                    workspace.directed_sources_[index] = edge.second;
                    workspace.directed_targets_[index] = edge.first;
                }
            }
        }

        return {switchable, components,
                workspace.incident_sign_masks_.empty() ? nullptr
                                                       : workspace.incident_sign_masks_.data(),
                workspace.directed_sources_.empty() ? nullptr : workspace.directed_sources_.data(),
                workspace.directed_targets_.empty() ? nullptr : workspace.directed_targets_.data()};
    }

    BidirectedTwoTipResult analyze_bidirected_two_tip_acyclic(const BidirectedGraphView &graph,
                                                              std::uint32_t expected_first,
                                                              std::uint32_t expected_second,
                                                              BidirectedGraphWorkspace &workspace)
    {
        const bool no_expected =
            expected_first == bidirected_invalid_node && expected_second == bidirected_invalid_node;
        if (!no_expected &&
            (expected_first >= graph.node_count || expected_second >= graph.node_count ||
             expected_first == expected_second))
        {
            throw std::invalid_argument("bidirected two-tip query has invalid expected poles");
        }

        const BidirectedOrientationResult orientation = orient_bidirected_graph(graph, workspace);
        BidirectedTwoTipResult result;
        result.connected = graph.node_count != 0u && orientation.connected_component_count == 1u;
        result.exceptional_cycloid = !orientation.switchable;

        for (std::uint32_t node = 0; node < graph.node_count; ++node)
        {
            const std::uint8_t mask = orientation.incident_sign_masks[node];
            if (mask != 1u && mask != 2u)
                continue;
            const std::uint8_t sign = single_sign(mask);
            if (result.tip_count == 0u)
            {
                result.first_tip = node;
                result.first_tip_sign = sign;
            }
            else if (result.tip_count == 1u)
            {
                result.second_tip = node;
                result.second_tip_sign = sign;
            }
            ++result.tip_count;
        }

        if (!orientation.switchable)
            return result;

        const std::size_t nodes = detail::checked_size(graph.node_count, "node column");
        const std::size_t edges = detail::checked_size(graph.edge_count, "edge column");
        workspace.offsets_.assign(
            detail::checked_size(static_cast<std::uint64_t>(graph.node_count) + 1u, "node rows"),
            0u);
        workspace.indegree_.assign(nodes, 0u);
        for (std::size_t edge = 0; edge < edges; ++edge)
        {
            ++workspace.offsets_[static_cast<std::size_t>(orientation.directed_sources[edge]) + 1u];
            ++workspace.indegree_[orientation.directed_targets[edge]];
        }
        for (std::size_t node = 1; node < workspace.offsets_.size(); ++node)
        {
            workspace.offsets_[node] += workspace.offsets_[node - 1u];
        }
        workspace.cursor_ = workspace.offsets_;
        workspace.incidence_edges_.resize(edges);
        for (std::size_t edge = 0; edge < edges; ++edge)
        {
            const std::uint32_t source = orientation.directed_sources[edge];
            workspace.incidence_edges_[static_cast<std::size_t>(workspace.cursor_[source]++)] =
                edge;
        }

        workspace.queue_.clear();
        workspace.queue_.reserve(nodes);
        for (std::uint32_t node = 0; node < graph.node_count; ++node)
        {
            if (workspace.indegree_[node] == 0u)
            {
                workspace.queue_.push_back(node);
            }
        }
        std::size_t head = 0;
        std::uint32_t visited = 0;
        while (head < workspace.queue_.size())
        {
            const std::uint32_t node = workspace.queue_[head++];
            ++visited;
            const std::uint64_t begin = workspace.offsets_[node];
            const std::uint64_t end = workspace.offsets_[node + 1u];
            for (std::uint64_t at = begin; at < end; ++at)
            {
                const std::size_t edge = static_cast<std::size_t>(
                    workspace.incidence_edges_[static_cast<std::size_t>(at)]);
                const std::uint32_t target = orientation.directed_targets[edge];
                if (--workspace.indegree_[target] == 0u)
                {
                    workspace.queue_.push_back(target);
                }
            }
        }
        result.acyclic = visited == graph.node_count;

        if (result.tip_count != 2u)
            return result;
        if (no_expected)
        {
            result.has_expected_tips = true;
        }
        else if (result.first_tip == expected_second && result.second_tip == expected_first)
        {
            std::swap(result.first_tip, result.second_tip);
            std::swap(result.first_tip_sign, result.second_tip_sign);
            result.has_expected_tips = true;
        }
        else if (result.first_tip == expected_first && result.second_tip == expected_second)
        {
            result.has_expected_tips = true;
        }
        if (result.connected && result.acyclic && result.has_expected_tips)
        {
            result.reachability_mask = static_cast<std::uint8_t>(
                1u << (2u * result.first_tip_sign + result.second_tip_sign));
        }
        return result;
    }

}
