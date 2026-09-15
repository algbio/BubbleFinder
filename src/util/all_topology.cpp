// One pass over all blocks of an index that finds every bubble type at once, for the all command, with the
// metrics of each bubble.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "util/all_topology.hpp"
#include "util/haplobubble.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/spqr_partition_topology_overlay.hpp"
#include "util/spqr_topology_types.hpp"

// Runs all bubble searches (snarl, 2 separation pair, superbubble, ultrabubble) over the
// mapped index and collects the results.
namespace haplobubble::spqr_topology
{
    namespace
    {

        namespace spqrv = spqr_partition_index::spqr_view;
        namespace splitv = spqr_partition_index::split_view;
        namespace topov = spqr_partition_index::topology_view;

        struct EmptyCombinedState
        {
        };

        [[noreturn]] void fail(const char *detail)
        {
            throw std::runtime_error(
                std::string("invalid partitioned all-topology orchestration: ") + detail);
        }

        void checked_add(std::uint64_t &total, std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                throw std::overflow_error(detail);
            }
            total += value;
        }

        std::uint64_t checked_sum(std::uint64_t first, std::uint64_t second, const char *detail)
        {
            checked_add(first, second, detail);
            return first;
        }

        std::uint64_t checked_size(std::size_t value, const char *detail)
        {
            if constexpr (std::numeric_limits<std::size_t>::max() >
                          std::numeric_limits<std::uint64_t>::max())
            {
                if (value > std::numeric_limits<std::uint64_t>::max())
                {
                    throw std::overflow_error(detail);
                }
            }
            return static_cast<std::uint64_t>(value);
        }

        bool nontrivial_block(const topov::TopologyBlockRecord &block)
        {
            if (block.node_end < block.node_begin || block.input_edge_end < block.input_edge_begin)
            {
                fail("TOPOLOGY block range");
            }
            return block.node_end - block.node_begin >= 3u &&
                   block.input_edge_end - block.input_edge_begin >= 2u;
        }

        bool profile_owned_raw_block() noexcept
        {
            static const bool enabled = []
            {
                const char *value = std::getenv("BF_PROFILE_ALL_TOPOLOGY");
                return value != nullptr && value[0] != '\0' && value[0] != '0';
            }();
            return enabled;
        }

        bool profile_owned_raw_block_for(std::uint64_t global_block) noexcept
        {
            if (!profile_owned_raw_block())
                return false;
            struct TargetBlock
            {
                bool active = false;
                std::uint64_t value = 0u;
            };
            static const TargetBlock target = []
            {
                TargetBlock result;
                const char *value = std::getenv("BF_PROFILE_ALL_TOPOLOGY_BLOCK");
                if (value == nullptr || value[0] == '\0')
                    return result;
                char *end = nullptr;
                const unsigned long long parsed = std::strtoull(value, &end, 10);
                if (end != value && end != nullptr && *end == '\0')
                {
                    result.active = true;
                    result.value = static_cast<std::uint64_t>(parsed);
                }
                return result;
            }();
            return !target.active || target.value == global_block;
        }

        using ProfileClock = std::chrono::steady_clock;

        double elapsed_seconds(ProfileClock::time_point begin) noexcept
        {
            return std::chrono::duration<double>(ProfileClock::now() - begin).count();
        }

        void trace_owned_raw_block(std::uint64_t global_block, const char *phase, double seconds)
        {
            if (!profile_owned_raw_block_for(global_block))
                return;
            std::cerr << "[all-topology-profile] block=" << global_block << " phase=" << phase
                      << " seconds=" << seconds << '\n';
        }

        void trace_owned_raw_block_edge(std::uint64_t global_block, const char *phase,
                                        std::uint64_t call, std::uint32_t parent,
                                        std::uint32_t child, double seconds)
        {
            if (!profile_owned_raw_block_for(global_block))
                return;
            std::cerr << "[all-topology-profile] block=" << global_block << " phase=" << phase
                      << " call=" << call << " parent=" << parent << " child=" << child
                      << " seconds=" << seconds << '\n';
        }

        class CapturedSignedUltrabubbleSink final : public SignedRawUltrabubbleSink
        {
          public:
            explicit CapturedSignedUltrabubbleSink(
                std::vector<SignedRawUltrabubbleEvent> &events) noexcept
                : events_(events)
            {
            }

            void push(const SignedRawUltrabubbleEvent &event) override { events_.push_back(event); }

          private:
            std::vector<SignedRawUltrabubbleEvent> &events_;
        };

        class CapturedDirectedSuperbubbleSink final : public DirectedRawSuperbubbleSink
        {
          public:
            explicit CapturedDirectedSuperbubbleSink(
                std::vector<DirectedRawSuperbubbleEvent> &events) noexcept
                : events_(events)
            {
            }

            void push(const DirectedRawSuperbubbleEvent &event) override
            {
                events_.push_back(event);
            }

          private:
            std::vector<DirectedRawSuperbubbleEvent> &events_;
        };

        struct CapturedTwoSepShard
        {
            std::vector<CanonicalTwoSepOccurrence> pairs;
            std::vector<CanonicalTwoSepCliqueFactor> cliques;
        };

        class CapturedCanonicalTwoSepSink final : public CanonicalTwoSepSink
        {
          public:
            explicit CapturedCanonicalTwoSepSink(CapturedTwoSepShard &factors) noexcept
                : factors_(factors)
            {
            }

            void push(const CanonicalTwoSepOccurrence &occurrence) override
            {
                if (occurrence.key.lo >= occurrence.key.hi)
                {
                    fail("captured 2sep pair");
                }
                factors_.pairs.push_back(occurrence);
            }

            void push_clique(const CanonicalTwoSepCliqueView &clique) override
            {
                constexpr std::uint8_t two_sep_mask = static_cast<std::uint8_t>(TopologyTwoSep);
                const RawTopologyCliqueView raw{clique.endpoints,
                                                clique.endpoint_count,
                                                two_sep_mask,
                                                two_sep_mask,
                                                clique.block,
                                                clique.full_exclusions,
                                                clique.full_exclusion_count};
                if (!is_valid(raw))
                {
                    fail("captured 2sep clique");
                }
                CanonicalTwoSepCliqueFactor owned;
                owned.endpoints.assign(clique.endpoints, clique.endpoints + clique.endpoint_count);
                if (clique.full_exclusion_count != 0u)
                {
                    owned.full_exclusions.assign(clique.full_exclusions,
                                                 clique.full_exclusions +
                                                     clique.full_exclusion_count);
                }
                owned.block = clique.block;
                owned.tree_node = clique.tree_node;
                factors_.cliques.push_back(std::move(owned));
            }

          private:
            CapturedTwoSepShard &factors_;
        };

        struct CapturedTwoSepCounts
        {
            std::uint64_t pair_factors = 0u;
            std::uint64_t clique_factors = 0u;
            std::uint64_t clique_endpoints = 0u;
            std::uint64_t clique_exceptions = 0u;
        };

        CapturedTwoSepCounts
        validate_captured_two_sep(const std::vector<CapturedTwoSepShard> &shards)
        {
            constexpr std::uint8_t two_sep_mask = static_cast<std::uint8_t>(TopologyTwoSep);
            CapturedTwoSepCounts result;
            for (const CapturedTwoSepShard &shard : shards)
            {
                for (const CanonicalTwoSepOccurrence &occurrence : shard.pairs)
                {
                    if (occurrence.key.lo >= occurrence.key.hi)
                    {
                        fail("captured 2sep pair changed before flush");
                    }
                    checked_add(result.pair_factors, 1u, "captured 2sep pair counter overflow");
                }
                for (const CanonicalTwoSepCliqueFactor &factor : shard.cliques)
                {
                    const std::uint64_t endpoint_count =
                        checked_size(factor.endpoints.size(), "captured 2sep endpoint width");
                    const std::uint64_t exception_count = checked_size(
                        factor.full_exclusions.size(), "captured 2sep exclusion width");
                    const RawTopologyCliqueView raw{factor.endpoints.data(),
                                                    endpoint_count,
                                                    two_sep_mask,
                                                    two_sep_mask,
                                                    factor.block,
                                                    factor.full_exclusions.data(),
                                                    exception_count};
                    if (!is_valid(raw))
                    {
                        fail("captured 2sep clique changed before flush");
                    }
                    for (const RawTopologyCliqueException &exception : factor.full_exclusions)
                    {
                        if (effective_topology_mask(exception, two_sep_mask) != 0u ||
                            exception.nontrivial_topology_mask != 0u)
                        {
                            fail("captured 2sep exclusion is not full");
                        }
                    }
                    checked_add(result.clique_factors, 1u, "captured 2sep clique counter overflow");
                    checked_add(result.clique_endpoints, endpoint_count,
                                "captured 2sep endpoint counter overflow");
                    checked_add(result.clique_exceptions, exception_count,
                                "captured 2sep exclusion counter overflow");
                }
            }
            return result;
        }

        struct TwoSepArcSlot
        {
            CanonicalTwoSepKey key{};
            std::uint32_t parent = spqrv::invalid_id;
            std::uint32_t child_edge = spqrv::invalid_id;
            std::uint32_t parent_edge = spqrv::invalid_id;
            // bit 0 is child side counted and bit 1 is parent side counted, packed to keep 32 bytes
            std::uint8_t seen_mask = 0u;
        };
        static_assert(sizeof(TwoSepArcSlot) == 32u, "2sep per-tree-arc scratch must stay compact");

        void add_internal_factor_certificate(TwoSepInternalFactorCertificate &total,
                                             const TwoSepInternalFactorCertificate &value)
        {
            checked_add(total.s_nodes, value.s_nodes, "2sep S-node counter overflow");
            checked_add(total.p_nodes, value.p_nodes, "2sep P-node counter overflow");
            checked_add(total.r_nodes, value.r_nodes, "2sep R-node counter overflow");
            checked_add(total.p_pair_factors, value.p_pair_factors, "2sep P-pair counter overflow");
            checked_add(total.s_clique_factors, value.s_clique_factors,
                        "2sep S-clique counter overflow");
            checked_add(total.s_clique_endpoints, value.s_clique_endpoints,
                        "2sep S-clique endpoint counter overflow");
            checked_add(total.s_clique_exception_count, value.s_clique_exception_count,
                        "2sep S-clique exception counter overflow");
            checked_add(total.s_clique_full_exclusion_count, value.s_clique_full_exclusion_count,
                        "2sep S-clique full-exclusion counter overflow");
        }

        class TwoSepRerootPolicy
        {
          public:
            void prepare(const spqrv::BorrowedSpqrTree &tree,
                         const topov::MappedTopologyView &topology,
                         const topov::TopologyBlockRecord &block, const SpqrTraversalPlan &plan,
                         std::uint64_t raw_nodes, std::uint64_t global_block,
                         CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &internal_scratch,
                         bool separate_internal_factors = false)
            {
                if (!tree.valid() || !plan.bound_to(tree) || !topology.valid() || raw_nodes == 0u)
                {
                    fail("2sep policy binding");
                }
                if (tree.block() != block.block ||
                    tree.input_edge_count() != block.input_edge_end - block.input_edge_begin)
                {
                    fail("2sep SPQR/TOPOLOGY block binding");
                }
                tree_ = &tree;
                plan_ = &plan;
                sink_ = &sink;
                internal_scratch_ = &internal_scratch;
                separate_internal_factors_ = separate_internal_factors;
                block_ = global_block;
                raw_nodes_ = raw_nodes;
                projection_ =
                    make_outer_raw_projection(topology, block, raw_nodes, projection_storage_);
                fast_parent_edges_ = tree.has_transient_parent_edges();
                const char *slot_oracle = std::getenv("BF_DISABLE_DIRECT_TWOSEP_ARCS");
                direct_parent_edges_ =
                    fast_parent_edges_ && !(slot_oracle && slot_oracle[0] == '1');
                slots_.assign(direct_parent_edges_ ? 0u : tree.tree_node_count(), {});
                direct_seen_.assign(direct_parent_edges_ ? tree.tree_node_count() : 0u, 0u);
                if (fast_parent_edges_)
                {
                    real_seen_.clear();
                    real_incidences_ = tree.input_edge_count();
                }
                else
                {
                    real_seen_.assign(static_cast<std::size_t>(tree.input_edge_count()), 0u);
                    real_incidences_ = 0u;
                }
                virtual_incidences_ = 0u;
                reciprocal_pairs_ = 0u;
                emitted_ = 0u;
                internal_ = {};
                validated_ = false;
            }

            void postorder(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                           std::uint32_t tree_node)
            {
                require_binding(tree, plan);
                if (validated_)
                    fail("2sep postorder after validation");

                const spqrv::BorrowedSpqrSkeleton skeleton = tree.skeleton(tree_node);
                if (fast_parent_edges_)
                {
                    // Parent edges were checked when the tree was built, so reuse them with no rescan
                    if (tree_node != plan.root())
                    {
                        const std::uint32_t parent = plan.parent(tree_node);
                        const std::uint32_t child_edge = tree.transient_parent_edge(tree_node);
                        const std::uint32_t parent_edge =
                            tree.transient_parent_twin_edge(tree_node);
                        if (child_edge >= skeleton.edge_count() || !skeleton.is_virtual(child_edge))
                        {
                            fail("transient 2sep parent edge is not virtual");
                        }
                        const auto twin = skeleton.virtual_twin(child_edge);
                        if (tree.raw_parent(tree_node) != parent || twin.tree_node != parent ||
                            twin.edge_index != parent_edge)
                        {
                            fail("transient 2sep parent edge binding changed");
                        }
                        const auto poles = local_poles(skeleton, child_edge);
                        const auto key = project_key(poles.first, poles.second);
                        if (direct_parent_edges_)
                        {
                            // Parent edges can be read directly here, so only check for duplicates
                            auto &seen = direct_seen_.at(tree_node);
                            if (seen != 0u)
                                fail("duplicate transient 2sep tree slot");
                            seen = 1u;
                        }
                        else
                        {
                            TwoSepArcSlot &slot = slots_.at(tree_node);
                            if (slot.seen_mask != 0u)
                                fail("duplicate transient 2sep tree slot");
                            slot.key = key;
                            slot.parent = parent;
                            slot.child_edge = child_edge;
                            slot.parent_edge = parent_edge;
                            slot.seen_mask = 3u;
                        }
                        checked_add(virtual_incidences_, 2u, "2sep virtual incidence overflow");
                        checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                    }
                }
                else
                {
                    for (const std::uint32_t mapped : skeleton.mapping())
                    {
                        if (mapped >= projection_.block_nodes)
                        {
                            fail("SPQR mapping is outside TOPOLOGY block");
                        }
                    }

                    for (std::uint32_t local_edge = 0u; local_edge != skeleton.edge_count();
                         ++local_edge)
                    {
                        const auto &edge = skeleton.edge(local_edge);
                        if (!skeleton.is_virtual(local_edge))
                        {
                            if (edge.twin_tree_node != spqrv::invalid_id ||
                                edge.twin_edge_index != spqrv::invalid_id ||
                                edge.real_edge >= tree.input_edge_count() ||
                                (!tree.compact_backed() &&
                                 tree.edge_owner(edge.real_edge) != tree_node))
                            {
                                fail("real skeleton edge metadata");
                            }
                            std::uint8_t &seen =
                                real_seen_.at(static_cast<std::size_t>(edge.real_edge));
                            if (seen != 0u)
                                fail("duplicate real skeleton incidence");
                            seen = 1u;
                            checked_add(real_incidences_, 1u, "2sep real incidence overflow");
                            continue;
                        }

                        checked_add(virtual_incidences_, 1u, "2sep virtual incidence overflow");
                        const auto twin = skeleton.virtual_twin(local_edge);
                        if (twin.tree_node == tree_node)
                        {
                            fail("self virtual twin");
                        }
                        const auto arc = tree.arc_for_virtual(tree_node, local_edge);
                        const auto poles = local_poles(skeleton, local_edge);
                        const CanonicalTwoSepKey key = project_key(poles.first, poles.second);

                        TwoSepArcSlot &slot = slots_.at(arc.child);
                        if (tree_node == arc.child)
                        {
                            if ((slot.seen_mask & 1u) != 0u ||
                                tree.raw_parent(arc.child) != arc.parent ||
                                twin.tree_node != arc.parent)
                            {
                                fail("duplicate or invalid child virtual edge");
                            }
                            slot.key = key;
                            slot.parent = arc.parent;
                            slot.child_edge = local_edge;
                            slot.parent_edge = twin.edge_index;
                            slot.seen_mask = static_cast<std::uint8_t>(slot.seen_mask | 1u);
                        }
                        else if (tree_node == arc.parent)
                        {
                            if ((slot.seen_mask & 1u) == 0u || (slot.seen_mask & 2u) != 0u ||
                                slot.parent != arc.parent || slot.parent_edge != local_edge ||
                                slot.child_edge != twin.edge_index || slot.key != key)
                            {
                                fail("virtual twins disagree on mapped poles");
                            }
                            slot.seen_mask = static_cast<std::uint8_t>(slot.seen_mask | 2u);
                            checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                        }
                        else
                        {
                            fail("virtual edge is not a tree arc");
                        }
                    }
                }

                if (sink_ == nullptr || internal_scratch_ == nullptr)
                {
                    fail("2sep internal factor sink or scratch");
                }
                if (!separate_internal_factors_)
                {
                    add_internal_factor_certificate(
                        internal_, emit_internal_two_sep_factor(tree.node_type(tree_node), skeleton,
                                                                tree_node, projection_, block_,
                                                                *sink_, *internal_scratch_));
                }
            }

            TwoSepInternalFactorCertificate
            emit_separate_internal_factors(const spqrv::BorrowedSpqrTree &tree,
                                           const SpqrTraversalPlan &plan,
                                           CanonicalTwoSepSink &sink) const
            {
                require_binding(tree, plan);
                if (!separate_internal_factors_ || tree.compact_backed())
                    fail("separate 2sep factors require immutable columns");
                // The tree data is read only. Scratch, counters and output belong to this thread
                TwoSepInternalFactorScratch scratch;
                TwoSepInternalFactorCertificate result;
                for (auto node : plan.postorder())
                {
                    add_internal_factor_certificate(
                        result,
                        emit_internal_two_sep_factor(tree.node_type(node), tree.skeleton(node),
                                                     node, projection_, block_, sink, scratch));
                }
                return result;
            }

            void supply_internal_certificate(const TwoSepInternalFactorCertificate &value)
            {
                if (!separate_internal_factors_ || validated_)
                    fail("2sep internal certificate supplied outside its barrier");
                internal_ = value;
            }

            void begin_reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                              std::uint32_t root)
            {
                require_binding(tree, plan);
                if (validated_ || root != plan.root())
                {
                    fail("2sep reroot began twice or at wrong root");
                }
                const std::uint64_t expected =
                    static_cast<std::uint64_t>(tree.tree_node_count()) - 1u;
                std::uint64_t typed_nodes = checked_sum(internal_.s_nodes, internal_.p_nodes,
                                                        "2sep typed node counter overflow");
                checked_add(typed_nodes, internal_.r_nodes, "2sep typed node counter overflow");
                if (typed_nodes != tree.tree_node_count() ||
                    internal_.p_pair_factors != internal_.p_nodes ||
                    internal_.s_clique_factors != internal_.s_nodes ||
                    internal_.s_clique_exception_count > internal_.s_clique_endpoints ||
                    internal_.s_clique_exception_count != internal_.s_clique_full_exclusion_count)
                {
                    fail("2sep internal factor certificate");
                }
                if (virtual_incidences_ != expected * 2u || reciprocal_pairs_ != expected)
                {
                    fail("SPQR tree does not have one virtual pair per tree edge");
                }
                for (std::uint32_t node = 0u; node != tree.tree_node_count(); ++node)
                {
                    if (node == root)
                        continue;
                    if (direct_parent_edges_)
                    {
                        if (direct_seen_.at(node) != 1u ||
                            tree.raw_parent(node) != plan.parent(node))
                            fail("SPQR tree edge lacks its virtual pair");
                        continue;
                    }
                    const TwoSepArcSlot &slot = slots_.at(node);
                    if (slot.seen_mask != 3u || slot.parent != plan.parent(node))
                    {
                        fail("SPQR tree edge lacks its virtual pair");
                    }
                }
                if (!fast_parent_edges_)
                {
                    for (std::uint64_t edge = 0u; edge != tree.input_edge_count(); ++edge)
                    {
                        const bool seen = real_seen_.at(static_cast<std::size_t>(edge)) != 0u;
                        if (tree.compact_backed())
                        {
                            if (!seen)
                                fail("compact SPQR real-edge owner coverage");
                        }
                        else
                        {
                            const std::uint32_t owner = tree.edge_owner(edge);
                            if ((owner == spqrv::invalid_id) == seen)
                            {
                                fail("SPQR real-edge owner coverage");
                            }
                        }
                    }
                }
                validated_ = true;
            }

            void reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                        std::uint32_t parent, std::uint32_t child)
            {
                require_binding(tree, plan);
                if (!validated_ || sink_ == nullptr || plan.parent(child) != parent)
                {
                    fail("2sep reroot binding");
                }
                CanonicalTwoSepOccurrence occurrence;
                if (direct_parent_edges_)
                {
                    if (direct_seen_.at(child) != 1u)
                        fail("2sep reroot slot");
                    occurrence.child_edge_index = tree.transient_parent_edge(child);
                    occurrence.parent_edge_index = tree.transient_parent_twin_edge(child);
                    const auto poles =
                        local_poles(tree.skeleton(child), occurrence.child_edge_index);
                    occurrence.key = project_key(poles.first, poles.second);
                }
                else
                {
                    const TwoSepArcSlot &slot = slots_.at(child);
                    if (slot.seen_mask != 3u || slot.parent != parent)
                        fail("2sep reroot slot");
                    occurrence.key = slot.key;
                    occurrence.child_edge_index = slot.child_edge;
                    occurrence.parent_edge_index = slot.parent_edge;
                }
                occurrence.block = block_;
                occurrence.child_tree_node = child;
                occurrence.parent_tree_node = parent;
                sink_->push(occurrence);
                checked_add(emitted_, 1u, "2sep emitted counter overflow");
            }

            TwoSepBlockCertificate finish() const
            {
                if (!validated_ || tree_ == nullptr || plan_ == nullptr ||
                    emitted_ != plan_->tree_arc_count())
                {
                    fail("incomplete fused 2sep traversal");
                }
                TwoSepBlockCertificate result;
                result.block = block_;
                result.tree_nodes = tree_->tree_node_count();
                result.expected_tree_edges = plan_->tree_arc_count();
                result.real_incidences = real_incidences_;
                result.virtual_incidences = virtual_incidences_;
                result.reciprocal_pairs = reciprocal_pairs_;
                result.emitted_occurrences = emitted_;
                result.s_nodes = internal_.s_nodes;
                result.p_nodes = internal_.p_nodes;
                result.r_nodes = internal_.r_nodes;
                result.p_pair_factors = internal_.p_pair_factors;
                result.s_clique_factors = internal_.s_clique_factors;
                result.s_clique_endpoints = internal_.s_clique_endpoints;
                result.s_clique_exception_count = internal_.s_clique_exception_count;
                result.s_clique_full_exclusion_count = internal_.s_clique_full_exclusion_count;
                return result;
            }

            void release_completed_scratch()
            {
                if (!validated_ || !plan_ || emitted_ != plan_->tree_arc_count())
                    fail("2sep scratch released before completion");
                std::vector<TwoSepArcSlot>().swap(slots_);
                std::vector<std::uint8_t>().swap(direct_seen_);
                std::vector<std::uint8_t>().swap(real_seen_);
            }

            std::uint64_t scratch_bytes() const
            {
                const std::uint64_t slot_capacity =
                    checked_size(slots_.capacity(), "2sep slot capacity") * sizeof(TwoSepArcSlot);
                const std::uint64_t real_capacity =
                    checked_size(real_seen_.capacity(), "2sep real capacity");
                return checked_sum(
                    checked_sum(slot_capacity, real_capacity, "2sep scratch overflow"),
                    direct_seen_.capacity(), "2sep scratch overflow");
            }

          private:
            bool separate_internal_factors_ = false;
            std::pair<std::uint32_t, std::uint32_t>
            local_poles(const spqrv::BorrowedSpqrSkeleton &skeleton, std::uint32_t local_edge) const
            {
                const auto &edge = skeleton.edge(local_edge);
                std::uint32_t first = skeleton.original(edge.source);
                std::uint32_t second = skeleton.original(edge.target);
                if (second < first)
                    std::swap(first, second);
                return {first, second};
            }

            CanonicalTwoSepKey project_key(std::uint32_t first_pole,
                                           std::uint32_t second_pole) const
            {
                if (first_pole >= projection_.block_nodes || second_pole >= projection_.block_nodes)
                {
                    fail("2sep pole is outside block");
                }
                const std::uint64_t first =
                    projection_.to_raw_global(projection_.state, first_pole);
                const std::uint64_t second =
                    projection_.to_raw_global(projection_.state, second_pole);
                if (first >= raw_nodes_ || second >= raw_nodes_ ||
                    projection_.invalid_raw(projection_.state, first) ||
                    projection_.invalid_raw(projection_.state, second) || first == second)
                {
                    fail("2sep raw pole projection");
                }
                return first < second ? CanonicalTwoSepKey{first, second}
                                      : CanonicalTwoSepKey{second, first};
            }

            void require_binding(const spqrv::BorrowedSpqrTree &tree,
                                 const SpqrTraversalPlan &plan) const
            {
                if (tree_ != &tree || plan_ != &plan || !plan.bound_to(tree))
                {
                    fail("2sep traversal binding changed");
                }
            }

            const spqrv::BorrowedSpqrTree *tree_ = nullptr;
            const SpqrTraversalPlan *plan_ = nullptr;
            CanonicalTwoSepSink *sink_ = nullptr;
            TwoSepInternalFactorScratch *internal_scratch_ = nullptr;
            TwoSepInternalFactorCertificate internal_{};
            std::uint64_t block_ = 0u;
            std::uint64_t raw_nodes_ = 0u;
            OuterProjectionStorage projection_storage_{};
            TwoSepNodeProjection projection_{};
            std::vector<TwoSepArcSlot> slots_;
            std::vector<std::uint8_t> direct_seen_;
            std::vector<std::uint8_t> real_seen_;
            std::uint64_t real_incidences_ = 0u;
            std::uint64_t virtual_incidences_ = 0u;
            std::uint64_t reciprocal_pairs_ = 0u;
            std::uint64_t emitted_ = 0u;
            bool fast_parent_edges_ = false;
            bool direct_parent_edges_ = false;
            bool validated_ = false;
        };

        class RawCombinedPolicy
        {
          public:
            RawCombinedPolicy(TwoSepRerootPolicy *two_sep, SnarlRerootPolicy *snarl,
                              UltrabubblePolicy *ultrabubble, bool count_ultrabubble_factors,
                              std::uint64_t global_block) noexcept
                : two_sep_(two_sep), snarl_(snarl), ultrabubble_(ultrabubble),
                  count_ultrabubble_factors_(count_ultrabubble_factors), global_block_(global_block)
            {
            }

            void postorder(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                           std::uint32_t node, SpqrRerootWorkspace<EmptyCombinedState> &,
                           RawTopologySink &sink)
            {
                const bool profile = profile_owned_raw_block_for(global_block_);
                if (!profile)
                {
                    if (two_sep_)
                        two_sep_->postorder(tree, plan, node);
                    if (snarl_)
                        snarl_->postorder(tree, plan, node, sink);
                    if (ultrabubble_)
                    {
                        if (count_ultrabubble_factors_)
                        {
                            CountingRawTopologySink counted(sink);
                            ultrabubble_->postorder(tree, plan, node, counted);
                            record_ultrabubble(counted);
                        }
                        else
                            ultrabubble_->postorder(tree, plan, node, sink);
                    }
                    return;
                }
                if (two_sep_ != nullptr)
                {
                    const auto begin = ProfileClock::now();
                    two_sep_->postorder(tree, plan, node);
                    if (profile)
                    {
                        postorder_two_sep_seconds_ += elapsed_seconds(begin);
                    }
                }
                if (snarl_ != nullptr)
                {
                    const auto begin = ProfileClock::now();
                    snarl_->postorder(tree, plan, node, sink);
                    if (profile)
                    {
                        postorder_snarl_seconds_ += elapsed_seconds(begin);
                    }
                }
                if (ultrabubble_ != nullptr)
                {
                    const auto begin = ProfileClock::now();
                    if (!count_ultrabubble_factors_)
                    {
                        ultrabubble_->postorder(tree, plan, node, sink);
                        if (profile)
                        {
                            postorder_ultrabubble_seconds_ += elapsed_seconds(begin);
                        }
                        return;
                    }
                    CountingRawTopologySink counted_sink(sink);
                    ultrabubble_->postorder(tree, plan, node, counted_sink);
                    if (profile)
                    {
                        postorder_ultrabubble_seconds_ += elapsed_seconds(begin);
                    }
                    record_ultrabubble(counted_sink);
                }
            }

            void begin_reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                              std::uint32_t root, SpqrRerootWorkspace<EmptyCombinedState> &,
                              RawTopologySink &sink)
            {
                const bool profile = profile_owned_raw_block_for(global_block_);
                if (!profile)
                {
                    if (two_sep_)
                        two_sep_->begin_reroot(tree, plan, root);
                    if (snarl_)
                        snarl_->begin_reroot(tree, plan, root, sink);
                    if (ultrabubble_)
                    {
                        if (count_ultrabubble_factors_)
                        {
                            CountingRawTopologySink counted(sink);
                            ultrabubble_->begin_reroot(tree, plan, root, counted);
                            record_ultrabubble(counted);
                        }
                        else
                            ultrabubble_->begin_reroot(tree, plan, root, sink);
                    }
                    return;
                }
                if (two_sep_ != nullptr)
                {
                    const auto begin = ProfileClock::now();
                    two_sep_->begin_reroot(tree, plan, root);
                    if (profile)
                    {
                        begin_two_sep_seconds_ += elapsed_seconds(begin);
                    }
                }
                if (snarl_ != nullptr)
                {
                    const auto begin = ProfileClock::now();
                    snarl_->begin_reroot(tree, plan, root, sink);
                    if (profile)
                    {
                        begin_snarl_seconds_ += elapsed_seconds(begin);
                    }
                }
                if (ultrabubble_ != nullptr)
                {
                    const auto begin = ProfileClock::now();
                    if (!count_ultrabubble_factors_)
                    {
                        ultrabubble_->begin_reroot(tree, plan, root, sink);
                        if (profile)
                        {
                            begin_ultrabubble_seconds_ += elapsed_seconds(begin);
                        }
                        return;
                    }
                    CountingRawTopologySink counted_sink(sink);
                    ultrabubble_->begin_reroot(tree, plan, root, counted_sink);
                    if (profile)
                    {
                        begin_ultrabubble_seconds_ += elapsed_seconds(begin);
                    }
                    record_ultrabubble(counted_sink);
                }
            }

            void reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                        std::uint32_t parent, std::uint32_t child,
                        SpqrRerootWorkspace<EmptyCombinedState> &, RawTopologySink &sink)
            {
                if (!profile_owned_raw_block_for(global_block_))
                {
                    if (two_sep_)
                        two_sep_->reroot(tree, plan, parent, child);
                    if (snarl_)
                        snarl_->reroot(tree, plan, parent, child, sink);
                    if (ultrabubble_)
                    {
                        if (count_ultrabubble_factors_)
                        {
                            CountingRawTopologySink counted(sink);
                            ultrabubble_->reroot(tree, plan, parent, child, counted);
                            record_ultrabubble(counted);
                        }
                        else
                            ultrabubble_->reroot(tree, plan, parent, child, sink);
                    }
                    return;
                }
                const std::uint64_t call = reroot_calls_++;
                const bool trace_detail = profile_owned_raw_block_for(global_block_) &&
                                          plan.tree_node_count() >= 1000000u && call < 16u;
                if (trace_detail)
                {
                    trace_owned_raw_block_edge(global_block_, "reroot_enter", call, parent, child,
                                               0.0);
                }
                if (two_sep_ != nullptr)
                {
                    const auto phase_begin = ProfileClock::now();
                    two_sep_->reroot(tree, plan, parent, child);
                    const double seconds = elapsed_seconds(phase_begin);
                    if (profile_owned_raw_block_for(global_block_))
                    {
                        reroot_two_sep_seconds_ += seconds;
                    }
                    if (trace_detail || seconds >= 1.0)
                    {
                        trace_owned_raw_block_edge(global_block_, "reroot_two_sep", call, parent,
                                                   child, seconds);
                    }
                }
                if (snarl_ != nullptr)
                {
                    const auto phase_begin = ProfileClock::now();
                    snarl_->reroot(tree, plan, parent, child, sink);
                    const double seconds = elapsed_seconds(phase_begin);
                    if (profile_owned_raw_block_for(global_block_))
                    {
                        reroot_snarl_seconds_ += seconds;
                    }
                    if (trace_detail || seconds >= 1.0)
                    {
                        trace_owned_raw_block_edge(global_block_, "reroot_snarl", call, parent,
                                                   child, seconds);
                    }
                }
                if (ultrabubble_ != nullptr)
                {
                    const auto phase_begin = ProfileClock::now();
                    if (!count_ultrabubble_factors_)
                    {
                        ultrabubble_->reroot(tree, plan, parent, child, sink);
                        const double seconds = elapsed_seconds(phase_begin);
                        if (profile_owned_raw_block_for(global_block_))
                        {
                            reroot_ultrabubble_seconds_ += seconds;
                        }
                        if (trace_detail || seconds >= 1.0)
                        {
                            trace_owned_raw_block_edge(global_block_, "reroot_ultrabubble", call,
                                                       parent, child, seconds);
                        }
                        return;
                    }
                    CountingRawTopologySink counted_sink(sink);
                    ultrabubble_->reroot(tree, plan, parent, child, counted_sink);
                    const double seconds = elapsed_seconds(phase_begin);
                    if (profile_owned_raw_block_for(global_block_))
                    {
                        reroot_ultrabubble_seconds_ += seconds;
                    }
                    if (trace_detail || seconds >= 1.0)
                    {
                        trace_owned_raw_block_edge(global_block_, "reroot_ultrabubble", call,
                                                   parent, child, seconds);
                    }
                    record_ultrabubble(counted_sink);
                }
            }

            std::uint64_t ultrabubble_pair_factors() const noexcept
            {
                return ultrabubble_pair_factors_;
            }

            void trace_policy_totals() const
            {
                if (!profile_owned_raw_block_for(global_block_))
                    return;
                std::cerr << "[all-topology-profile] block=" << global_block_
                          << " phase=policy_totals"
                          << " postorder_two_sep=" << postorder_two_sep_seconds_
                          << " postorder_snarl=" << postorder_snarl_seconds_
                          << " postorder_ultrabubble=" << postorder_ultrabubble_seconds_
                          << " begin_two_sep=" << begin_two_sep_seconds_
                          << " begin_snarl=" << begin_snarl_seconds_
                          << " begin_ultrabubble=" << begin_ultrabubble_seconds_
                          << " reroot_two_sep=" << reroot_two_sep_seconds_
                          << " reroot_snarl=" << reroot_snarl_seconds_
                          << " reroot_ultrabubble=" << reroot_ultrabubble_seconds_ << '\n';
            }

          private:
            void record_ultrabubble(const CountingRawTopologySink &counted)
            {
                if (counted.clique_factors() != 0u || counted.clique_endpoints() != 0u ||
                    counted.clique_exceptions() != 0u)
                {
                    fail("ultrabubble emitted a non-pair factor");
                }
                checked_add(ultrabubble_pair_factors_, counted.pair_factors(),
                            "ultrabubble accepted-pair counter overflow");
            }

            TwoSepRerootPolicy *two_sep_ = nullptr;
            SnarlRerootPolicy *snarl_ = nullptr;
            UltrabubblePolicy *ultrabubble_ = nullptr;
            bool count_ultrabubble_factors_ = false;
            std::uint64_t global_block_ = 0u;
            std::uint64_t ultrabubble_pair_factors_ = 0u;
            std::uint64_t reroot_calls_ = 0u;
            double postorder_two_sep_seconds_ = 0.0;
            double postorder_snarl_seconds_ = 0.0;
            double postorder_ultrabubble_seconds_ = 0.0;
            double begin_two_sep_seconds_ = 0.0;
            double begin_snarl_seconds_ = 0.0;
            double begin_ultrabubble_seconds_ = 0.0;
            double reroot_two_sep_seconds_ = 0.0;
            double reroot_snarl_seconds_ = 0.0;
            double reroot_ultrabubble_seconds_ = 0.0;
        };

        struct WorkerPersistent
        {
            SnarlWorkspace snarl;
            UltrabubbleBlockWorkspace ultrabubble;
            SuperbubbleWorkspace superbubble;
            TwoSepInternalFactorScratch two_sep_internal;
            AllTopologyMetrics metrics{};
            TwoSepFactorCertificate two_sep{};
            SpqrTopologyCertificate raw_trees{};
            SpqrTopologyCertificate split_trees{};
            SpqrTopologyCertificate non_tree{};
            std::uint64_t accepted_ultrabubble_events = 0u;
            std::uint64_t accepted_superbubble_events = 0u;

            void reset_counters()
            {
                metrics = {};
                two_sep = {};
                raw_trees = {};
                split_trees = {};
                non_tree = {};
                accepted_ultrabubble_events = 0u;
                accepted_superbubble_events = 0u;
            }

            std::uint64_t scratch_bytes() const
            {
                std::uint64_t total = snarl.scratch_bytes();
                checked_add(total, ultrabubble.scratch_bytes(),
                            "worker ultrabubble scratch overflow");
                checked_add(
                    total,
                    checked_size(superbubble.scratch_bytes(), "worker superbubble scratch width"),
                    "worker superbubble scratch overflow");
                checked_add(total, two_sep_internal.scratch_bytes(),
                            "worker 2sep internal scratch overflow");
                return total;
            }
        };

        struct BoundShard
        {
            spqr_partition_index::MappedPartitionViews::ShardViews raw;
            splitv::SplitView split;
            std::uint64_t global_block_begin = 0u;
            std::uint64_t global_component_begin = 0u;
        };

        void validate_source_profile(const spqr_partition_index::MappedPartitionViews &mapped)
        {
            bool saw_profile = false;
            for (const auto &section : mapped.index().sections())
            {
                if (section.descriptor.type == spqr_partition_index::graph_profile_section_type)
                {
                    if (saw_profile)
                        fail("duplicate graph profile");
                    saw_profile = true;
                    const auto payload = mapped.index().section_payload(section);
                    if (payload.size != 3u || payload.data == nullptr ||
                        std::memcmp(payload.data, "raw", 3u) != 0)
                    {
                        fail("all requires raw graph profile");
                    }
                }
                if (section.descriptor.type == spqr_partition_index::oriented_shards_section_type)
                {
                    fail("all does not accept oriented shard selection");
                }
            }
        }

        std::vector<BoundShard>
        bind_all_shards_once(const spqr_partition_index::MappedPartitionViews &mapped,
                             std::uint64_t raw_nodes, AllTopologyCertificate &certificate,
                             bool split_requested)
        {
            validate_source_profile(mapped);
            std::vector<BoundShard> result;
            result.reserve(static_cast<std::size_t>(mapped.shard_count()));
            std::uint64_t block_prefix = 0u;
            std::uint64_t component_prefix = 0u;
            std::uint64_t split_components = 0u;
            std::uint64_t split_blocks = 0u;
            spqr_partition_index::detail::MappingUniquenessWorkspace mapping_seen;

            for (std::uint64_t shard_index = 0u; shard_index != mapped.shard_count(); ++shard_index)
            {
                BoundShard bound;
                bound.raw = mapped.bind_shard(shard_index);
                if (!bound.raw.valid())
                    fail("raw shard binding");
                const auto &descriptor = bound.raw.shard->descriptor;
                const auto &topology_header = bound.raw.topology.header();
                if (topology_header.shard_index != shard_index ||
                    topology_header.node_count != descriptor.counts.nodes ||
                    topology_header.edge_count != descriptor.counts.edges ||
                    topology_header.component_count != descriptor.counts.components ||
                    topology_header.block_count != descriptor.counts.blocks ||
                    bound.raw.spqr.tree_blocks().size != descriptor.counts.blocks ||
                    bound.raw.spqr.header().tree_block_count != descriptor.counts.blocks)
                {
                    fail("raw shard catalogue");
                }
                const auto topology_nodes = bound.raw.topology.nodes();
                const auto topology_components = bound.raw.topology.components();
                const auto topology_blocks = bound.raw.topology.blocks();
                if (topology_nodes.size != topology_header.node_count ||
                    topology_components.size != topology_header.component_count ||
                    topology_blocks.size != topology_header.block_count)
                {
                    fail("raw shard column widths");
                }
                const bool identity_mapping = bound.raw.shard->identity_mapping;
                if (identity_mapping)
                {
                    if (topology_nodes.size > raw_nodes)
                    {
                        fail("raw identity shard mapping is outside global graph");
                    }
                }
                else
                {
                    mapping_seen.reset(topology_nodes.size, raw_nodes);
                }
                for (std::uint64_t local = 0u; local != topology_nodes.size; ++local)
                {
                    const std::uint64_t global = bound.raw.topology.global_node(local);
                    if (global >= raw_nodes)
                    {
                        fail("raw shard mapping is outside global graph");
                    }
                    if (!identity_mapping && !mapping_seen.insert(global))
                    {
                        fail("raw shard mapping is not injective");
                    }
                }

                if (split_requested)
                {
                    bound.split = splitv::bind_dir_spqr_for_shard(
                        mapped.index(), shard_index, bound.raw.topology,
                        splitv::GraphProfile::oriented_bidirected, false);
                }
                bound.global_block_begin = block_prefix;
                bound.global_component_begin = component_prefix;
                checked_add(block_prefix, descriptor.counts.blocks,
                            "global raw block prefix overflow");
                checked_add(component_prefix, descriptor.counts.components,
                            "global raw component prefix overflow");
                if (split_requested)
                {
                    checked_add(split_components, bound.split.header().component_count,
                                "split component counter overflow");
                    checked_add(split_blocks, bound.split.header().block_count,
                                "split block counter overflow");
                }
                result.push_back(std::move(bound));
            }

            if (static_cast<std::uint64_t>(result.size()) != mapped.shard_count())
            {
                fail("raw strict shard coverage");
            }

            const auto &global = mapped.index().global_counts();
            if (block_prefix != global.blocks || component_prefix > global.components)
            {
                fail("outer-v4 global catalogue counts");
            }
            certificate.shards = mapped.shard_count();
            certificate.raw_components = component_prefix;
            certificate.raw_blocks = block_prefix;
            certificate.split_components = split_components;
            certificate.split_blocks = split_blocks;
            return result;
        }

        class WorkspaceUseGuard
        {
          public:
            WorkspaceUseGuard(bool &active, std::mutex &mutex) : active_(active), mutex_(mutex)
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                if (active_)
                {
                    throw std::logic_error("all-topology workspace is already active");
                }
                active_ = true;
            }

            ~WorkspaceUseGuard()
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                active_ = false;
            }

          private:
            bool &active_;
            std::mutex &mutex_;
        };

    }

    struct OwnedRawTopologyWorkspace::Impl
    {
        SnarlWorkspace snarl;
        UltrabubbleBlockWorkspace ultrabubble;
        TwoSepInternalFactorScratch two_sep_internal;
        SpqrRerootWorkspace<EmptyCombinedState> reroot;
    };

    OwnedRawTopologyWorkspace::OwnedRawTopologyWorkspace() : impl_(std::make_unique<Impl>()) {}

    OwnedRawTopologyWorkspace::~OwnedRawTopologyWorkspace() = default;
    OwnedRawTopologyWorkspace::OwnedRawTopologyWorkspace(OwnedRawTopologyWorkspace &&) noexcept =
        default;
    OwnedRawTopologyWorkspace &
    OwnedRawTopologyWorkspace::operator=(OwnedRawTopologyWorkspace &&) noexcept = default;

    std::uint64_t OwnedRawTopologyWorkspace::scratch_bytes() const noexcept
    {
        if (impl_ == nullptr)
            return 0u;
        std::uint64_t total = impl_->snarl.scratch_bytes();
        const auto saturating_add = [&total](std::uint64_t value) noexcept
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - total)
            {
                total = std::numeric_limits<std::uint64_t>::max();
            }
            else
            {
                total += value;
            }
        };
        saturating_add(impl_->ultrabubble.scratch_bytes());
        saturating_add(impl_->two_sep_internal.scratch_bytes());
        saturating_add(static_cast<std::uint64_t>(impl_->reroot.capacity()));
        return total;
    }

    OwnedRawComponentCertificate
    emit_owned_cut_snarl_component(const topov::MappedTopologyView &topology,
                                   const topov::TopologyComponentRecord &component,
                                   std::uint64_t global_component,
                                   OwnedRawTopologyWorkspace &workspace, RawTopologySink &output)
    {
        if (workspace.impl_ == nullptr)
        {
            fail("moved-from owned raw topology workspace");
        }
        OwnedRawComponentCertificate result;
        result.global_component = global_component;
        result.cut = emit_cut_snarl_factors(topology, component, global_component,
                                            workspace.impl_->snarl, output);
        if (result.runner_version != owned_raw_topology_runner_version || result.reserved != 0u ||
            result.cut.certificate_version != spqr_topology_certificate_version ||
            result.cut.trees != 0u || result.cut.tree_nodes != 0u || result.cut.tree_arcs != 0u ||
            result.cut.postorder_visits != 0u || result.cut.preorder_visits != 0u ||
            result.cut.reroot_edges != 0u)
        {
            fail("owned raw CUT certificate");
        }
        return result;
    }

    OwnedRawBlockCertificate run_owned_combined_raw_block(
        const spqrv::BorrowedSpqrTree *tree, const topov::MappedTopologyView &topology,
        const topov::TopologyBlockRecord &block, std::uint64_t raw_node_count,
        std::uint64_t global_block, OwnedRawTopologyWorkspace &workspace,
        CanonicalTwoSepSink &two_sep_output, RawTopologySink &topology_output,
        SignedRawUltrabubbleSink *ultrabubble_output)
    {
        if (workspace.impl_ == nullptr)
        {
            fail("moved-from owned raw topology workspace");
        }
        if (!topology.valid() || raw_node_count == 0u)
        {
            fail("owned raw block binding");
        }

        OwnedRawBlockCertificate result;
        result.global_block = global_block;
        result.two_sep.block = global_block;
        const bool nontrivial = nontrivial_block(block);
        if (tree == nullptr)
        {
            if (nontrivial)
            {
                fail("nontrivial owned raw block lacks SPQR tree");
            }
            result.non_tree = run_non_tree_ultrabubble_kernel(
                topology, block, workspace.impl_->ultrabubble, topology_output, ultrabubble_output);
            if (ultrabubble_output != nullptr)
            {
                result.accepted_ultrabubble_events = result.non_tree.pair_factors;
            }
            if (result.non_tree.certificate_version != spqr_topology_certificate_version ||
                result.non_tree.trees != 0u || result.non_tree.tree_nodes != 0u ||
                result.non_tree.tree_arcs != 0u || result.non_tree.postorder_visits != 0u ||
                result.non_tree.preorder_visits != 0u || result.non_tree.reroot_edges != 0u)
            {
                fail("owned raw non-tree certificate");
            }
            return result;
        }
        if (!nontrivial || !tree->valid() || tree->block() != block.block ||
            tree->input_edge_count() != block.input_edge_end - block.input_edge_begin)
        {
            fail("owned raw SPQR/TOPOLOGY block binding");
        }

        result.tree_backed = 1u;
        const bool profile = profile_owned_raw_block_for(global_block);
        auto profile_start = profile ? ProfileClock::now() : ProfileClock::time_point{};
        const SpqrTraversalPlan plan = build_spqr_traversal_plan(*tree);
        if (profile)
            trace_owned_raw_block(global_block, "build_spqr_traversal_plan",
                                  elapsed_seconds(profile_start));
        TwoSepRerootPolicy two_sep;
        if (profile)
            profile_start = ProfileClock::now();
        two_sep.prepare(*tree, topology, block, plan, raw_node_count, global_block, two_sep_output,
                        workspace.impl_->two_sep_internal);
        if (profile)
            trace_owned_raw_block(global_block, "two_sep_prepare", elapsed_seconds(profile_start));
        SnarlRerootPolicy snarl(workspace.impl_->snarl);
        if (profile)
            profile_start = ProfileClock::now();
        snarl.prepare_block(*tree, topology, block, plan);
        if (profile)
            trace_owned_raw_block(global_block, "snarl_prepare", elapsed_seconds(profile_start));
        UltrabubblePolicy ultrabubble(topology, block, workspace.impl_->ultrabubble,
                                      ultrabubble_output);
        if (profile)
            profile_start = ProfileClock::now();
        ultrabubble.prepare_block(*tree, plan);
        if (profile)
            trace_owned_raw_block(global_block, "ultrabubble_prepare",
                                  elapsed_seconds(profile_start));
        RawCombinedPolicy combined(&two_sep, &snarl, &ultrabubble, ultrabubble_output != nullptr,
                                   global_block);
        if (profile)
            profile_start = ProfileClock::now();
        result.traversal =
            run_spqr_reroot(*tree, plan, workspace.impl_->reroot, topology_output, combined);
        if (profile)
            trace_owned_raw_block(global_block, "run_spqr_reroot_combined",
                                  elapsed_seconds(profile_start));
        if (profile)
            combined.trace_policy_totals();
        if (!snarl.finished())
        {
            fail("owned raw snarl policy did not finish");
        }
        if (profile)
            profile_start = ProfileClock::now();
        result.two_sep = two_sep.finish();
        if (profile)
            trace_owned_raw_block(global_block, "two_sep_finish", elapsed_seconds(profile_start));
        result.accepted_ultrabubble_events = combined.ultrabubble_pair_factors();

        if (result.runner_version != owned_raw_topology_runner_version ||
            result.tree_backed != 1u || result.reserved[0] != 0u || result.reserved[1] != 0u ||
            result.reserved[2] != 0u || result.two_sep.block != global_block ||
            result.traversal.certificate_version != spqr_topology_certificate_version ||
            result.traversal.trees != 1u || result.traversal.tree_nodes != plan.tree_node_count() ||
            result.traversal.tree_arcs != plan.tree_arc_count() ||
            result.traversal.postorder_visits != plan.tree_node_count() ||
            result.traversal.preorder_visits != plan.tree_node_count() ||
            result.traversal.reroot_edges != plan.tree_arc_count() ||
            result.two_sep.tree_nodes != plan.tree_node_count() ||
            result.two_sep.expected_tree_edges != plan.tree_arc_count() ||
            result.two_sep.emitted_occurrences != plan.tree_arc_count() ||
            result.non_tree.trees != 0u || result.non_tree.tree_nodes != 0u ||
            result.non_tree.tree_arcs != 0u || result.non_tree.postorder_visits != 0u ||
            result.non_tree.preorder_visits != 0u || result.non_tree.reroot_edges != 0u)
        {
            fail("owned raw combined block certificate");
        }
        return result;
    }

    OwnedRawBlockCertificate run_owned_parallel_raw_block(
        const spqrv::BorrowedSpqrTree *tree, const topov::MappedTopologyView &topology,
        const topov::TopologyBlockRecord &block, std::uint64_t raw_node_count,
        std::uint64_t global_block, OwnedRawTopologyWorkspace &workspace,
        CanonicalTwoSepSink &two_sep_output, RawTopologySink &snarl_output,
        RawTopologySink &ultrabubble_topology_output, SignedRawUltrabubbleSink *ultrabubble_output,
        const IntraRawOutputs *intra, bool concurrent_policies)
    {
        if (workspace.impl_ == nullptr)
        {
            fail("moved-from owned raw topology workspace");
        }
        if (!topology.valid() || raw_node_count == 0u)
        {
            fail("parallel owned raw block binding");
        }

        OwnedRawBlockCertificate result;
        result.global_block = global_block;
        result.two_sep.block = global_block;
        const bool nontrivial = nontrivial_block(block);
        if (tree == nullptr)
        {
            if (nontrivial)
            {
                fail("nontrivial parallel owned raw block lacks SPQR tree");
            }
            result.non_tree =
                run_non_tree_ultrabubble_kernel(topology, block, workspace.impl_->ultrabubble,
                                                ultrabubble_topology_output, ultrabubble_output);
            if (ultrabubble_output != nullptr)
            {
                result.accepted_ultrabubble_events = result.non_tree.pair_factors;
            }
            return result;
        }
        if (tree->compact_backed())
        {
            fail("parallel owned raw runner requires immutable expanded SPQR columns");
        }
        if (!nontrivial || !tree->valid() || tree->block() != block.block ||
            tree->input_edge_count() != block.input_edge_end - block.input_edge_begin)
        {
            fail("parallel owned raw SPQR/TOPOLOGY block binding");
        }

        result.tree_backed = 1u;
        const bool profile = profile_owned_raw_block_for(global_block);
        const auto total_begin = profile ? ProfileClock::now() : ProfileClock::time_point{};
        const SpqrTraversalPlan plan = build_spqr_traversal_plan(*tree);

        std::unique_ptr<SpqrSubtreeSchedule> subtree_schedule;
        if (intra)
        {
            const auto schedule_begin = profile ? ProfileClock::now() : ProfileClock::time_point{};
            subtree_schedule = std::make_unique<SpqrSubtreeSchedule>(
                *tree, plan, static_cast<std::uint32_t>(intra->snarls.size()));
            if (intra->ultrabubbles.size() != intra->snarls.size() ||
                intra->signed_ultrabubbles.size() != intra->snarls.size())
                fail("intra raw lane counts");
            if (profile)
                std::cerr
                    << "[intra-spqr] block=" << global_block
                    << " tasks=" << subtree_schedule->task_count()
                    << " trunk=" << subtree_schedule->trunk_count() << " schedule_seconds="
                    << std::chrono::duration<double>(ProfileClock::now() - schedule_begin).count()
                    << '\n';
        }
        const auto launch = !concurrent_policies || (intra && intra->snarls.size() == 1u)
                                ? std::launch::deferred
                                : std::launch::async;
        auto snarl_future =
            std::async(launch,
                       [&]()
                       {
                           if (intra)
                           {
                               const auto started =
                                   profile ? ProfileClock::now() : ProfileClock::time_point{};
                               const auto value = run_parallel_spqr_snarl_kernel(
                                   *tree, topology, block, plan, *subtree_schedule,
                                   workspace.impl_->snarl, intra->snarls);
                               if (profile)
                                   trace_owned_raw_block(global_block, "snarl_phased",
                                                         elapsed_seconds(started));
                               return value;
                           }
                           return run_spqr_snarl_kernel(*tree, topology, block, plan,
                                                        workspace.impl_->snarl, snarl_output);
                       });
        auto ultrabubble_future = std::async(
            launch,
            [&]()
            {
                if (intra)
                {
                    const auto started = profile ? ProfileClock::now() : ProfileClock::time_point{};
                    const auto value = run_parallel_spqr_ultrabubble_kernel(
                        *tree, topology, block, plan, *subtree_schedule,
                        workspace.impl_->ultrabubble, intra->ultrabubbles,
                        intra->signed_ultrabubbles);
                    if (profile)
                        trace_owned_raw_block(global_block, "ultrabubble_phased",
                                              elapsed_seconds(started));
                    return value;
                }
                return run_spqr_ultrabubble_kernel(*tree, topology, block, plan,
                                                   workspace.impl_->ultrabubble,
                                                   ultrabubble_topology_output, ultrabubble_output);
            });

        struct DiscardRawTopologySink final : RawTopologySink
        {
            void push_pair(const RawTopologyPair &) override {}
            void push_clique(const RawTopologyCliqueView &) override {}
        } discard;
        struct TwoSepAdapter
        {
            TwoSepRerootPolicy &policy;
            std::future<TwoSepInternalFactorCertificate> *factors = nullptr;
            std::uint64_t global_block;
            bool log_phases;
            ProfileClock::time_point post_begin, reroot_begin;
            void postorder(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                           std::uint32_t node, SpqrRerootWorkspace<EmptyCombinedState> &,
                           RawTopologySink &)
            {
                policy.postorder(tree, plan, node);
            }
            void begin_reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                              std::uint32_t root, SpqrRerootWorkspace<EmptyCombinedState> &,
                              RawTopologySink &)
            {
                if (log_phases)
                    trace_owned_raw_block(global_block, "two_sep_postorder",
                                          elapsed_seconds(post_begin));
                if (factors && factors->valid())
                    policy.supply_internal_certificate(factors->get());
                policy.begin_reroot(tree, plan, root);
                if (log_phases)
                    reroot_begin = ProfileClock::now();
            }
            void reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                        std::uint32_t parent, std::uint32_t child,
                        SpqrRerootWorkspace<EmptyCombinedState> &, RawTopologySink &)
            {
                policy.reroot(tree, plan, parent, child);
            }
        };

        TwoSepRerootPolicy two_sep;
        const bool profile_two_sep_phases = profile && plan.tree_node_count() >= 100000u;
        const auto two_sep_begin =
            profile_two_sep_phases ? ProfileClock::now() : ProfileClock::time_point{};
        const bool separate_factors = intra && intra->two_sep_factors != nullptr;
        if (separate_factors &&
            (intra->snarls.size() <= 1u || intra->two_sep_factors == &two_sep_output))
            fail("parallel 2sep factors require a distinct budgeted sink");
        two_sep.prepare(*tree, topology, block, plan, raw_node_count, global_block, two_sep_output,
                        workspace.impl_->two_sep_internal, separate_factors);
        if (profile_two_sep_phases)
            trace_owned_raw_block(global_block, "two_sep_prepare", elapsed_seconds(two_sep_begin));
        // Declared after the policy on purpose, so on error this task ends before the node mapping is freed
        std::future<TwoSepInternalFactorCertificate> factor_future;
        if (separate_factors)
            factor_future =
                std::async(launch,
                           [&]()
                           {
                               const auto started = profile_two_sep_phases
                                                        ? ProfileClock::now()
                                                        : ProfileClock::time_point{};
                               const auto value = two_sep.emit_separate_internal_factors(
                                   *tree, plan, *intra->two_sep_factors);
                               if (profile_two_sep_phases)
                                   trace_owned_raw_block(global_block, "two_sep_internal_factors",
                                                         elapsed_seconds(started));
                               return value;
                           });
        TwoSepAdapter two_sep_adapter{two_sep,
                                      separate_factors ? &factor_future : nullptr,
                                      global_block,
                                      profile_two_sep_phases,
                                      profile_two_sep_phases ? ProfileClock::now()
                                                             : ProfileClock::time_point{},
                                      {}};
        const SpqrTopologyCertificate two_sep_traversal =
            run_spqr_reroot(*tree, plan, workspace.impl_->reroot, discard, two_sep_adapter);
        result.two_sep = two_sep.finish();
        if (profile_two_sep_phases)
        {
            trace_owned_raw_block(global_block, "two_sep_reroot",
                                  elapsed_seconds(two_sep_adapter.reroot_begin));
            trace_owned_raw_block(global_block, "two_sep_total", elapsed_seconds(two_sep_begin));
        }
        if (intra && intra->snarls.size() == 1u)
            two_sep.release_completed_scratch();

        const SpqrTopologyCertificate snarl_traversal = snarl_future.get();
        const SpqrTopologyCertificate ultrabubble_traversal = ultrabubble_future.get();

        const auto same_traversal =
            [](const SpqrTopologyCertificate &left, const SpqrTopologyCertificate &right)
        {
            return left.certificate_version == right.certificate_version &&
                   left.reserved == right.reserved && left.trees == right.trees &&
                   left.tree_nodes == right.tree_nodes && left.tree_arcs == right.tree_arcs &&
                   left.postorder_visits == right.postorder_visits &&
                   left.preorder_visits == right.preorder_visits &&
                   left.reroot_edges == right.reroot_edges;
        };
        if (!same_traversal(two_sep_traversal, snarl_traversal) ||
            !same_traversal(two_sep_traversal, ultrabubble_traversal))
        {
            fail("parallel owned raw traversal certificates disagree");
        }
        if (ultrabubble_traversal.clique_factors != 0u ||
            ultrabubble_traversal.clique_endpoints != 0u ||
            ultrabubble_traversal.clique_exceptions != 0u)
        {
            fail("parallel ultrabubble emitted a non-pair factor");
        }

        result.traversal = snarl_traversal;
        checked_add(result.traversal.pair_factors, ultrabubble_traversal.pair_factors,
                    "parallel traversal pair-factor counter overflow");
        checked_add(result.traversal.clique_factors, ultrabubble_traversal.clique_factors,
                    "parallel traversal clique-factor counter overflow");
        checked_add(result.traversal.clique_endpoints, ultrabubble_traversal.clique_endpoints,
                    "parallel traversal clique-endpoint counter overflow");
        checked_add(result.traversal.clique_exceptions, ultrabubble_traversal.clique_exceptions,
                    "parallel traversal clique-exception counter overflow");
        if (ultrabubble_output != nullptr)
        {
            result.accepted_ultrabubble_events = ultrabubble_traversal.pair_factors;
        }

        if (profile)
            trace_owned_raw_block(global_block, "run_spqr_reroot_parallel",
                                  elapsed_seconds(total_begin));

        if (result.runner_version != owned_raw_topology_runner_version ||
            result.tree_backed != 1u || result.reserved[0] != 0u || result.reserved[1] != 0u ||
            result.reserved[2] != 0u || result.two_sep.block != global_block ||
            result.traversal.certificate_version != spqr_topology_certificate_version ||
            result.traversal.trees != 1u || result.traversal.tree_nodes != plan.tree_node_count() ||
            result.traversal.tree_arcs != plan.tree_arc_count() ||
            result.traversal.postorder_visits != plan.tree_node_count() ||
            result.traversal.preorder_visits != plan.tree_node_count() ||
            result.traversal.reroot_edges != plan.tree_arc_count() ||
            result.two_sep.tree_nodes != plan.tree_node_count() ||
            result.two_sep.expected_tree_edges != plan.tree_arc_count() ||
            result.two_sep.emitted_occurrences != plan.tree_arc_count())
        {
            fail("parallel owned raw block certificate");
        }
        return result;
    }

    struct AllTopologyWorkspace::Impl
    {
        explicit Impl(std::uint32_t requested_workers) : workers(requested_workers)
        {
            if (workers == 0u)
            {
                throw std::invalid_argument("all-topology workspace requires at least one worker");
            }
            persistent.reserve(workers);
            for (std::uint32_t worker = 0u; worker != workers; ++worker)
            {
                persistent.push_back(std::make_unique<WorkerPersistent>());
            }
        }

        std::uint32_t workers = 0u;
        std::vector<std::unique_ptr<WorkerPersistent>> persistent;
        std::unique_ptr<AllTopologyWorkspacePool<EmptyCombinedState>> pool;
        std::mutex active_mutex;
        bool active = false;
    };

    AllTopologyWorkspace::AllTopologyWorkspace(std::uint32_t workers)
        : impl_(std::make_unique<Impl>(workers))
    {
    }

    AllTopologyWorkspace::~AllTopologyWorkspace() = default;
    AllTopologyWorkspace::AllTopologyWorkspace(AllTopologyWorkspace &&) noexcept = default;
    AllTopologyWorkspace &
    AllTopologyWorkspace::operator=(AllTopologyWorkspace &&) noexcept = default;

}

// Computes the counts of each block for the all command and adds them up, with overflow checks.
namespace haplobubble
{
    namespace spqr_topology
    {
        namespace
        {

            [[noreturn]] void topology_fail(const char *detail)
            {
                throw std::runtime_error(
                    std::string("invalid partitioned all-topology execution: ") + detail);
            }

        }

    }
}
