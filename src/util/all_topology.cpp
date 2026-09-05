// One pass over all blocks of an index that finds every bubble type at once, for the all command, with the
// metrics of each bubble.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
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

        void add_topology_certificate(SpqrTopologyCertificate &total,
                                      const SpqrTopologyCertificate &value)
        {
            if (value.certificate_version != spqr_topology_certificate_version ||
                value.reserved != 0u)
            {
                fail("SPQR topology certificate version");
            }
            checked_add(total.trees, value.trees, "SPQR topology tree counter overflow");
            checked_add(total.tree_nodes, value.tree_nodes, "SPQR topology node counter overflow");
            checked_add(total.tree_arcs, value.tree_arcs, "SPQR topology arc counter overflow");
            checked_add(total.postorder_visits, value.postorder_visits,
                        "SPQR topology postorder counter overflow");
            checked_add(total.preorder_visits, value.preorder_visits,
                        "SPQR topology preorder counter overflow");
            checked_add(total.reroot_edges, value.reroot_edges,
                        "SPQR topology reroot counter overflow");
            checked_add(total.pair_factors, value.pair_factors,
                        "SPQR topology pair counter overflow");
            checked_add(total.clique_factors, value.clique_factors,
                        "SPQR topology clique counter overflow");
            checked_add(total.clique_endpoints, value.clique_endpoints,
                        "SPQR topology endpoint counter overflow");
            checked_add(total.clique_exceptions, value.clique_exceptions,
                        "SPQR topology exception counter overflow");
        }

        SpqrTopologyCertificate make_non_tree_certificate(std::uint64_t pair_factors,
                                                          std::uint64_t clique_factors = 0u,
                                                          std::uint64_t clique_endpoints = 0u,
                                                          std::uint64_t clique_exceptions = 0u)
        {
            SpqrTopologyCertificate result;
            result.pair_factors = pair_factors;
            result.clique_factors = clique_factors;
            result.clique_endpoints = clique_endpoints;
            result.clique_exceptions = clique_exceptions;
            return result;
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

        bool topology_requested(std::uint8_t mask, TopologyBits bit) noexcept
        {
            return (mask & static_cast<std::uint8_t>(bit)) != 0u;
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

        std::uint64_t validate_captured_ultrabubbles(
            const std::vector<std::vector<SignedRawUltrabubbleEvent>> &shards)
        {
            constexpr std::uint8_t ultrabubble_mask =
                static_cast<std::uint8_t>(TopologySnarl | TopologyUltrabubble);
            std::uint64_t result = 0u;
            for (const auto &shard : shards)
            {
                for (const SignedRawUltrabubbleEvent &event : shard)
                {
                    if (event.first_raw_ordinal == event.second_raw_ordinal ||
                        event.first_sign > 1u || event.second_sign > 1u ||
                        event.topology_mask != ultrabubble_mask ||
                        (event.nontrivial_topology_mask != 0u &&
                         event.nontrivial_topology_mask != ultrabubble_mask))
                    {
                        fail("captured signed ultrabubble event");
                    }
                    checked_add(result, 1u, "captured signed ultrabubble counter overflow");
                }
            }
            return result;
        }

        std::uint64_t validate_captured_superbubbles(
            const std::vector<std::vector<DirectedRawSuperbubbleEvent>> &shards)
        {
            std::uint64_t result = 0u;
            for (const auto &shard : shards)
            {
                for (const DirectedRawSuperbubbleEvent &event : shard)
                {
                    if (event.source_global_raw_ordinal == event.target_global_raw_ordinal ||
                        event.origin > DirectedRawSuperbubbleOrigin::whole_block)
                    {
                        fail("captured directed superbubble event");
                    }
                    checked_add(result, 1u, "captured directed superbubble counter overflow");
                }
            }
            return result;
        }

        void flush_captured_outputs(
            const MappedTopologyRequest &request, const std::vector<CapturedTwoSepShard> &two_sep,
            const std::vector<std::vector<SignedRawUltrabubbleEvent>> &ultrabubbles,
            const std::vector<std::vector<DirectedRawSuperbubbleEvent>> &superbubbles)
        {
            if (request.two_sep_sink != nullptr)
            {
                for (const CapturedTwoSepShard &shard : two_sep)
                {
                    for (const CanonicalTwoSepOccurrence &occurrence : shard.pairs)
                    {
                        request.two_sep_sink->push(occurrence);
                    }
                    for (const CanonicalTwoSepCliqueFactor &factor : shard.cliques)
                    {
                        CanonicalTwoSepCliqueView view;
                        view.endpoints = factor.endpoints.data();
                        view.endpoint_count = static_cast<std::uint64_t>(factor.endpoints.size());
                        view.full_exclusions = factor.full_exclusions.data();
                        view.full_exclusion_count =
                            static_cast<std::uint64_t>(factor.full_exclusions.size());
                        view.block = factor.block;
                        view.tree_node = factor.tree_node;
                        request.two_sep_sink->push_clique(view);
                    }
                }
            }
            if (request.ultrabubble_sink != nullptr)
            {
                for (std::uint64_t shard_index = 0u; shard_index != ultrabubbles.size();
                     ++shard_index)
                {
                    for (const SignedRawUltrabubbleEvent &event :
                         ultrabubbles[static_cast<std::size_t>(shard_index)])
                    {
                        request.ultrabubble_sink->push(
                            MappedSignedUltrabubbleEvent{shard_index, event});
                    }
                }
            }
            if (request.superbubble_sink != nullptr)
            {
                for (std::uint64_t shard_index = 0u; shard_index != superbubbles.size();
                     ++shard_index)
                {
                    for (const DirectedRawSuperbubbleEvent &event :
                         superbubbles[static_cast<std::size_t>(shard_index)])
                    {
                        request.superbubble_sink->push(
                            MappedDirectedRawSuperbubbleEvent{shard_index, event});
                    }
                }
            }
        }

        struct TwoSepArcSlot
        {
            CanonicalTwoSepKey key{};
            std::uint32_t parent = spqrv::invalid_id;
            std::uint32_t child_edge = spqrv::invalid_id;
            std::uint32_t parent_edge = spqrv::invalid_id;
            std::uint32_t first_pole = spqrv::invalid_id;
            std::uint32_t second_pole = spqrv::invalid_id;
            bool child_seen = false;
            bool parent_seen = false;
        };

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
                         const GenericSpqrTreeView &generic_tree,
                         const topov::MappedTopologyView &topology,
                         const topov::TopologyBlockRecord &block, const SpqrTraversalPlan &plan,
                         std::uint64_t raw_nodes, std::uint64_t global_block,
                         CanonicalTwoSepSink &sink, TwoSepInternalFactorScratch &internal_scratch)
            {
                if (!tree.valid() || !plan.bound_to(tree) || !topology.valid() || raw_nodes == 0u ||
                    generic_tree.tree_nodes != tree.tree_node_count() ||
                    generic_tree.node_types == nullptr)
                {
                    fail("2sep policy binding");
                }
                if (tree.block() != block.block ||
                    tree.input_edge_count() != block.input_edge_end - block.input_edge_begin)
                {
                    fail("2sep SPQR/TOPOLOGY block binding");
                }
                tree_ = &tree;
                generic_tree_ = generic_tree;
                plan_ = &plan;
                sink_ = &sink;
                internal_scratch_ = &internal_scratch;
                block_ = global_block;
                raw_nodes_ = raw_nodes;
                projection_ =
                    make_outer_raw_projection(topology, block, raw_nodes, projection_storage_);
                slots_.assign(tree.tree_node_count(), {});
                real_seen_.assign(static_cast<std::size_t>(tree.input_edge_count()), 0u);
                real_incidences_ = 0u;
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
                            tree.edge_owner(edge.real_edge) != tree_node)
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
                        if (slot.child_seen || tree.raw_parent(arc.child) != arc.parent ||
                            twin.tree_node != arc.parent)
                        {
                            fail("duplicate or invalid child virtual edge");
                        }
                        slot.key = key;
                        slot.parent = arc.parent;
                        slot.child_edge = local_edge;
                        slot.parent_edge = twin.edge_index;
                        slot.first_pole = poles.first;
                        slot.second_pole = poles.second;
                        slot.child_seen = true;
                    }
                    else if (tree_node == arc.parent)
                    {
                        if (!slot.child_seen || slot.parent_seen || slot.parent != arc.parent ||
                            slot.parent_edge != local_edge || slot.child_edge != twin.edge_index ||
                            slot.first_pole != poles.first || slot.second_pole != poles.second ||
                            slot.key != key)
                        {
                            fail("virtual twins disagree on mapped poles");
                        }
                        slot.parent_seen = true;
                        checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                    }
                    else
                    {
                        fail("virtual edge is not a tree arc");
                    }
                }

                if (sink_ == nullptr || internal_scratch_ == nullptr)
                {
                    fail("2sep internal factor sink or scratch");
                }
                add_internal_factor_certificate(
                    internal_, emit_internal_two_sep_factor(generic_tree_, tree_node, projection_,
                                                            block_, *sink_, *internal_scratch_));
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
                    const TwoSepArcSlot &slot = slots_.at(node);
                    if (!slot.child_seen || !slot.parent_seen || slot.parent != plan.parent(node))
                    {
                        fail("SPQR tree edge lacks its virtual pair");
                    }
                }
                for (std::uint64_t edge = 0u; edge != tree.input_edge_count(); ++edge)
                {
                    const std::uint32_t owner = tree.edge_owner(edge);
                    const bool seen = real_seen_.at(static_cast<std::size_t>(edge)) != 0u;
                    if ((owner == spqrv::invalid_id) == seen)
                    {
                        fail("SPQR real-edge owner coverage");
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
                const TwoSepArcSlot &slot = slots_.at(child);
                if (!slot.child_seen || !slot.parent_seen || slot.parent != parent)
                {
                    fail("2sep reroot slot");
                }
                CanonicalTwoSepOccurrence occurrence;
                occurrence.key = slot.key;
                occurrence.block = block_;
                occurrence.child_tree_node = child;
                occurrence.parent_tree_node = parent;
                occurrence.child_edge_index = slot.child_edge;
                occurrence.parent_edge_index = slot.parent_edge;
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

            std::uint64_t scratch_bytes() const
            {
                const std::uint64_t slot_capacity =
                    checked_size(slots_.capacity(), "2sep slot capacity") * sizeof(TwoSepArcSlot);
                const std::uint64_t real_capacity =
                    checked_size(real_seen_.capacity(), "2sep real capacity");
                return checked_sum(slot_capacity, real_capacity, "2sep scratch overflow");
            }

          private:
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
            GenericSpqrTreeView generic_tree_{};
            const SpqrTraversalPlan *plan_ = nullptr;
            CanonicalTwoSepSink *sink_ = nullptr;
            TwoSepInternalFactorScratch *internal_scratch_ = nullptr;
            TwoSepInternalFactorCertificate internal_{};
            std::uint64_t block_ = 0u;
            std::uint64_t raw_nodes_ = 0u;
            OuterProjectionStorage projection_storage_{};
            TwoSepNodeProjection projection_{};
            std::vector<TwoSepArcSlot> slots_;
            std::vector<std::uint8_t> real_seen_;
            std::uint64_t real_incidences_ = 0u;
            std::uint64_t virtual_incidences_ = 0u;
            std::uint64_t reciprocal_pairs_ = 0u;
            std::uint64_t emitted_ = 0u;
            bool validated_ = false;
        };

        class RawCombinedPolicy
        {
          public:
            RawCombinedPolicy(TwoSepRerootPolicy *two_sep, SnarlRerootPolicy *snarl,
                              UltrabubblePolicy *ultrabubble,
                              bool count_ultrabubble_factors) noexcept
                : two_sep_(two_sep), snarl_(snarl), ultrabubble_(ultrabubble),
                  count_ultrabubble_factors_(count_ultrabubble_factors)
            {
            }

            void postorder(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                           std::uint32_t node, SpqrRerootWorkspace<EmptyCombinedState> &,
                           RawTopologySink &sink)
            {
                if (two_sep_ != nullptr)
                {
                    two_sep_->postorder(tree, plan, node);
                }
                if (snarl_ != nullptr)
                {
                    snarl_->postorder(tree, plan, node, sink);
                }
                if (ultrabubble_ != nullptr)
                {
                    if (!count_ultrabubble_factors_)
                    {
                        ultrabubble_->postorder(tree, plan, node, sink);
                        return;
                    }
                    CountingRawTopologySink counted_sink(sink);
                    ultrabubble_->postorder(tree, plan, node, counted_sink);
                    record_ultrabubble(counted_sink);
                }
            }

            void begin_reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                              std::uint32_t root, SpqrRerootWorkspace<EmptyCombinedState> &,
                              RawTopologySink &sink)
            {
                if (two_sep_ != nullptr)
                {
                    two_sep_->begin_reroot(tree, plan, root);
                }
                if (snarl_ != nullptr)
                {
                    snarl_->begin_reroot(tree, plan, root, sink);
                }
                if (ultrabubble_ != nullptr)
                {
                    if (!count_ultrabubble_factors_)
                    {
                        ultrabubble_->begin_reroot(tree, plan, root, sink);
                        return;
                    }
                    CountingRawTopologySink counted_sink(sink);
                    ultrabubble_->begin_reroot(tree, plan, root, counted_sink);
                    record_ultrabubble(counted_sink);
                }
            }

            void reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                        std::uint32_t parent, std::uint32_t child,
                        SpqrRerootWorkspace<EmptyCombinedState> &, RawTopologySink &sink)
            {
                if (two_sep_ != nullptr)
                {
                    two_sep_->reroot(tree, plan, parent, child);
                }
                if (snarl_ != nullptr)
                {
                    snarl_->reroot(tree, plan, parent, child, sink);
                }
                if (ultrabubble_ != nullptr)
                {
                    if (!count_ultrabubble_factors_)
                    {
                        ultrabubble_->reroot(tree, plan, parent, child, sink);
                        return;
                    }
                    CountingRawTopologySink counted_sink(sink);
                    ultrabubble_->reroot(tree, plan, parent, child, counted_sink);
                    record_ultrabubble(counted_sink);
                }
            }

            std::uint64_t ultrabubble_pair_factors() const noexcept
            {
                return ultrabubble_pair_factors_;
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
            std::uint64_t ultrabubble_pair_factors_ = 0u;
        };

        void add_two_sep_block(TwoSepFactorCertificate &total, const TwoSepBlockCertificate &block)
        {
            checked_add(total.tree_nodes, block.tree_nodes, "2sep tree node counter overflow");
            checked_add(total.expected_tree_edges, block.expected_tree_edges,
                        "2sep tree edge counter overflow");
            checked_add(total.real_incidences, block.real_incidences,
                        "2sep real incidence counter overflow");
            checked_add(total.virtual_incidences, block.virtual_incidences,
                        "2sep virtual incidence counter overflow");
            checked_add(total.reciprocal_pairs, block.reciprocal_pairs,
                        "2sep reciprocal counter overflow");
            checked_add(total.emitted_occurrences, block.emitted_occurrences,
                        "2sep occurrence counter overflow");
            checked_add(total.s_nodes, block.s_nodes, "2sep S-node counter overflow");
            checked_add(total.p_nodes, block.p_nodes, "2sep P-node counter overflow");
            checked_add(total.r_nodes, block.r_nodes, "2sep R-node counter overflow");
            checked_add(total.p_pair_factors, block.p_pair_factors, "2sep P-pair counter overflow");
            checked_add(total.s_clique_factors, block.s_clique_factors,
                        "2sep S-clique counter overflow");
            checked_add(total.s_clique_endpoints, block.s_clique_endpoints,
                        "2sep S-clique endpoint counter overflow");
            checked_add(total.s_clique_exception_count, block.s_clique_exception_count,
                        "2sep S-clique exception counter overflow");
            checked_add(total.s_clique_full_exclusion_count, block.s_clique_full_exclusion_count,
                        "2sep S-clique full-exclusion counter overflow");
        }

        void add_two_sep_total(TwoSepFactorCertificate &total, const TwoSepFactorCertificate &value)
        {
            checked_add(total.shards_visited, value.shards_visited, "2sep shard counter overflow");
            checked_add(total.blocks_visited, value.blocks_visited, "2sep block counter overflow");
            checked_add(total.blocks_trivial, value.blocks_trivial,
                        "2sep trivial block counter overflow");
            checked_add(total.blocks_factorized, value.blocks_factorized,
                        "2sep factorized block counter overflow");
            TwoSepBlockCertificate block;
            block.tree_nodes = value.tree_nodes;
            block.expected_tree_edges = value.expected_tree_edges;
            block.real_incidences = value.real_incidences;
            block.virtual_incidences = value.virtual_incidences;
            block.reciprocal_pairs = value.reciprocal_pairs;
            block.emitted_occurrences = value.emitted_occurrences;
            block.s_nodes = value.s_nodes;
            block.p_nodes = value.p_nodes;
            block.r_nodes = value.r_nodes;
            block.p_pair_factors = value.p_pair_factors;
            block.s_clique_factors = value.s_clique_factors;
            block.s_clique_endpoints = value.s_clique_endpoints;
            block.s_clique_exception_count = value.s_clique_exception_count;
            block.s_clique_full_exclusion_count = value.s_clique_full_exclusion_count;
            add_two_sep_block(total, block);
        }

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

        void validate_ultrabubble_implication_impl(const ReducedPartitionTopologyOverlay &overlay)
        {
            const auto validate = [](std::uint8_t topology, std::uint8_t nontrivial)
            {
                if (((topology & TopologyUltrabubble) != 0u && (topology & TopologySnarl) == 0u) ||
                    ((nontrivial & TopologyUltrabubble) != 0u &&
                     (nontrivial & TopologySnarl) == 0u))
                {
                    fail("ultrabubble factor is missing snarl");
                }
            };
            for (const RawTopologyPair &pair : overlay.pair_factors())
            {
                validate(pair.topology_mask, pair.nontrivial_topology_mask);
            }
            for (const ReducedRawTopologyClique &clique : overlay.clique_factors())
            {
                validate(clique.topology_mask, clique.nontrivial_topology_mask);
                for (const RawTopologyCliqueException &exception : clique.exceptions)
                {
                    validate(effective_topology_mask(exception, clique.topology_mask),
                             exception.nontrivial_topology_mask);
                }
            }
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
        const SpqrTraversalPlan plan = build_spqr_traversal_plan(*tree);
        const GenericSpqrTreeView generic_tree = borrow_generic_spqr_tree(*tree);

        TwoSepRerootPolicy two_sep;
        two_sep.prepare(*tree, generic_tree, topology, block, plan, raw_node_count, global_block,
                        two_sep_output, workspace.impl_->two_sep_internal);
        SnarlRerootPolicy snarl(workspace.impl_->snarl);
        snarl.prepare_block(*tree, topology, block, plan);
        UltrabubblePolicy ultrabubble(topology, block, workspace.impl_->ultrabubble,
                                      ultrabubble_output);
        ultrabubble.prepare_block(*tree, plan);
        RawCombinedPolicy combined(&two_sep, &snarl, &ultrabubble, ultrabubble_output != nullptr);
        result.traversal =
            run_spqr_reroot(*tree, plan, workspace.impl_->reroot, topology_output, combined);
        if (!snarl.finished())
        {
            fail("owned raw snarl policy did not finish");
        }
        result.two_sep = two_sep.finish();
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

    void validate_all_topology_overlay(const ReducedPartitionTopologyOverlay &overlay)
    {
        if (overlay.certificate().reducer_version != 2u)
        {
            fail("all-topology overlay reducer version");
        }
        validate_ultrabubble_implication_impl(overlay);
    }

    AllTopologyWorkspace::AllTopologyWorkspace(std::uint32_t workers)
        : impl_(std::make_unique<Impl>(workers))
    {
    }

    AllTopologyWorkspace::~AllTopologyWorkspace() = default;
    AllTopologyWorkspace::AllTopologyWorkspace(AllTopologyWorkspace &&) noexcept = default;
    AllTopologyWorkspace &
    AllTopologyWorkspace::operator=(AllTopologyWorkspace &&) noexcept = default;

    AllTopologyResult
    collect_mapped_topologies(const spqr_partition_index::MappedPartitionViews &mapped,
                              const MappedTopologyRequest &request, AllTopologyWorkspace &workspace)
    {
        if (!mapped.valid() || workspace.impl_ == nullptr)
        {
            throw std::invalid_argument("all-topology mapped input or workspace is not bound");
        }
        const std::uint8_t requested_mask = request.requested_topology_mask;
        if (requested_mask == 0u ||
            (requested_mask & static_cast<std::uint8_t>(~mapped_topology_supported_mask)) != 0u)
        {
            throw std::invalid_argument("unsupported or empty topology request");
        }
        const bool two_sep_requested = topology_requested(requested_mask, TopologyTwoSep);
        const bool snarl_requested = topology_requested(requested_mask, TopologySnarl);
        const bool ultrabubble_requested = topology_requested(requested_mask, TopologyUltrabubble);
        const bool superbubble_requested = topology_requested(requested_mask, TopologySuperbubble);
        const bool raw_requested = two_sep_requested || snarl_requested || ultrabubble_requested;
        if (two_sep_requested != (request.two_sep_sink != nullptr) ||
            (request.ultrabubble_sink != nullptr && !ultrabubble_requested) ||
            (request.superbubble_sink != nullptr && !superbubble_requested))
        {
            throw std::invalid_argument("topology request/sink mismatch");
        }

        WorkspaceUseGuard use_guard(workspace.impl_->active, workspace.impl_->active_mutex);
        const std::uint64_t raw_nodes = mapped.index().global_counts().nodes;
        if (raw_nodes == 0u || mapped.shard_count() == 0u)
        {
            fail("empty raw graph or shard catalogue");
        }

        AllTopologyResult result;
        result.certificate.workers = workspace.impl_->workers;
        result.certificate.metrics.source_read_count = 1u;
        result.certificate.metrics.source_parse_count = 1u;
        result.certificate.metrics.raw_spqr_bind_count = 1u;
        result.certificate.metrics.split_spqr_bind_count = superbubble_requested ? 1u : 0u;
        result.certificate.requested_topology_mask = requested_mask;

        std::vector<BoundShard> shards =
            bind_all_shards_once(mapped, raw_nodes, result.certificate, superbubble_requested);
        workspace.impl_->pool = std::make_unique<AllTopologyWorkspacePool<EmptyCombinedState>>(
            workspace.impl_->workers, raw_nodes);
        for (auto &worker : workspace.impl_->persistent)
        {
            worker->reset_counters();
        }
        std::vector<CapturedTwoSepShard> two_sep_factors;
        if (two_sep_requested)
        {
            two_sep_factors.resize(shards.size());
        }
        std::vector<std::vector<SignedRawUltrabubbleEvent>> ub_events;
        std::vector<std::vector<DirectedRawSuperbubbleEvent>> sb_events;
        if (request.ultrabubble_sink != nullptr)
        {
            ub_events.resize(shards.size());
        }
        if (request.superbubble_sink != nullptr)
        {
            sb_events.resize(shards.size());
        }
        std::atomic<bool> stop{false};
        std::vector<std::exception_ptr> failures(workspace.impl_->workers);
        std::vector<std::thread> threads;
        threads.reserve(workspace.impl_->workers);

        const auto run_worker = [&](std::uint32_t worker_id)
        {
            try
            {
                WorkerPersistent &worker = *workspace.impl_->persistent.at(worker_id);
                auto &traversal = workspace.impl_->pool->worker(worker_id);
                RawTopologySink &overlay_sink = traversal.sink();
                for (std::uint64_t shard_index = worker_id; shard_index < shards.size();
                     shard_index += workspace.impl_->workers)
                {
                    if (stop.load(std::memory_order_relaxed))
                        return;
                    const BoundShard &bound = shards.at(static_cast<std::size_t>(shard_index));
                    std::unique_ptr<CapturedCanonicalTwoSepSink> two_sep_capture;
                    std::unique_ptr<CapturedSignedUltrabubbleSink> ub_capture;
                    std::unique_ptr<CapturedDirectedSuperbubbleSink> sb_capture;
                    if (two_sep_requested)
                    {
                        two_sep_capture = std::make_unique<CapturedCanonicalTwoSepSink>(
                            two_sep_factors.at(shard_index));
                    }
                    if (request.ultrabubble_sink != nullptr)
                    {
                        ub_capture = std::make_unique<CapturedSignedUltrabubbleSink>(
                            ub_events.at(shard_index));
                    }
                    if (request.superbubble_sink != nullptr)
                    {
                        sb_capture = std::make_unique<CapturedDirectedSuperbubbleSink>(
                            sb_events.at(shard_index));
                    }
                    if (snarl_requested)
                    {
                        const auto topology_components = bound.raw.topology.components();
                        for (std::uint64_t component_index = 0u;
                             component_index != topology_components.size; ++component_index)
                        {
                            const auto cut = emit_cut_snarl_factors(
                                bound.raw.topology, topology_components.at(component_index),
                                bound.global_component_begin + component_index, worker.snarl,
                                overlay_sink);
                            add_topology_certificate(worker.non_tree, cut);
                            worker.metrics.record_non_tree_factors(
                                cut.pair_factors, cut.clique_factors, cut.clique_endpoints,
                                cut.clique_exceptions);
                        }
                    }

                    if (raw_requested)
                    {
                        const auto topology_blocks = bound.raw.topology.blocks();
                        for (std::uint64_t block_index = 0u; block_index != topology_blocks.size;
                             ++block_index)
                        {
                            const auto &topology_block = topology_blocks.at(block_index);
                            if (topology_block.block != block_index)
                            {
                                fail("TOPOLOGY block identity");
                            }
                            const bool nontrivial = nontrivial_block(topology_block);
                            if (two_sep_requested)
                            {
                                ++worker.two_sep.blocks_visited;
                                if (nontrivial)
                                {
                                    ++worker.two_sep.blocks_factorized;
                                }
                                else
                                {
                                    ++worker.two_sep.blocks_trivial;
                                }
                            }

                            const auto spqr_block = bound.raw.spqr.block(block_index);
                            if (spqr_block.block() != topology_block.block)
                            {
                                fail("SPQR/TOPOLOGY block identity");
                            }
                            if (spqr_block.empty())
                            {
                                if (nontrivial)
                                {
                                    fail("nontrivial block lacks raw SPQR tree");
                                }
                                if (ultrabubble_requested)
                                {
                                    const auto non_tree = run_non_tree_ultrabubble_kernel(
                                        bound.raw.topology, topology_block, worker.ultrabubble,
                                        overlay_sink, ub_capture.get());
                                    add_topology_certificate(worker.non_tree, non_tree);
                                    worker.metrics.record_non_tree_factors(
                                        non_tree.pair_factors, non_tree.clique_factors,
                                        non_tree.clique_endpoints, non_tree.clique_exceptions);
                                    if (ub_capture != nullptr)
                                    {
                                        if (non_tree.clique_factors != 0u ||
                                            non_tree.clique_endpoints != 0u ||
                                            non_tree.clique_exceptions != 0u)
                                        {
                                            fail("non-tree ultrabubble emitted "
                                                 "a non-pair factor");
                                        }
                                        checked_add(worker.accepted_ultrabubble_events,
                                                    non_tree.pair_factors,
                                                    "accepted ultrabubble counter overflow");
                                    }
                                }
                                continue;
                            }

                            const spqrv::BorrowedSpqrTree tree =
                                spqrv::BorrowedSpqrTree::bind(spqr_block);
                            const SpqrTraversalPlan plan = build_spqr_traversal_plan(tree);
                            const GenericSpqrTreeView generic_tree =
                                borrow_mapped_generic_spqr_tree(spqr_block);
                            TwoSepRerootPolicy two_sep;
                            if (two_sep_requested)
                            {
                                two_sep.prepare(tree, generic_tree, bound.raw.topology,
                                                topology_block, plan, raw_nodes,
                                                bound.global_block_begin + block_index,
                                                *two_sep_capture, worker.two_sep_internal);
                            }
                            SnarlRerootPolicy snarl(worker.snarl);
                            if (snarl_requested)
                            {
                                snarl.prepare_block(tree, bound.raw.topology, topology_block, plan);
                            }
                            UltrabubblePolicy ultrabubble(bound.raw.topology, topology_block,
                                                          worker.ultrabubble, ub_capture.get());
                            if (ultrabubble_requested)
                            {
                                ultrabubble.prepare_block(tree, plan);
                            }
                            RawCombinedPolicy combined(two_sep_requested ? &two_sep : nullptr,
                                                       snarl_requested ? &snarl : nullptr,
                                                       ultrabubble_requested ? &ultrabubble
                                                                             : nullptr,
                                                       ub_capture != nullptr);
                            const SpqrTopologyCertificate tree_certificate = run_spqr_reroot(
                                tree, plan, traversal.reroot(), overlay_sink, combined);
                            if (snarl_requested && !snarl.finished())
                            {
                                fail("snarl policy did not finish in shared runner");
                            }
                            if (two_sep_requested)
                            {
                                add_two_sep_block(worker.two_sep, two_sep.finish());
                            }
                            if (ub_capture != nullptr)
                            {
                                checked_add(worker.accepted_ultrabubble_events,
                                            combined.ultrabubble_pair_factors(),
                                            "accepted ultrabubble counter overflow");
                            }
                            add_topology_certificate(worker.raw_trees, tree_certificate);
                            worker.metrics.record_raw_tree(tree_certificate);

                            std::uint64_t live_scratch = traversal.scratch_bytes();
                            checked_add(live_scratch, worker.scratch_bytes(),
                                        "raw worker scratch overflow");
                            if (two_sep_requested)
                            {
                                checked_add(live_scratch, two_sep.scratch_bytes(),
                                            "2sep worker scratch overflow");
                            }
                            const std::uint64_t plan_words =
                                static_cast<std::uint64_t>(plan.tree_node_count()) * 5u;
                            checked_add(live_scratch, plan_words * sizeof(std::uint32_t),
                                        "plan scratch overflow");
                            worker.metrics.observe_workspace(1u, live_scratch);
                        }
                    }
                    if (two_sep_requested)
                    {
                        ++worker.two_sep.shards_visited;
                    }

                    if (superbubble_requested)
                    {
                        const auto split_components = bound.split.components();
                        for (std::uint64_t component_index = 0u;
                             component_index != split_components.size; ++component_index)
                        {
                            const SuperbubbleKernelCertificate sb = run_split_superbubble_component(
                                bound.split, split_components.at(component_index),
                                bound.raw.topology, component_index, worker.superbubble,
                                overlay_sink, sb_capture.get());
                            if (sb_capture != nullptr)
                            {
                                std::uint64_t accepted_superbubbles =
                                    checked_sum(sb.mini_pairs, sb.spqr_pairs,
                                                "accepted superbubble counter overflow");
                                checked_add(accepted_superbubbles, sb.whole_block_pairs,
                                            "accepted superbubble counter overflow");
                                checked_add(worker.accepted_superbubble_events,
                                            accepted_superbubbles,
                                            "accepted superbubble counter overflow");
                            }
                            add_topology_certificate(worker.split_trees, sb.traversal);
                            if (sb.traversal.trees != 0u)
                            {
                                worker.metrics.record_split_tree(sb.traversal);
                            }
                            const std::uint64_t non_tree_pairs =
                                checked_sum(sb.mini_pairs, sb.whole_block_pairs,
                                            "superbubble non-tree pair overflow");
                            const auto non_tree = make_non_tree_certificate(non_tree_pairs);
                            add_topology_certificate(worker.non_tree, non_tree);
                            worker.metrics.record_non_tree_factors(non_tree_pairs, 0u, 0u, 0u);
                            worker.metrics.observe_workspace(
                                1u, checked_sum(traversal.scratch_bytes(), worker.scratch_bytes(),
                                                "split worker scratch overflow"));
                        }
                    }
                }
            }
            catch (...)
            {
                failures.at(worker_id) = std::current_exception();
                stop.store(true, std::memory_order_relaxed);
            }
        };

        try
        {
            for (std::uint32_t worker = 0u; worker != workspace.impl_->workers; ++worker)
            {
                threads.emplace_back(run_worker, worker);
            }
        }
        catch (...)
        {
            stop.store(true, std::memory_order_relaxed);
            for (std::thread &thread : threads)
            {
                if (thread.joinable())
                    thread.join();
            }
            throw;
        }
        for (std::thread &thread : threads)
            thread.join();
        for (const std::exception_ptr &failure : failures)
        {
            if (failure != nullptr)
                std::rethrow_exception(failure);
        }

        TwoSepFactorCertificate &two_sep = result.certificate.two_sep_factors;
        if (two_sep_requested)
        {
            two_sep.raw_nodes = raw_nodes;
            two_sep.shards_expected = mapped.shard_count();
            two_sep.blocks_expected = mapped.index().global_counts().blocks;
        }
        std::uint64_t retained_external_scratch = 0u;
        std::uint64_t accepted_ultrabubble_events = 0u;
        std::uint64_t accepted_superbubble_events = 0u;
        for (std::uint32_t worker_id = 0u; worker_id != workspace.impl_->workers; ++worker_id)
        {
            const WorkerPersistent &worker = *workspace.impl_->persistent.at(worker_id);
            if (two_sep_requested)
            {
                add_two_sep_total(two_sep, worker.two_sep);
            }
            add_topology_certificate(result.certificate.raw_tree_totals, worker.raw_trees);
            add_topology_certificate(result.certificate.split_tree_totals, worker.split_trees);
            add_topology_certificate(result.certificate.non_tree_totals, worker.non_tree);
            result.certificate.metrics.merge_worker_traversals(worker.metrics);
            if (request.ultrabubble_sink != nullptr)
            {
                checked_add(accepted_ultrabubble_events, worker.accepted_ultrabubble_events,
                            "accepted ultrabubble total overflow");
            }
            if (request.superbubble_sink != nullptr)
            {
                checked_add(accepted_superbubble_events, worker.accepted_superbubble_events,
                            "accepted superbubble total overflow");
            }
            checked_add(retained_external_scratch, worker.scratch_bytes(),
                        "retained all-topology scratch overflow");
        }
        if (two_sep_requested)
        {
            std::uint64_t typed_tree_nodes =
                checked_sum(two_sep.s_nodes, two_sep.p_nodes, "2sep typed total overflow");
            checked_add(typed_tree_nodes, two_sep.r_nodes, "2sep typed total overflow");
            const bool doubled_tree_edges_overflow =
                two_sep.expected_tree_edges > std::numeric_limits<std::uint64_t>::max() / 2u;
            if (two_sep.adapter_version != 2u || two_sep.raw_nodes != raw_nodes ||
                two_sep.shards_visited != two_sep.shards_expected ||
                two_sep.blocks_visited != two_sep.blocks_expected ||
                two_sep.blocks_trivial > two_sep.blocks_visited ||
                two_sep.blocks_factorized != two_sep.blocks_visited - two_sep.blocks_trivial ||
                two_sep.expected_tree_edges != two_sep.reciprocal_pairs ||
                two_sep.expected_tree_edges != two_sep.emitted_occurrences ||
                doubled_tree_edges_overflow ||
                two_sep.virtual_incidences != two_sep.expected_tree_edges * 2u ||
                typed_tree_nodes != two_sep.tree_nodes ||
                two_sep.p_pair_factors != two_sep.p_nodes ||
                two_sep.s_clique_factors != two_sep.s_nodes ||
                two_sep.s_clique_exception_count > two_sep.s_clique_endpoints ||
                two_sep.s_clique_exception_count != two_sep.s_clique_full_exclusion_count)
            {
                fail("fused 2sep certificate accounting");
            }
        }

        const std::uint64_t shard_count = mapped.shard_count();
        if ((two_sep_requested &&
             checked_size(two_sep_factors.size(), "captured 2sep shard width") != shard_count) ||
            (request.ultrabubble_sink != nullptr &&
             checked_size(ub_events.size(), "captured ultrabubble shard width") != shard_count) ||
            (request.superbubble_sink != nullptr &&
             checked_size(sb_events.size(), "captured superbubble shard width") != shard_count))
        {
            fail("captured event shard catalogue");
        }

        const CapturedTwoSepCounts captured_two_sep = validate_captured_two_sep(two_sep_factors);
        if (two_sep_requested)
        {
            const std::uint64_t expected_pairs =
                checked_sum(two_sep.emitted_occurrences, two_sep.p_pair_factors,
                            "expected 2sep pair factor overflow");
            if (captured_two_sep.pair_factors != expected_pairs ||
                captured_two_sep.clique_factors != two_sep.s_clique_factors ||
                captured_two_sep.clique_endpoints != two_sep.s_clique_endpoints ||
                captured_two_sep.clique_exceptions != two_sep.s_clique_exception_count ||
                captured_two_sep.clique_exceptions != two_sep.s_clique_full_exclusion_count)
            {
                fail("captured 2sep factors disagree with kernel certificate");
            }
        }
        else if (captured_two_sep.pair_factors != 0u || captured_two_sep.clique_factors != 0u ||
                 captured_two_sep.clique_endpoints != 0u ||
                 captured_two_sep.clique_exceptions != 0u)
        {
            fail("captured 2sep factors without request");
        }

        const std::uint64_t captured_ultrabubbles = validate_captured_ultrabubbles(ub_events);
        const std::uint64_t captured_superbubbles = validate_captured_superbubbles(sb_events);
        if ((request.ultrabubble_sink != nullptr &&
             captured_ultrabubbles != accepted_ultrabubble_events) ||
            (request.superbubble_sink != nullptr &&
             captured_superbubbles != accepted_superbubble_events))
        {
            fail("captured directed/signed events disagree with accepted factors");
        }
        result.certificate.signed_ultrabubble_events = captured_ultrabubbles;
        result.certificate.directed_superbubble_events = captured_superbubbles;

        result.topology_overlay = workspace.impl_->pool->reduce_overlays(result.certificate.metrics,
                                                                         retained_external_scratch);
        validate_all_topology_overlay(result.topology_overlay);
        // The only place that calls the caller's output code. All work and checks are done before it
        flush_captured_outputs(request, two_sep_factors, ub_events, sb_events);
        return result;
    }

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
