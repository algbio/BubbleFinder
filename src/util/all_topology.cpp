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
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "util/all_topology.hpp"
#include "util/haplobubble.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/query_memory_profile.hpp"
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

        // Blocks with two nodes and two or more edges have no SPQR tree, so emit their snarls here
        bool native_two_pole_block(const topov::TopologyBlockRecord &block) noexcept
        {
            return block.node_end >= block.node_begin &&
                   block.input_edge_end >= block.input_edge_begin &&
                   block.node_end - block.node_begin == 2u &&
                   block.input_edge_end - block.input_edge_begin >= 2u;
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

        bool profile_owned_raw_block_for(std::uint64_t global_block) noexcept
        {
            return false;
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
                                                0u,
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

        struct TwoSepArcSlot
        {
            CanonicalTwoSepKey key{};
            std::uint32_t parent = spqrv::invalid_id;
            std::uint32_t child_edge = spqrv::invalid_id;
            std::uint32_t parent_edge = spqrv::invalid_id;
            // bit 0 is child side counted and bit 1 is parent side counted, packed to keep 32 bytes
            std::uint8_t seen_mask = 0u;
            // Set when the local pole order matches the original node order, so reroot can read sides without decoding
            std::uint8_t local_raw_order = 0u;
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
            bool emits_arcs_in_postorder() const noexcept { return emit_arcs_in_postorder_; }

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
                emit_arcs_in_postorder_ = direct_parent_edges_ && tree.compact_backed();
                native_s3_sink_ = emit_arcs_in_postorder_ && !separate_internal_factors &&
                                  sink.supports_native_s3();
                compiled_s3_sink_ = native_s3_sink_ && sink.supports_compiled_s3();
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

                if (emit_arcs_in_postorder_)
                {
                    const auto native_type = tree.node_type(tree_node);
                    if (native_type == 1u)
                    {
                        // A P node has exactly these two poles, already checked. No edge list needed
                        const auto poles = tree.parallel_poles(tree_node);
                        std::uint8_t raw_order = 0u;
                        const auto key = project_key(poles[0], poles[1], &raw_order);
                        const std::uint8_t p_combos =
                            sides_ ? by_raw_order(two_sep_sides::p_combos(*sides_, tree_node,
                                                                          poles[0], poles[1]),
                                                  raw_order)
                                   : std::uint8_t{0u};
                        if (tree_node != plan.root())
                        {
                            const auto parent = plan.parent(tree_node);
                            const auto child_edge = tree.transient_parent_edge(tree_node);
                            const auto parent_edge = tree.transient_parent_twin_edge(tree_node);
                            if (tree.raw_parent(tree_node) != parent ||
                                child_edge == spqrv::invalid_id || parent_edge == spqrv::invalid_id)
                                fail("compact P reciprocal parent binding");
                            auto &seen = direct_seen_.at(tree_node);
                            if (seen)
                                fail("duplicate compact P tree slot");
                            seen = 1u;
                            sink_->push({key, block_, tree_node, parent, child_edge, parent_edge,
                                         p_combos});
                            checked_add(virtual_incidences_, 2u, "2sep virtual incidence overflow");
                            checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                            checked_add(emitted_, 1u, "2sep emitted counter overflow");
                        }
                        if (!separate_internal_factors_)
                        {
                            sink_->push({key, block_, tree_node, tree_node, 0u, 0u, p_combos});
                            checked_add(internal_.p_nodes, 1u, "2sep P-node counter overflow");
                            checked_add(internal_.p_pair_factors, 1u,
                                        "2sep P-pair counter overflow");
                        }
                        return;
                    }

                    if (compiled_s3_sink_ && native_type == 0u && tree_node != plan.root())
                    {
                        const auto parent = plan.parent(tree_node);
                        if (tree.raw_parent(tree_node) != parent)
                            fail("compiled S3 parent changed");
                        auto &seen = direct_seen_.at(tree_node);
                        if (seen)
                            fail("duplicate compiled S3 tree slot");
                        if (sink_->try_push_compiled_s3(block_, tree_node, parent))
                        {
                            // Already checked the first time it was read. Still count every occurrence
                            seen = 1u;
                            checked_add(virtual_incidences_, 2u, "2sep virtual incidence overflow");
                            checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                            checked_add(emitted_, 1u, "2sep emitted counter overflow");
                            TwoSepInternalFactorCertificate factor;
                            factor.s_nodes = factor.s_clique_factors = 1u;
                            factor.s_clique_endpoints = 3u;
                            factor.s_clique_exception_count = factor.s_clique_full_exclusion_count =
                                2u;
                            add_internal_factor_certificate(internal_, factor);
                            return;
                        }
                    }
                    std::array<std::uint32_t, 7> leaf;
                    if (tree.leaf_triangle(tree_node, leaf))
                    {
                        bool native_emitted = false;
                        if (tree_node != plan.root())
                        {
                            const auto parent = plan.parent(tree_node);
                            const auto child_edge = tree.transient_parent_edge(tree_node);
                            const auto parent_edge = tree.transient_parent_twin_edge(tree_node);
                            if (tree.raw_parent(tree_node) != parent || parent != leaf[5] ||
                                child_edge != 2u || parent_edge != leaf[6] ||
                                parent_edge == spqrv::invalid_id)
                                fail("native S3 reciprocal parent binding");
                            auto &seen = direct_seen_.at(tree_node);
                            if (seen)
                                fail("duplicate native S3 tree slot");
                            seen = 1u;
                            if (native_s3_sink_)
                            {
                                if (leaf[1] >= projection_.block_nodes)
                                    fail("native S3 dictionary block mapping");
                                const auto middle =
                                    projection_.to_raw_global(projection_.state, leaf[1]);
                                if (middle >= raw_nodes_ ||
                                    projection_.invalid_raw(projection_.state, middle))
                                    fail("native S3 dictionary raw mapping");
                                native_emitted =
                                    sink_->try_push_native_s3(middle, block_, tree_node, parent);
                            }
                            if (!native_emitted)
                                sink_->push({project_key(leaf[0], leaf[2]), block_, tree_node,
                                             parent, child_edge, parent_edge,
                                             arc_combos(tree_node, parent, leaf[0], leaf[2])});
                            checked_add(virtual_incidences_, 2u, "2sep virtual incidence overflow");
                            checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                            checked_add(emitted_, 1u, "2sep emitted counter overflow");
                        }
                        if (!separate_internal_factors_)
                        {
                            if (native_emitted)
                            {
                                TwoSepInternalFactorCertificate factor;
                                factor.s_nodes = factor.s_clique_factors = 1u;
                                factor.s_clique_endpoints = 3u;
                                factor.s_clique_exception_count =
                                    factor.s_clique_full_exclusion_count = 2u;
                                add_internal_factor_certificate(internal_, factor);
                            }
                            else
                                add_internal_factor_certificate(
                                    internal_, emit_leaf_factor(leaf, tree_node, *sink_));
                        }
                        return;
                    }
                }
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
                        std::uint8_t raw_order = 0u;
                        const auto key = project_key(poles.first, poles.second, &raw_order);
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
                            slot.local_raw_order = raw_order;
                        }
                        checked_add(virtual_incidences_, 2u, "2sep virtual incidence overflow");
                        checked_add(reciprocal_pairs_, 1u, "2sep reciprocal pair overflow");
                        if (emit_arcs_in_postorder_)
                        {
                            // Everything is decoded above, so write the arc now and rerooting need not decode it again
                            CanonicalTwoSepOccurrence occurrence;
                            occurrence.key = key;
                            occurrence.child_edge_index = child_edge;
                            occurrence.parent_edge_index = parent_edge;
                            occurrence.block = block_;
                            occurrence.child_tree_node = tree_node;
                            occurrence.parent_tree_node = parent;
                            occurrence.two_sep_combos =
                                arc_combos(tree_node, parent, poles.first, poles.second, raw_order);
                            sink_->push(occurrence);
                            checked_add(emitted_, 1u, "2sep emitted counter overflow");
                        }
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
                        std::uint8_t raw_order = 0u;
                        const CanonicalTwoSepKey key =
                            project_key(poles.first, poles.second, &raw_order);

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
                            slot.local_raw_order = raw_order;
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
                if (!separate_internal_factors_)
                    fail("separate 2sep factors require their dedicated sink");
                const auto reader = tree.private_reader();
                // The tree data is read only. Scratch, counters and output belong to this thread
                TwoSepInternalFactorScratch scratch;
                TwoSepInternalFactorCertificate result;
                for (auto node : plan.postorder())
                {
                    if (emit_arcs_in_postorder_ && reader.node_type(node) == 1u)
                    {
                        const auto poles = reader.parallel_poles(node);
                        std::uint8_t raw_order = 0u;
                        const auto key = project_key(poles[0], poles[1], &raw_order);
                        sink.push({key, block_, node, node, 0u, 0u,
                                   sides_ ? by_raw_order(two_sep_sides::p_combos(
                                                             *sides_, node, poles[0], poles[1]),
                                                         raw_order)
                                          : std::uint8_t{0u}});
                        checked_add(result.p_nodes, 1u, "2sep P-node counter overflow");
                        checked_add(result.p_pair_factors, 1u, "2sep P-pair counter overflow");
                        continue;
                    }
                    std::array<std::uint32_t, 7> leaf;
                    if (emit_arcs_in_postorder_ && reader.leaf_triangle(node, leaf))
                    {
                        add_internal_factor_certificate(result, emit_leaf_factor(leaf, node, sink));
                        continue;
                    }
                    add_internal_factor_certificate(
                        result,
                        emit_internal_two_sep_factor(reader.node_type(node), reader.skeleton(node),
                                                     node, projection_, block_, sink, scratch));
                }
                return result;
            }

            // Call before the separation pair pass starts. nullptr means no end sides
            void bind_sides(const TwoSepSideState *sides) noexcept
            {
                sides_ = sides != nullptr && sides->valid() ? sides : nullptr;
                projection_.sides = sides_;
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
                if (emit_arcs_in_postorder_)
                {
                    if (direct_seen_.at(child) != 1u)
                        fail("2sep reroot slot");
                    return;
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
                    std::uint8_t raw_order = 0u;
                    occurrence.key = project_key(poles.first, poles.second, &raw_order);
                    occurrence.two_sep_combos =
                        arc_combos(child, parent, poles.first, poles.second, raw_order);
                }
                else
                {
                    const TwoSepArcSlot &slot = slots_.at(child);
                    if (slot.seen_mask != 3u || slot.parent != parent)
                        fail("2sep reroot slot");
                    occurrence.key = slot.key;
                    occurrence.child_edge_index = slot.child_edge;
                    occurrence.parent_edge_index = slot.parent_edge;
                    if (sides_)
                    {
                        // 0 and 1 select the table's low then high order
                        const auto lo_hi =
                            two_sep_sides::arc_combos(*sides_, child, parent, 0u, 1u);
                        occurrence.two_sep_combos =
                            slot.local_raw_order ? lo_hi
                                                 : signed_endpoints::transpose_combo_set(lo_hi);
                    }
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
            bool emit_arcs_in_postorder_ = false;
            bool native_s3_sink_ = false;
            bool compiled_s3_sink_ = false;
            TwoSepInternalFactorCertificate
            emit_leaf_factor(const std::array<std::uint32_t, 7> &leaf, std::uint32_t node,
                             CanonicalTwoSepSink &sink) const
            {
                // Series leaf x z y plus virtual edge y to x. Emit the full clique, not one pair
                std::array<std::pair<std::uint64_t, unsigned>, 3> projected;
                for (unsigned i = 0; i < 3u; ++i)
                {
                    if (leaf[i] >= projection_.block_nodes)
                        fail("native S3 block mapping");
                    const auto raw = projection_.to_raw_global(projection_.state, leaf[i]);
                    if (raw >= raw_nodes_ || projection_.invalid_raw(projection_.state, raw))
                        fail("native S3 raw mapping");
                    projected[i] = {raw, i};
                }
                const auto swap_ordered = [&](unsigned a, unsigned b)
                {
                    if (projected[b].first < projected[a].first)
                        std::swap(projected[a], projected[b]);
                };
                swap_ordered(0, 1);
                swap_ordered(1, 2);
                swap_ordered(0, 1);
                std::array<std::uint64_t, 3> endpoints;
                unsigned interior = 3u;
                for (unsigned i = 0; i < 3u; ++i)
                {
                    if (i && projected[i - 1u].first == projected[i].first)
                        fail("native S3 raw endpoints not distinct");
                    endpoints[i] = projected[i].first;
                    if (projected[i].second == 1u)
                        interior = i;
                }
                std::array<spqr_topology::RawTopologyCliqueException, 2> exceptions{};
                unsigned count = 0u;
                for (unsigned a = 0; a < 3u; ++a)
                    for (unsigned b = a + 1u; b < 3u; ++b)
                    {
                        if (a != interior && b != interior)
                            continue;
                        auto &exception = exceptions[count++];
                        exception.first_index = a;
                        exception.second_index = b;
                        exception.topology_mask_override = 0u;
                    }
                CanonicalTwoSepCliqueView clique;
                clique.endpoints = endpoints.data();
                clique.endpoint_count = 3u;
                clique.full_exclusions = exceptions.data();
                clique.full_exclusion_count = 2u;
                clique.block = block_;
                clique.tree_node = node;
                // Sides of the cycle x z y. Edge r3 joins x and z, r4 joins z and y
                // and the parent edge closes the cycle from y back to x
                std::array<std::uint8_t, 3> ports{};
                std::array<spqr_topology::RawTopologyCliqueException, 1> side_exclusion{};
                if (sides_)
                {
                    std::array<std::uint32_t, 3> sorted{};
                    for (unsigned i = 0; i < 3u; ++i)
                        sorted[projected[i].second] = i;
                    const auto &s = *sides_;
                    const auto real = [&](std::uint32_t edge, std::uint32_t at)
                    { return s.table.real_side(s.table.state, edge, at); };
                    const auto x = leaf[0], z = leaf[1], y = leaf[2];
                    namespace se = haplobubble::signed_endpoints;
                    ports[sorted[1]] = se::port(real(leaf[3], z), real(leaf[4], z));
                    ports[sorted[2]] =
                        se::port(real(leaf[4], y), two_sep_sides::outside_sides(s, node, y, x));
                    ports[sorted[0]] =
                        se::port(two_sep_sides::outside_sides(s, node, x, y), real(leaf[3], x));
                    clique.endpoint_ports = ports.data();
                    {
                        auto a = sorted[0], b = sorted[2];
                        if (b < a)
                            std::swap(a, b);
                        side_exclusion[0].first_index = a;
                        side_exclusion[0].second_index = b;
                        side_exclusion[0].topology_mask_override = 0u;
                        clique.side_exclusions = side_exclusion.data();
                        clique.side_exclusion_count = 1u;
                    }
                }
                sink.push_clique(clique);
                TwoSepInternalFactorCertificate result;
                result.s_nodes = result.s_clique_factors = 1u;
                result.s_clique_endpoints = 3u;
                result.s_clique_exception_count = result.s_clique_full_exclusion_count = 2u;
                return result;
            }
            std::uint8_t oriented(std::uint8_t combos_xy, std::uint32_t x, std::uint32_t y) const
            {
                return two_sep_sides::raw_order(combos_xy,
                                                projection_.to_raw_global(projection_.state, x),
                                                projection_.to_raw_global(projection_.state, y));
            }

            static std::uint8_t by_raw_order(std::uint8_t combos_xy,
                                             std::uint8_t raw_order) noexcept
            {
                return raw_order ? combos_xy : signed_endpoints::transpose_combo_set(combos_xy);
            }

            std::uint8_t arc_combos(std::uint32_t child, std::uint32_t parent, std::uint32_t x,
                                    std::uint32_t y, std::uint8_t raw_order) const
            {
                if (!sides_)
                    return 0u;
                return by_raw_order(two_sep_sides::arc_combos(*sides_, child, parent, x, y),
                                    raw_order);
            }

            std::uint8_t arc_combos(std::uint32_t child, std::uint32_t parent, std::uint32_t x,
                                    std::uint32_t y) const
            {
                if (!sides_)
                    return 0u;
                return oriented(two_sep_sides::arc_combos(*sides_, child, parent, x, y), x, y);
            }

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

            // If given, raw_order is set to 1 when the first pole has the smaller global id
            // This saves a second lookup
            CanonicalTwoSepKey project_key(std::uint32_t first_pole, std::uint32_t second_pole,
                                           std::uint8_t *raw_order = nullptr) const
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
                if (raw_order)
                    *raw_order = first < second ? 1u : 0u;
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
            const TwoSepSideState *sides_ = nullptr;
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

        // Signed separation pair sides read the snarl side table, so the snarl code runs first
        std::uint8_t borrowed_node_type(const void *tree, std::uint32_t node)
        {
            return static_cast<const spqrv::BorrowedSpqrTree *>(tree)->node_type(node);
        }

        std::uint32_t borrowed_parent(const void *tree, std::uint32_t node)
        {
            return static_cast<const spqrv::BorrowedSpqrTree *>(tree)->raw_parent(node);
        }

        bool sided_two_sep_sinks(const CanonicalTwoSepSink &sink,
                                 const IntraRawOutputs *intra) noexcept
        {
            // With minimality and signed output, sides come only from the minimality code
            if (signed_endpoints::narrow_minimum_sides())
                return false;
            const bool sided = sink.wants_signed_endpoints();
            return sided || (intra && intra->two_sep_factors &&
                             intra->two_sep_factors->wants_signed_endpoints());
        }

        TwoSepSideState block_two_sep_sides(const SnarlWorkspace &snarl,
                                            const spqrv::BorrowedSpqrTree &tree,
                                            std::uint64_t block, std::uint64_t tree_nodes)
        {
            TwoSepSideState sides;
            sides.table = snarl.side_table(block, tree_nodes);
            if (!sides.table.valid())
                fail("signed 2sep sides: snarl side table incomplete");
            sides.tree = &tree;
            sides.node_type = &borrowed_node_type;
            sides.parent = &borrowed_parent;
            signed_endpoints::counters().side_table_blocks.fetch_add(1u, std::memory_order_relaxed);
            return sides;
        }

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

        SpqrTopologyCertificate
        run_two_sep_traversal(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                              SpqrRerootWorkspace<EmptyCombinedState> &reroot,
                              TwoSepRerootPolicy &two_sep, TwoSepAdapter &adapter,
                              std::future<TwoSepInternalFactorCertificate> *factor_future)
        {
            struct DiscardRawTopologySink final : RawTopologySink
            {
                void push_pair(const RawTopologyPair &) override {}
                void push_clique(const RawTopologyCliqueView &) override {}
            } discard;
            if (!two_sep.emits_arcs_in_postorder())
                return run_spqr_reroot(tree, plan, reroot, discard, adapter);
            // Pairs were already written in postorder and begin_reroot checks them all,
            // so skip the preorder pass
            require_spqr_traversal_plan_binding(tree, plan);
            SpqrTopologyCertificate coverage;
            coverage.tree_nodes = plan.tree_node_count();
            coverage.tree_arcs = plan.tree_arc_count();
            for (const auto node : plan.postorder())
            {
                two_sep.postorder(tree, plan, node);
                ++coverage.postorder_visits;
            }
            if (coverage.postorder_visits != coverage.tree_nodes)
                fail("compact 2sep postorder coverage");
            if (adapter.log_phases)
                trace_owned_raw_block(adapter.global_block, "two_sep_postorder",
                                      elapsed_seconds(adapter.post_begin));
            if (factor_future && factor_future->valid())
                two_sep.supply_internal_certificate(factor_future->get());
            two_sep.begin_reroot(tree, plan, plan.root());
            // Set the counts directly instead of visiting, because begin_reroot already checked every node and arc
            coverage.preorder_visits = coverage.tree_nodes;
            coverage.reroot_edges = coverage.tree_arcs;
            coverage.trees = 1u;
            if (adapter.log_phases)
                adapter.reroot_begin = ProfileClock::now();
            return coverage;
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

    void
    OwnedRawTopologyWorkspace::share_shard_cache_from(OwnedRawTopologyWorkspace &owner,
                                                      const topov::MappedTopologyView &topology)
    {
        if (!impl_ || !owner.impl_)
            fail("moved-from workspace for shared shard metadata");
        impl_->ultrabubble.share_shard_cache_from(owner.impl_->ultrabubble, topology);
    }

    SideTableView
    OwnedRawTopologyWorkspace::minimum_side_table(std::uint64_t block,
                                                  std::uint64_t tree_nodes) const noexcept
    {
        return impl_ ? impl_->snarl.side_table(block, tree_nodes) : SideTableView{};
    }

    void OwnedRawTopologyWorkspace::release_minimum_side_table() noexcept
    {
        if (impl_)
            impl_->snarl.release_side_table();
    }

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
            if (native_two_pole_block(block))
            {
                workspace.impl_->snarl.emit_native_two_pole_block(topology, block, topology_output);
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
        // Sides need the snarl pass (and ultrabubble pass) first, then the 2 separation pass
        const bool sided = sided_two_sep_sinks(two_sep_output, nullptr);
        // The minimality check for signed output also reads the side table, after this block
        const bool keep_sides = signed_endpoints::narrow_minimum_sides();
        workspace.impl_->snarl.request_side_table(sided || keep_sides);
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
        RawCombinedPolicy combined(sided ? nullptr : &two_sep, &snarl, &ultrabubble,
                                   ultrabubble_output != nullptr, global_block);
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
        if (sided)
        {
            const TwoSepSideState sides = block_two_sep_sides(workspace.impl_->snarl, *tree,
                                                              block.block, plan.tree_node_count());
            two_sep.bind_sides(&sides);
            TwoSepAdapter adapter{two_sep, nullptr, global_block, false, {}, {}};
            (void)run_two_sep_traversal(*tree, plan, workspace.impl_->reroot, two_sep, adapter,
                                        nullptr);
            two_sep.bind_sides(nullptr);
            if (!keep_sides)
                workspace.impl_->snarl.release_side_table();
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
        const IntraRawOutputs *intra, bool concurrent_policies, MacroSnarlRunner macro_snarl_runner)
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
            if (native_two_pole_block(block))
            {
                workspace.impl_->snarl.emit_native_two_pole_block(topology, block, snarl_output);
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
        if (!nontrivial || !tree->valid() || tree->block() != block.block ||
            tree->input_edge_count() != block.input_edge_end - block.input_edge_begin)
        {
            fail("parallel owned raw SPQR/TOPOLOGY block binding");
        }

        result.tree_backed = 1u;
        const bool profile = profile_owned_raw_block_for(global_block);
        const auto total_begin = profile ? ProfileClock::now() : ProfileClock::time_point{};
        const std::uint64_t block_input_edges = block.input_edge_end - block.input_edge_begin;
        const bool profile_memory =
            block_input_edges >= (1u << 20u) && bfcore::profile_query_memory_enabled();
        const auto mark = [&](const char *stage)
        {
            if (!profile_memory)
                return;
            bfcore::profile_query_memory(stage, tree->tree_node_count(), block_input_edges);
            bfcore::profile_query_columns(
                stage, {{"snarl_scratch", workspace.impl_->snarl.scratch_bytes()},
                        {"ub_scratch", workspace.impl_->ultrabubble.scratch_bytes()},
                        {"two_sep_scratch", workspace.impl_->two_sep_internal.scratch_bytes()},
                        {"reroot_scratch",
                         static_cast<std::uint64_t>(workspace.impl_->reroot.capacity())}});
        };
        mark("raw_block_begin");
        const SpqrTraversalPlan plan = build_spqr_traversal_plan(*tree);
        mark("raw_block_plan_built");

        std::optional<SpqrSubtreeSchedule> subtree_schedule;
        if (intra)
        {
            const auto schedule_begin = profile ? ProfileClock::now() : ProfileClock::time_point{};
            subtree_schedule.emplace(*tree, plan, static_cast<std::uint32_t>(intra->snarls.size()));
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
        bool native_snarl_used = false; // read only after future.get() joins
        // Signed sides need the snarl side table, and the snarl code fills it more cheaply.
        // BF_SIGNED_MACRO_SIDES_DP=1 keeps the other snarl code plus an extra pass for sides
        const bool sided = sided_two_sep_sinks(two_sep_output, intra);
        const bool keep_sides = signed_endpoints::narrow_minimum_sides();
        const bool side_table = sided || keep_sides;
        const bool macro_snarls =
            macro_snarl_runner &&
            (!side_table || std::getenv("BF_SIGNED_MACRO_SIDES_DP") != nullptr);
        const auto snarl_task = [&]()
        {
            if (macro_snarls)
            {
                CountingRawTopologySink counted(snarl_output);
                const auto started = profile ? ProfileClock::now() : ProfileClock::time_point{};
                native_snarl_used = macro_snarl_runner(
                    *tree, topology, block, workspace.impl_->snarl,
                    intra ? static_cast<std::uint32_t>(intra->snarls.size()) : 1u, counted);
                if (native_snarl_used)
                {
                    if (profile)
                        trace_owned_raw_block(global_block, "snarl_macro_direct",
                                              elapsed_seconds(started));
                    SpqrTopologyCertificate emitted;
                    emitted.pair_factors = counted.pair_factors();
                    emitted.clique_factors = counted.clique_factors();
                    emitted.clique_endpoints = counted.clique_endpoints();
                    emitted.clique_exceptions = counted.clique_exceptions();
                    return emitted;
                }
            }
            if (intra)
            {
                const auto started = profile ? ProfileClock::now() : ProfileClock::time_point{};
                const auto value =
                    run_parallel_spqr_snarl_kernel(*tree, topology, block, plan, *subtree_schedule,
                                                   workspace.impl_->snarl, intra->snarls);
                if (profile)
                    trace_owned_raw_block(global_block, "snarl_phased", elapsed_seconds(started));
                return value;
            }
            return run_spqr_snarl_kernel(*tree, topology, block, plan, workspace.impl_->snarl,
                                         snarl_output);
        };
        const auto ultrabubble_task = [&]()
        {
            if (intra)
            {
                const auto started = profile ? ProfileClock::now() : ProfileClock::time_point{};
                const auto value = run_parallel_spqr_ultrabubble_kernel(
                    *tree, topology, block, plan, *subtree_schedule, workspace.impl_->ultrabubble,
                    intra->ultrabubbles, intra->signed_ultrabubbles);
                if (profile)
                    trace_owned_raw_block(global_block, "ultrabubble_phased",
                                          elapsed_seconds(started));
                return value;
            }
            return run_spqr_ultrabubble_kernel(*tree, topology, block, plan,
                                               workspace.impl_->ultrabubble,
                                               ultrabubble_topology_output, ultrabubble_output);
        };
        // In deferred mode call the tasks directly, because a deferred future only adds allocations.
        // Order is separation pairs, snarls, ultrabubbles. Snarls go first if signed sides are needed
        workspace.impl_->snarl.request_side_table(side_table);
        const bool direct_policies = launch == std::launch::deferred;
        std::future<SpqrTopologyCertificate> snarl_future, ultrabubble_future;
        if (!direct_policies)
        {
            snarl_future = std::async(launch, snarl_task);
            ultrabubble_future = std::async(launch, ultrabubble_task);
        }
        std::optional<SpqrTopologyCertificate> snarl_done;
        std::optional<TwoSepSideState> sides;
        // Extra pass just for end sides, because the snarl code on the SP compressed graph skips the main DP
        const auto side_table_dp = [&]
        {
            const auto started = profile ? ProfileClock::now() : ProfileClock::time_point{};
            workspace.impl_->snarl.compute_side_table(*tree, topology, block, plan);
            signed_endpoints::counters().side_table_fallback_blocks.fetch_add(
                1u, std::memory_order_relaxed);
            if (profile)
                trace_owned_raw_block(global_block, "snarl_side_table_dp",
                                      elapsed_seconds(started));
        };
        mark("raw_block_schedule_built");
        // No pair sides are needed, so run the snarl and ultrabubble passes first
        // Their memory peak then comes before the separation pair rows
        std::optional<SpqrTopologyCertificate> ultrabubble_done;
        const void *const two_sep_object = dynamic_cast<const void *>(&two_sep_output);
        const auto shares_two_sep = [&](const auto *sink)
        { return sink != nullptr && dynamic_cast<const void *>(sink) == two_sep_object; };
        bool kernel_sinks_distinct = !shares_two_sep(&snarl_output) &&
                                     !shares_two_sep(&ultrabubble_topology_output) &&
                                     !shares_two_sep(ultrabubble_output);
        if (intra)
        {
            for (const auto *lane : intra->snarls)
                kernel_sinks_distinct &= !shares_two_sep(lane);
            for (const auto *lane : intra->ultrabubbles)
                kernel_sinks_distinct &= !shares_two_sep(lane);
            for (const auto *lane : intra->signed_ultrabubbles)
                kernel_sinks_distinct &= !shares_two_sep(lane);
        }
        const bool kernels_first = direct_policies && !sided && kernel_sinks_distinct &&
                                   std::getenv("BF_DISABLE_WIDE32_C0_AFTER_KERNELS") == nullptr;
        if (kernels_first)
        {
            snarl_done = snarl_task();
            // Only for minimality with signed output. It reads the table after this block's tasks finish
            if (keep_sides && native_snarl_used)
                side_table_dp();
            mark("raw_block_snarl_done");
            ultrabubble_done = ultrabubble_task();
            mark("raw_block_ub_done");
        }
        if (sided)
        {
            snarl_done = direct_policies ? snarl_task() : snarl_future.get();
            mark("raw_block_snarl_done");
            if (native_snarl_used)
                side_table_dp();
            sides.emplace(block_two_sep_sides(workspace.impl_->snarl, *tree, block.block,
                                              plan.tree_node_count()));
            mark("raw_block_two_sep_sides_bound");
        }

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
        if (sided)
            two_sep.bind_sides(&*sides);
        mark("raw_block_two_sep_prepared");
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
            run_two_sep_traversal(*tree, plan, workspace.impl_->reroot, two_sep, two_sep_adapter,
                                  separate_factors ? &factor_future : nullptr);
        result.two_sep = two_sep.finish();
        mark("raw_block_two_sep_finished");
        if (profile_two_sep_phases)
        {
            trace_owned_raw_block(global_block, "two_sep_reroot",
                                  elapsed_seconds(two_sep_adapter.reroot_begin));
            trace_owned_raw_block(global_block, "two_sep_total", elapsed_seconds(two_sep_begin));
        }
        if (intra && intra->snarls.size() == 1u)
            two_sep.release_completed_scratch();
        if (sided)
        {
            two_sep.bind_sides(nullptr);
            sides.reset();
            if (!keep_sides)
                workspace.impl_->snarl.release_side_table();
        }

        mark("raw_block_two_sep_released");
        const SpqrTopologyCertificate snarl_traversal = snarl_done        ? *snarl_done
                                                        : direct_policies ? snarl_task()
                                                                          : snarl_future.get();
        if (keep_sides && !sided && native_snarl_used && !kernels_first)
            side_table_dp();
        mark("raw_block_snarl_joined");
        const SpqrTopologyCertificate ultrabubble_traversal = ultrabubble_done ? *ultrabubble_done
                                                              : direct_policies
                                                                  ? ultrabubble_task()
                                                                  : ultrabubble_future.get();
        mark("raw_block_ub_joined");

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
        if ((!native_snarl_used && !same_traversal(two_sep_traversal, snarl_traversal)) ||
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
        if (native_snarl_used)
        {
            // Take node visit counts from the separation pair pass
            // The compressed snarl pass did not visit nodes
            result.traversal = two_sep_traversal;
            result.traversal.pair_factors = snarl_traversal.pair_factors;
            result.traversal.clique_factors = snarl_traversal.clique_factors;
            result.traversal.clique_endpoints = snarl_traversal.clique_endpoints;
            result.traversal.clique_exceptions = snarl_traversal.clique_exceptions;
        }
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

    void validate_mapped_shard_bindings(const spqr_partition_index::MappedPartitionViews &mapped,
                                        bool require_dir_spqr)
    {
        const std::uint64_t raw_nodes = mapped.index().global_counts().nodes;
        if (raw_nodes == 0u || mapped.shard_count() == 0u)
        {
            fail("empty raw graph or shard catalogue");
        }
        AllTopologyCertificate certificate;
        const std::vector<BoundShard> shards =
            bind_all_shards_once(mapped, raw_nodes, certificate, false);
        if (!require_dir_spqr)
            return;
        for (std::uint64_t shard_index = 0u; shard_index != shards.size(); ++shard_index)
        {
            (void)splitv::bind_dir_spqr_tree_for_shard(
                mapped.index(), shard_index, splitv::GraphProfile::oriented_bidirected, false);
        }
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
