// Finds snarls, superbubbles and ultrabubbles with the SPQR tree of each block, and the cycle checks this needs.
// Haplobubbles are not searched here. They are bubble pairs found here, sorted later with the haplotype paths.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/spqr_bubbles.hpp"
#include "util/haplobubble.hpp"
#include "util/spqr_partition_views.hpp"

// Finds snarls on the SPQR tree and emits the factors for each cut.
namespace haplobubble::spqr_topology
{
    namespace
    {

        namespace spqrv = spqr_partition_index::spqr_view;
        namespace topov = spqr_partition_index::topology_view;

        constexpr std::uint32_t invalid32 = std::numeric_limits<std::uint32_t>::max();
        constexpr std::uint8_t node_type_s = 0u;
        constexpr std::uint8_t node_type_p = 1u;
        constexpr std::uint8_t node_type_r = 2u;

        constexpr std::uint8_t snarl_mask() noexcept
        {
            return static_cast<std::uint8_t>(haplobubble::TopologySnarl);
        }

        enum class Sign : std::uint8_t
        {
            plus = 0u,
            minus = 1u,
            none = 2u,
        };

        struct OrientedEndpoint
        {
            std::uint32_t node = invalid32; // local to this section
            Sign sign = Sign::none;
        };

        struct SCutSides
        {
            OrientedEndpoint previous;
            OrientedEndpoint next;
        };

        struct Counts
        {
            std::uint64_t plus = 0;
            std::uint64_t minus = 0;
        };

        struct BoundaryState
        {
            std::array<std::uint32_t, 2> pole{{invalid32, invalid32}}; // local to the block
            std::array<Counts, 2> counts{};

            bool valid() const noexcept { return pole[0] != invalid32 && pole[1] != invalid32; }
        };

        struct SnarlNodeState
        {
            BoundaryState down{};
            BoundaryState up{};
            std::array<std::uint32_t, 3> s_cuts{{invalid32, invalid32, invalid32}};
            std::uint8_t s_cut_count = 0;
        };

        inline Sign source_sign(std::uint8_t orientation)
        {
            if ((orientation & ~std::uint8_t{3u}) != 0u)
            {
                throw std::runtime_error("TOPOLOGY edge orientation is invalid");
            }
            return (orientation & 1u) != 0u ? Sign::minus : Sign::plus;
        }

        inline Sign target_sign(std::uint8_t orientation)
        {
            if ((orientation & ~std::uint8_t{3u}) != 0u)
            {
                throw std::runtime_error("TOPOLOGY edge orientation is invalid");
            }
            return (orientation & 2u) != 0u ? Sign::plus : Sign::minus;
        }

        inline std::uint8_t visit_bit(Sign sign) noexcept
        {
            return sign == Sign::plus ? 2u : sign == Sign::minus ? 1u : 0u;
        }

        inline Sign opposite(Sign sign) noexcept
        {
            return sign == Sign::plus ? Sign::minus : sign == Sign::minus ? Sign::plus : Sign::none;
        }

        inline void add(Counts &counts, Sign sign)
        {
            if (sign == Sign::plus)
            {
                ++counts.plus;
            }
            else if (sign == Sign::minus)
            {
                ++counts.minus;
            }
        }

        inline void add(Counts &target, const Counts &source)
        {
            if (target.plus > std::numeric_limits<std::uint64_t>::max() - source.plus ||
                target.minus > std::numeric_limits<std::uint64_t>::max() - source.minus)
            {
                throw std::overflow_error("snarl pole degree overflow");
            }
            target.plus += source.plus;
            target.minus += source.minus;
        }

        inline Counts subtract(const Counts &total, const Counts &part)
        {
            if (part.plus > total.plus || part.minus > total.minus)
            {
                throw std::runtime_error("inconsistent SPQR reroot pole counts");
            }
            return {total.plus - part.plus, total.minus - part.minus};
        }

        inline bool mixed(const Counts &counts) noexcept
        {
            return counts.plus != 0u && counts.minus != 0u;
        }

        inline Sign unique_sign(const Counts &counts) noexcept
        {
            if (counts.plus != 0u && counts.minus == 0u)
                return Sign::plus;
            if (counts.minus != 0u && counts.plus == 0u)
                return Sign::minus;
            return Sign::none;
        }

        inline const Counts *counts_at(const BoundaryState &state,
                                       std::uint32_t block_node) noexcept
        {
            if (state.pole[0] == block_node)
                return &state.counts[0];
            if (state.pole[1] == block_node)
                return &state.counts[1];
            return nullptr;
        }

        inline std::uint32_t bad_class(const topov::TopologyNodeRecord &node) noexcept
        {
            return (node.reserved & topov::node_snarl_ready_bad_class_mask) >>
                   topov::node_snarl_ready_bad_class_shift;
        }

        inline bool pair_less(const std::pair<std::uint64_t, std::uint64_t> &first,
                              const std::pair<std::uint64_t, std::uint64_t> &second)
        {
            return first.first < second.first ||
                   (first.first == second.first && first.second < second.second);
        }

        inline std::uint64_t saturating_add_bytes(std::uint64_t first,
                                                  std::uint64_t second) noexcept
        {
            const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
            return second > maximum - first ? maximum : first + second;
        }

        inline std::uint64_t saturating_size_bytes(std::size_t count, std::size_t width) noexcept
        {
            const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
            if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t))
            {
                if (count > static_cast<std::size_t>(maximum))
                    return maximum;
            }
            const std::uint64_t converted = static_cast<std::uint64_t>(count);
            const std::uint64_t converted_width = static_cast<std::uint64_t>(width);
            if (converted_width != 0u && converted > maximum / converted_width)
            {
                return maximum;
            }
            return converted * converted_width;
        }

        template <class Value>
        std::uint64_t saturating_vector_capacity_bytes(const std::vector<Value> &values) noexcept
        {
            return saturating_size_bytes(values.capacity(), sizeof(Value));
        }

    }

    struct SnarlWorkspace::Impl
    {
        const spqrv::BorrowedSpqrTree *tree = nullptr;
        const topov::MappedTopologyView *topology = nullptr;
        const SpqrTraversalPlan *plan = nullptr;
        topov::TopologyBlockRecord block{};

        topov::MappedColumn<topov::TopologyNodeRecord> nodes{};
        topov::MappedColumn<topov::TopologyEdgeRecord> edges{};
        topov::MappedColumn<std::uint64_t> csr_offsets{};
        topov::MappedColumn<topov::TopologyArcRecord> csr_arcs{};
        topov::MappedColumn<std::uint32_t> block_nodes{};
        topov::MappedColumn<std::uint8_t> degree_codes{};
        topov::MappedColumn<std::uint8_t> input_orientations{};
        topov::MappedColumn<topov::TopologyEndpointRecord> input_endpoints{};

        SpqrRerootWorkspace<SnarlNodeState> states;
        std::vector<std::uint32_t> p_pending_s_neighbors;
        std::vector<std::uint8_t> p_status;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> s_memberships;
        std::vector<Counts> local_counts;
        std::unordered_map<std::uint64_t, std::uint32_t> unique_neighbors;

        std::vector<std::uint32_t> s_cycle_nodes;
        std::vector<std::uint32_t> s_cycle_edges;
        std::vector<SCutSides> s_cuts;
        std::vector<OrientedEndpoint> cut_oriented;
        std::vector<std::uint64_t> clique_endpoints;
        std::vector<std::uint64_t> clique_group_offsets;
        std::vector<std::uint32_t> clique_single_nodes;
        std::vector<RawTopologyCliqueException> clique_exceptions;
        std::vector<std::tuple<std::uint64_t, std::uint32_t, Sign>> oriented_raw;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> candidate_index_pairs;

        std::vector<std::uint8_t> component_state;
        std::vector<std::pair<std::uint32_t, std::uint8_t>> dfs_stack;
        std::vector<std::uint8_t> side_masks;
        std::vector<std::uint32_t> touched_nodes;
        std::vector<std::pair<std::uint32_t, Sign>> side_stack;

        std::uint64_t p_remaining = 0;
        std::uint64_t reroot_seen = 0;
        bool reroot_begun = false;
        bool is_prepared = false;
        bool is_finished = false;

        std::uint64_t scratch_bytes() const noexcept
        {
            std::uint64_t total = 0u;
            const auto include = [&](std::uint64_t bytes)
            { total = saturating_add_bytes(total, bytes); };
            include(saturating_size_bytes(states.capacity(), sizeof(SnarlNodeState)));
            include(saturating_vector_capacity_bytes(p_pending_s_neighbors));
            include(saturating_vector_capacity_bytes(p_status));
            include(saturating_vector_capacity_bytes(s_memberships));
            include(saturating_vector_capacity_bytes(local_counts));
            include(saturating_vector_capacity_bytes(s_cycle_nodes));
            include(saturating_vector_capacity_bytes(s_cycle_edges));
            include(saturating_vector_capacity_bytes(s_cuts));
            include(saturating_vector_capacity_bytes(cut_oriented));
            include(saturating_vector_capacity_bytes(clique_endpoints));
            include(saturating_vector_capacity_bytes(clique_group_offsets));
            include(saturating_vector_capacity_bytes(clique_single_nodes));
            include(saturating_vector_capacity_bytes(clique_exceptions));
            include(saturating_vector_capacity_bytes(oriented_raw));
            include(saturating_vector_capacity_bytes(candidate_index_pairs));
            include(saturating_vector_capacity_bytes(component_state));
            include(saturating_vector_capacity_bytes(dfs_stack));
            include(saturating_vector_capacity_bytes(side_masks));
            include(saturating_vector_capacity_bytes(touched_nodes));
            include(saturating_vector_capacity_bytes(side_stack));

            using NeighborMap = decltype(unique_neighbors);
            constexpr std::size_t charged_entry_width =
                sizeof(NeighborMap::value_type) + 3u * sizeof(void *);
            include(saturating_size_bytes(unique_neighbors.size(), charged_entry_width));
            include(saturating_size_bytes(unique_neighbors.bucket_count(), sizeof(void *)));
            return total;
        }

        std::uint64_t block_node_count() const noexcept
        {
            return block.node_end - block.node_begin;
        }

        std::uint64_t input_edge_count() const noexcept
        {
            return block.input_edge_end - block.input_edge_begin;
        }

        std::uint32_t topology_node(std::uint32_t block_local) const
        {
            if (block_local >= block_node_count())
            {
                throw std::out_of_range("snarl block-local node");
            }
            return block_nodes.at(block.node_begin + block_local);
        }

        std::uint64_t raw_node(std::uint32_t topology_local) const
        {
            if (topology == nullptr || topology_local >= nodes.size)
            {
                throw std::out_of_range("snarl TOPOLOGY node");
            }
            return topology->global_node(topology_local);
        }

        const topov::TopologyNodeRecord &node_record(std::uint32_t node) const
        {
            return nodes.at(node);
        }

        bool trash(std::uint32_t node) const
        {
            return (node_record(node).flags & topov::node_trash_flag) != 0u;
        }

        bool tip(std::uint32_t node) const
        {
            return (node_record(node).flags & topov::node_tip_flag) != 0u;
        }

        bool cut(std::uint32_t node) const
        {
            return (node_record(node).flags & topov::node_cut_flag) != 0u;
        }

        bool good_cut(std::uint32_t node) const
        {
            const auto &record = node_record(node);
            return (record.flags & topov::node_cut_flag) != 0u && bad_class(record) == 0u;
        }

        bool dangling_outside(std::uint32_t node) const
        {
            const auto &record = node_record(node);
            if ((record.flags & topov::node_cut_flag) == 0u)
                return false;
            const std::uint32_t bad = bad_class(record);
            if (bad >= 2u)
                return true;
            if (bad == 1u)
            {
                const std::uint32_t last = record.reserved & topov::node_snarl_ready_last_bad_mask;
                return last != block.block;
            }
            return false;
        }

        topov::TopologyEndpointRecord input_endpoint(std::uint32_t edge) const
        {
            if (edge >= input_edge_count())
            {
                throw std::out_of_range("snarl block input edge");
            }
            return input_endpoints.at(block.input_edge_begin + edge);
        }

        std::uint8_t input_orientation(std::uint32_t edge) const
        {
            if (edge >= input_edge_count())
            {
                throw std::out_of_range("snarl block input orientation");
            }
            return input_orientations.at(block.input_edge_begin + edge);
        }

        Sign input_sign_at(std::uint32_t edge, std::uint32_t block_local) const
        {
            const auto endpoints = input_endpoint(edge);
            const std::uint8_t orientation = input_orientation(edge);
            if (endpoints.source == block_local)
                return source_sign(orientation);
            if (endpoints.target == block_local)
                return target_sign(orientation);
            return Sign::none;
        }

        Counts input_counts_at(std::uint32_t edge, std::uint32_t block_local) const
        {
            Counts result;
            const auto endpoints = input_endpoint(edge);
            const std::uint8_t orientation = input_orientation(edge);
            if (endpoints.source == block_local)
                add(result, source_sign(orientation));
            if (endpoints.target == block_local)
            {
                add(result, endpoints.source == endpoints.target ? source_sign(orientation)
                                                                 : target_sign(orientation));
            }
            return result;
        }

        const BoundaryState &neighbor_side(std::uint32_t owner, std::uint32_t neighbor) const
        {
            if (owner != plan->root() && plan->parent(owner) == neighbor)
            {
                return states[owner].up;
            }
            if (plan->parent(neighbor) == owner)
            {
                return states[neighbor].down;
            }
            throw std::runtime_error("SPQR virtual twin is not a traversal neighbor");
        }

        std::uint32_t find_virtual_to(const spqrv::BorrowedSpqrSkeleton &skeleton,
                                      std::uint32_t neighbor) const
        {
            std::uint32_t found = invalid32;
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                if (!skeleton.is_virtual(edge))
                    continue;
                if (skeleton.virtual_twin(edge).tree_node != neighbor)
                    continue;
                if (found != invalid32)
                {
                    throw std::runtime_error("duplicate SPQR virtual edge to neighbor");
                }
                found = edge;
            }
            if (found == invalid32)
            {
                throw std::runtime_error("missing SPQR virtual edge to neighbor");
            }
            return found;
        }

        void merge_boundary(BoundaryState &target, const BoundaryState &source) const
        {
            if (!source.valid())
            {
                throw std::runtime_error("missing child SPQR boundary state");
            }
            for (std::size_t pole = 0; pole < target.pole.size(); ++pole)
            {
                const Counts *contribution = counts_at(source, target.pole[pole]);
                if (contribution != nullptr)
                    add(target.counts[pole], *contribution);
            }
        }

        void compute_down(std::uint32_t node)
        {
            if (node == plan->root())
                return;
            const std::uint32_t parent = plan->parent(node);
            const auto skeleton = tree->skeleton(node);
            const std::uint32_t parent_edge = find_virtual_to(skeleton, parent);
            const auto &boundary_edge = skeleton.edge(parent_edge);

            BoundaryState state;
            state.pole[0] = skeleton.original(boundary_edge.target);
            state.pole[1] = skeleton.original(boundary_edge.source);

            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint32_t input = skeleton.real_edge(edge);
                    for (std::size_t pole = 0; pole < state.pole.size(); ++pole)
                    {
                        add(state.counts[pole], input_counts_at(input, state.pole[pole]));
                    }
                    continue;
                }
                const std::uint32_t neighbor = skeleton.virtual_twin(edge).tree_node;
                if (neighbor == parent)
                    continue;
                merge_boundary(state, states[neighbor].down);
            }
            states[node].down = state;
        }

        void compute_up(std::uint32_t parent, std::uint32_t child)
        {
            const auto skeleton = tree->skeleton(parent);
            const std::uint32_t child_edge = find_virtual_to(skeleton, child);
            const BoundaryState &child_side = states[child].down;
            if (!child_side.valid())
            {
                throw std::runtime_error("missing child boundary before reroot");
            }

            local_counts.assign(skeleton.node_count(), Counts{});
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                const auto &record = skeleton.edge(edge);
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint32_t input = skeleton.real_edge(edge);
                    const std::uint32_t source_block = skeleton.original(record.source);
                    const std::uint32_t target_block = skeleton.original(record.target);
                    add(local_counts.at(record.source), input_sign_at(input, source_block));
                    add(local_counts.at(record.target), input_sign_at(input, target_block));
                    continue;
                }

                const std::uint32_t neighbor = skeleton.virtual_twin(edge).tree_node;
                const BoundaryState &contribution = neighbor_side(parent, neighbor);
                const std::uint32_t source_block = skeleton.original(record.source);
                const std::uint32_t target_block = skeleton.original(record.target);
                const Counts *at_source = counts_at(contribution, source_block);
                const Counts *at_target = counts_at(contribution, target_block);
                if (at_source == nullptr || at_target == nullptr)
                {
                    throw std::runtime_error("SPQR virtual poles disagree");
                }
                add(local_counts.at(record.source), *at_source);
                add(local_counts.at(record.target), *at_target);
            }

            BoundaryState result;
            result.pole = child_side.pole;
            const auto &target_edge = skeleton.edge(child_edge);
            for (std::size_t pole = 0; pole < result.pole.size(); ++pole)
            {
                std::uint32_t local = invalid32;
                if (skeleton.original(target_edge.source) == result.pole[pole])
                {
                    local = target_edge.source;
                }
                else if (skeleton.original(target_edge.target) == result.pole[pole])
                {
                    local = target_edge.target;
                }
                if (local == invalid32)
                {
                    throw std::runtime_error("reroot boundary pole is absent");
                }
                const Counts *excluded = counts_at(child_side, result.pole[pole]);
                if (excluded == nullptr)
                {
                    throw std::runtime_error("reroot excluded pole is absent");
                }
                result.counts[pole] = subtract(local_counts.at(local), *excluded);
            }
            states[child].up = result;
        }

        std::pair<std::uint64_t, std::uint64_t> csr_range(std::uint32_t node) const
        {
            if (node >= nodes.size || static_cast<std::uint64_t>(node) + 1u >= csr_offsets.size)
            {
                throw std::out_of_range("TOPOLOGY CSR node");
            }
            const std::uint64_t begin = csr_offsets.at(node);
            const std::uint64_t end = csr_offsets.at(static_cast<std::uint64_t>(node) + 1u);
            if (begin > end || end > csr_arcs.size)
            {
                throw std::runtime_error("TOPOLOGY CSR offsets are invalid");
            }
            return {begin, end};
        }

        std::pair<Sign, Sign> arc_signs(std::uint32_t from,
                                        const topov::TopologyArcRecord &arc) const
        {
            if (arc.edge >= edges.size || arc.neighbor >= nodes.size ||
                (arc.flags & ~topov::allowed_arc_flags) != 0u)
            {
                throw std::runtime_error("TOPOLOGY CSR arc is invalid");
            }
            const auto &edge = edges.at(arc.edge);
            const Sign first = source_sign(edge.orientation);
            const Sign second = target_sign(edge.orientation);
            if (edge.source == edge.target)
            {
                if (edge.source != from || arc.neighbor != from)
                {
                    throw std::runtime_error("TOPOLOGY self-loop arc mismatch");
                }
                if (arc.flags == topov::arc_self_loop_first_flag)
                {
                    return {first, second};
                }
                if (arc.flags == topov::arc_self_loop_second_flag)
                {
                    return {second, first};
                }
                throw std::runtime_error("TOPOLOGY self-loop incidence is missing");
            }
            if (arc.flags != 0u)
            {
                throw std::runtime_error("TOPOLOGY non-loop arc has flags");
            }
            if (edge.source == from && edge.target == arc.neighbor)
            {
                return {first, second};
            }
            if (edge.target == from && edge.source == arc.neighbor)
            {
                return {second, first};
            }
            throw std::runtime_error("TOPOLOGY CSR arc does not match its edge");
        }

        std::uint32_t unique_neighbor(std::uint32_t node, Sign sign)
        {
            if (sign == Sign::none)
                return invalid32;
            const std::uint64_t key = (static_cast<std::uint64_t>(node) << 1u) |
                                      static_cast<std::uint64_t>(sign == Sign::minus);
            const auto cached = unique_neighbors.find(key);
            if (cached != unique_neighbors.end())
                return cached->second;

            std::uint32_t slot = invalid32;
            bool ambiguous = false;
            const auto add_candidate =
                [&](std::uint32_t candidate, std::uint32_t &current, bool &many)
            {
                if (many)
                    return;
                if (current == invalid32 || current == candidate)
                {
                    current = candidate;
                }
                else
                {
                    many = true;
                }
            };

            const auto range = csr_range(node);
            for (std::uint64_t i = range.first; i < range.second && !ambiguous; ++i)
            {
                const auto &arc = csr_arcs.at(i);
                if (arc_signs(node, arc).first != sign)
                    continue;
                if (!trash(arc.neighbor))
                {
                    add_candidate(arc.neighbor, slot, ambiguous);
                    continue;
                }
                const auto trash_range = csr_range(arc.neighbor);
                for (std::uint64_t j = trash_range.first; j < trash_range.second && !ambiguous; ++j)
                {
                    const auto &through = csr_arcs.at(j);
                    if (through.neighbor == node || trash(through.neighbor))
                        continue;
                    add_candidate(through.neighbor, slot, ambiguous);
                }
            }
            if (ambiguous)
                slot = invalid32;
            unique_neighbors.emplace(key, slot);
            return slot;
        }

        bool oriented_pair_nontrivial(const OrientedEndpoint &first, const OrientedEndpoint &second)
        {
            if (first.node == invalid32 || second.node == invalid32 || first.sign == Sign::none ||
                second.sign == Sign::none)
            {
                return true;
            }
            return unique_neighbor(first.node, first.sign) != second.node ||
                   unique_neighbor(second.node, second.sign) != first.node;
        }

        void push_pair(RawTopologySink &sink, const OrientedEndpoint &first,
                       const OrientedEndpoint &second)
        {
            if (first.node == invalid32 || second.node == invalid32 || first.node == second.node ||
                trash(first.node) || trash(second.node))
            {
                return;
            }
            const std::uint64_t first_raw = raw_node(first.node);
            const std::uint64_t second_raw = raw_node(second.node);
            if (first_raw == second_raw)
                return;
            const bool nontrivial = oriented_pair_nontrivial(first, second);
            sink.push_pair(make_raw_topology_pair(first_raw, second_raw, snarl_mask(),
                                                  nontrivial ? snarl_mask() : 0u));
        }

        void push_p_factor(RawTopologySink &sink, const OrientedEndpoint &first,
                           const OrientedEndpoint &second, std::uint64_t factor_id)
        {
            if (first.node == invalid32 || second.node == invalid32 || first.node == second.node ||
                trash(first.node) || trash(second.node))
            {
                return;
            }
            clique_endpoints.clear();
            clique_endpoints.push_back(raw_node(first.node));
            clique_endpoints.push_back(raw_node(second.node));
            if (clique_endpoints[0] == clique_endpoints[1])
                return;
            if (clique_endpoints[1] < clique_endpoints[0])
            {
                std::swap(clique_endpoints[0], clique_endpoints[1]);
            }
            const bool nontrivial = oriented_pair_nontrivial(first, second);
            sink.push_clique(make_raw_topology_clique_view(
                clique_endpoints.data(), clique_endpoints.size(), snarl_mask(),
                nontrivial ? snarl_mask() : 0u, factor_id));
        }

        Sign skeleton_edge_sign(std::uint32_t owner, const spqrv::BorrowedSpqrSkeleton &skeleton,
                                std::uint32_t local_edge, std::uint32_t block_node) const
        {
            if (!skeleton.is_virtual(local_edge))
            {
                return input_sign_at(skeleton.real_edge(local_edge), block_node);
            }
            const std::uint32_t neighbor = skeleton.virtual_twin(local_edge).tree_node;
            const BoundaryState &state = neighbor_side(owner, neighbor);
            const Counts *counts = counts_at(state, block_node);
            return counts == nullptr ? Sign::none : unique_sign(*counts);
        }

        std::uint32_t other_endpoint(const spqrv::SpqrSkeletonEdgeRecord &edge,
                                     std::uint32_t node) const
        {
            if (edge.source == node)
                return edge.target;
            if (edge.target == node)
                return edge.source;
            throw std::runtime_error("skeleton incidence endpoint mismatch");
        }

        bool mixed_self_loop(std::uint32_t node)
        {
            const auto range = csr_range(node);
            for (std::uint64_t i = range.first; i < range.second; ++i)
            {
                const auto &arc = csr_arcs.at(i);
                const auto &edge = edges.at(arc.edge);
                if (edge.source != node || edge.target != node)
                    continue;
                const auto signs = arc_signs(node, arc);
                if (signs.first != signs.second)
                    return true;
            }
            return false;
        }

        bool verify_small_component(const OrientedEndpoint &left, const OrientedEndpoint &right)
        {
            constexpr std::size_t max_touched = 1024u;
            const std::uint32_t max_node = std::max(left.node, right.node);
            if (side_masks.size() <= max_node)
            {
                side_masks.resize(static_cast<std::size_t>(max_node) + 1u, 0u);
            }
            touched_nodes.clear();
            side_stack.clear();

            const auto clear = [&]()
            {
                for (const std::uint32_t node : touched_nodes)
                {
                    side_masks[node] = 0u;
                }
                touched_nodes.clear();
            };
            const auto set_side = [&](std::uint32_t node, Sign sign)
            {
                if (side_masks.size() <= node)
                {
                    side_masks.resize(static_cast<std::size_t>(node) + 1u, 0u);
                }
                const std::uint8_t bit =
                    static_cast<std::uint8_t>(1u << (sign == Sign::minus ? 1u : 0u));
                if ((side_masks[node] & bit) != 0u)
                    return false;
                if (side_masks[node] == 0u)
                    touched_nodes.push_back(node);
                side_masks[node] |= bit;
                return true;
            };

            set_side(left.node, left.sign);
            side_stack.push_back({left.node, left.sign});
            for (std::size_t position = 0; position < side_stack.size(); ++position)
            {
                const auto current = side_stack[position];
                const bool boundary = current.first == left.node || current.first == right.node;
                if (!boundary)
                {
                    const Sign other = opposite(current.second);
                    if (set_side(current.first, other))
                    {
                        side_stack.push_back({current.first, other});
                    }
                }
                const auto range = csr_range(current.first);
                for (std::uint64_t i = range.first; i < range.second; ++i)
                {
                    const auto &arc = csr_arcs.at(i);
                    const auto signs = arc_signs(current.first, arc);
                    if (signs.first != current.second)
                        continue;
                    if (set_side(arc.neighbor, signs.second))
                    {
                        side_stack.push_back({arc.neighbor, signs.second});
                    }
                    if (touched_nodes.size() > max_touched)
                    {
                        clear();
                        return false;
                    }
                }
            }

            const auto seen = [&](std::uint32_t node, Sign sign)
            {
                if (node >= side_masks.size())
                    return false;
                const std::uint8_t bit =
                    static_cast<std::uint8_t>(1u << (sign == Sign::minus ? 1u : 0u));
                return (side_masks[node] & bit) != 0u;
            };
            const bool result = seen(right.node, right.sign) &&
                                !seen(left.node, opposite(left.sign)) &&
                                !seen(right.node, opposite(right.sign));
            clear();
            return result;
        }

        void emit_s(std::uint32_t node, RawTopologySink &sink)
        {
            auto &node_state = states[node];
            node_state.s_cut_count = 0;
            const auto skeleton = tree->skeleton(node);
            if (skeleton.node_count() < 2u || skeleton.edge_count() < 2u)
                return;

            auto &cycle_nodes = s_cycle_nodes;
            auto &cycle_edges = s_cycle_edges;
            cycle_nodes.clear();
            cycle_edges.clear();
            cycle_nodes.reserve(skeleton.node_count());
            cycle_edges.reserve(skeleton.node_count());

            std::uint32_t current = 0u;
            std::uint32_t previous_edge = invalid32;
            for (std::uint32_t step = 0; step <= skeleton.node_count(); ++step)
            {
                cycle_nodes.push_back(current);
                const auto incidences = skeleton.incidences(current);
                std::uint32_t chosen = invalid32;
                for (const std::uint32_t edge : incidences)
                {
                    if (edge == previous_edge)
                        continue;
                    chosen = edge;
                    break;
                }
                if (chosen == invalid32)
                    return;
                const std::uint32_t next = other_endpoint(skeleton.edge(chosen), current);
                cycle_edges.push_back(chosen);
                if (next == cycle_nodes.front())
                    break;
                previous_edge = chosen;
                current = next;
                if (step == skeleton.node_count())
                    return;
            }
            if (cycle_nodes.size() != skeleton.node_count() ||
                cycle_edges.size() != cycle_nodes.size())
            {
                return;
            }

            auto &cuts = s_cuts;
            cuts.clear();
            cuts.reserve(cycle_nodes.size());

            for (std::size_t i = 0; i < cycle_nodes.size(); ++i)
            {
                const std::uint32_t block_local = skeleton.original(cycle_nodes[i]);
                const std::uint32_t topology_local = topology_node(block_local);
                const auto &record = node_record(topology_local);
                bool eligible =
                    ((record.flags & topov::node_cut_flag) != 0u && bad_class(record) == 1u) ||
                    ((record.flags & topov::node_cut_flag) == 0u);
                const std::uint32_t previous =
                    cycle_edges[(i + cycle_edges.size() - 1u) % cycle_edges.size()];
                const std::uint32_t next = cycle_edges[i];
                const Sign previous_sign =
                    skeleton_edge_sign(node, skeleton, previous, block_local);
                const Sign next_sign = skeleton_edge_sign(node, skeleton, next, block_local);
                eligible = eligible && previous_sign != Sign::none && next_sign != Sign::none &&
                           previous_sign != next_sign;
                if (!eligible)
                    continue;

                if (node_state.s_cut_count < node_state.s_cuts.size())
                {
                    node_state.s_cuts[node_state.s_cut_count++] = topology_local;
                }
                cuts.push_back({{topology_local, previous_sign}, {topology_local, next_sign}});
            }

            if (cuts.size() < 2u)
                return;
            for (std::size_t i = 0; i < cuts.size(); ++i)
            {
                const auto &left = cuts[i];
                const auto &right = cuts[(i + 1u) % cuts.size()];
                push_pair(sink, left.next, right.previous);
            }

            if (cuts.size() < 3u)
                return;
            for (std::size_t i = 0; i < cuts.size(); ++i)
            {
                if (!mixed_self_loop(cuts[i].previous.node) ||
                    cuts[i].previous.sign == cuts[i].next.sign)
                {
                    continue;
                }
                const OrientedEndpoint &first = cuts[(i + cuts.size() - 1u) % cuts.size()].next;
                const OrientedEndpoint &second = cuts[(i + 1u) % cuts.size()].previous;
                if (first.node == second.node)
                    continue;
                if (verify_small_component(first, second))
                {
                    push_pair(sink, first, second);
                }
            }
        }

        static constexpr std::uint8_t p_structural_ready_bit = 1u;
        static constexpr std::uint8_t p_emitted_bit = 2u;

        void maybe_emit_p(std::uint32_t node, RawTopologySink &sink)
        {
            if (tree->node_type(node) != node_type_p)
                return;
            std::uint8_t &status = p_status.at(node);
            if ((status & p_emitted_bit) != 0u || (status & p_structural_ready_bit) == 0u ||
                p_pending_s_neighbors.at(node) != 0u)
            {
                return;
            }
            emit_p(node, sink);
            status |= p_emitted_bit;
            if (p_remaining == 0u)
            {
                throw std::logic_error("snarl P-node readiness underflow");
            }
            --p_remaining;
        }

        void release_s_neighbor(std::uint32_t p_node, RawTopologySink &sink)
        {
            if (tree->node_type(p_node) != node_type_p)
            {
                throw std::logic_error("snarl S notification target is not P");
            }
            std::uint32_t &pending = p_pending_s_neighbors.at(p_node);
            if (pending == 0u)
            {
                throw std::logic_error("snarl P-node S readiness underflow");
            }
            --pending;
            maybe_emit_p(p_node, sink);
        }

        void mark_tree_node_ready(std::uint32_t node, RawTopologySink &sink)
        {
            const std::uint8_t type = tree->node_type(node);
            if (type == node_type_s)
            {
                emit_s(node, sink);
                if (node != plan->root())
                {
                    const std::uint32_t parent = plan->parent(node);
                    if (tree->node_type(parent) == node_type_p)
                    {
                        release_s_neighbor(parent, sink);
                    }
                }
                for (const std::uint32_t child : plan->children(node))
                {
                    if (tree->node_type(child) == node_type_p)
                    {
                        release_s_neighbor(child, sink);
                    }
                }
                return;
            }
            if (type == node_type_p)
            {
                std::uint8_t &status = p_status.at(node);
                if ((status & p_structural_ready_bit) != 0u)
                {
                    throw std::logic_error("snarl P-node became ready twice");
                }
                status |= p_structural_ready_bit;
                maybe_emit_p(node, sink);
            }
        }

        void emit_rr(std::uint32_t parent, std::uint32_t child, RawTopologySink &sink)
        {
            if (tree->node_type(parent) != node_type_r || tree->node_type(child) != node_type_r)
            {
                return;
            }
            const BoundaryState &down = states[child].down;
            const BoundaryState &up = states[child].up;
            if (!down.valid() || !up.valid())
                return;
            for (const auto &counts : down.counts)
                if (mixed(counts))
                    return;
            for (const auto &counts : up.counts)
                if (mixed(counts))
                    return;

            const std::uint32_t first = topology_node(down.pole[0]);
            const std::uint32_t second = topology_node(down.pole[1]);
            if (dangling_outside(first) || dangling_outside(second))
                return;

            const auto state_sign = [](const BoundaryState &state, std::uint32_t pole)
            {
                const Counts *counts = counts_at(state, pole);
                if (counts == nullptr)
                    return Sign::none;
                // An empty side counts as minus
                return counts->plus != 0u ? Sign::plus : Sign::minus;
            };
            const Sign first_down = state_sign(down, down.pole[0]);
            const Sign first_up = state_sign(up, down.pole[0]);
            const Sign second_down = state_sign(down, down.pole[1]);
            const Sign second_up = state_sign(up, down.pole[1]);
            if (first_down == first_up || second_down == second_up)
                return;
            push_pair(sink, {first, first_down}, {second, second_down});
            push_pair(sink, {first, first_up}, {second, second_up});
        }

        void emit_p(std::uint32_t node, RawTopologySink &sink)
        {
            const auto skeleton = tree->skeleton(node);
            if (skeleton.node_count() < 2u)
                return;
            const std::uint32_t left_block = skeleton.original(0u);
            const std::uint32_t right_block = skeleton.original(1u);
            const std::uint32_t left_node = topology_node(left_block);
            const std::uint32_t right_node = topology_node(right_block);
            if (dangling_outside(left_node) || dangling_outside(right_node))
                return;

            std::array<std::uint64_t, 2> left_count{{0, 0}};
            std::array<std::uint64_t, 2> right_count{{0, 0}};
            std::array<std::array<std::uint64_t, 2>, 2> both{};
            std::array<std::array<std::uint32_t, 2>, 2> first_edge{
                {{{invalid32, invalid32}}, {{invalid32, invalid32}}}};

            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                Sign left = Sign::none;
                Sign right = Sign::none;
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint32_t input = skeleton.real_edge(edge);
                    left = input_sign_at(input, left_block);
                    right = input_sign_at(input, right_block);
                }
                else
                {
                    const std::uint32_t neighbor = skeleton.virtual_twin(edge).tree_node;
                    const BoundaryState &state = neighbor_side(node, neighbor);
                    const Counts *left_counts = counts_at(state, left_block);
                    const Counts *right_counts = counts_at(state, right_block);
                    if (left_counts == nullptr || right_counts == nullptr)
                    {
                        throw std::runtime_error("P-node virtual poles disagree");
                    }
                    if (mixed(*left_counts) || mixed(*right_counts))
                        return;
                    left = unique_sign(*left_counts);
                    right = unique_sign(*right_counts);
                }
                const int li = left == Sign::plus ? 0 : left == Sign::minus ? 1 : -1;
                const int ri = right == Sign::plus ? 0 : right == Sign::minus ? 1 : -1;
                if (li >= 0)
                    ++left_count[static_cast<std::size_t>(li)];
                if (ri >= 0)
                    ++right_count[static_cast<std::size_t>(ri)];
                if (li >= 0 && ri >= 0)
                {
                    auto &count = both[static_cast<std::size_t>(li)][static_cast<std::size_t>(ri)];
                    if (count == 0u)
                    {
                        first_edge[static_cast<std::size_t>(li)][static_cast<std::size_t>(ri)] =
                            edge;
                    }
                    ++count;
                }
            }

            for (std::size_t li = 0; li < 2u; ++li)
            {
                for (std::size_t ri = 0; ri < 2u; ++ri)
                {
                    const std::uint64_t shared = both[li][ri];
                    if (shared == 0u || left_count[li] != shared || right_count[ri] != shared)
                    {
                        continue;
                    }
                    if (shared == 1u)
                    {
                        const std::uint32_t edge = first_edge[li][ri];
                        if (edge != invalid32 && skeleton.is_virtual(edge))
                        {
                            const std::uint32_t neighbor = skeleton.virtual_twin(edge).tree_node;
                            if (tree->node_type(neighbor) == node_type_s)
                            {
                                const auto &neighbor_state = states[neighbor];
                                bool ok = true;
                                for (std::uint8_t i = 0; i < neighbor_state.s_cut_count; ++i)
                                {
                                    const std::uint32_t cut_node = neighbor_state.s_cuts[i];
                                    if (cut_node != left_node && cut_node != right_node)
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                                if (!ok)
                                    continue;
                            }
                        }
                    }
                    const Sign left = li == 0u ? Sign::plus : Sign::minus;
                    const Sign right = ri == 0u ? Sign::plus : Sign::minus;
                    const std::uint64_t factor_id =
                        (static_cast<std::uint64_t>(node) << 2u) | (li << 1u) | ri;
                    push_p_factor(sink, {left_node, left}, {right_node, right}, factor_id);
                }
            }
        }

        bool share_s_node(std::uint32_t first, std::uint32_t second) const
        {
            const auto range = [&](std::uint32_t node)
            {
                const auto begin = std::lower_bound(s_memberships.begin(), s_memberships.end(),
                                                    std::make_pair(node, std::uint32_t{0}));
                const auto end = std::upper_bound(
                    s_memberships.begin(), s_memberships.end(),
                    std::make_pair(node, std::numeric_limits<std::uint32_t>::max()));
                return std::make_pair(begin, end);
            };
            const auto a = range(first);
            const auto b = range(second);
            auto i = a.first;
            auto j = b.first;
            while (i != a.second && j != b.second)
            {
                if (i->second == j->second)
                    return true;
                if (i->second < j->second)
                    ++i;
                else
                    ++j;
            }
            return false;
        }

        void emit_e(RawTopologySink &sink)
        {
            if (degree_codes.size < block.node_end)
            {
                throw std::runtime_error("TOPOLOGY block degree codes are truncated");
            }
            for (std::uint32_t edge = 0; edge < input_edge_count(); ++edge)
            {
                const auto endpoints = input_endpoint(edge);
                const std::uint32_t left = topology_node(endpoints.source);
                const std::uint32_t right = topology_node(endpoints.target);
                if (trash(left) || trash(right) || tip(left) || tip(right) ||
                    dangling_outside(left) || dangling_outside(right))
                {
                    continue;
                }

                const std::uint8_t left_code = degree_codes.at(block.node_begin + endpoints.source);
                const std::uint8_t right_code =
                    degree_codes.at(block.node_begin + endpoints.target);
                const int left_plus = topov::decode_block_node_degree_plus(left_code);
                const int left_minus = topov::decode_block_node_degree_minus(left_code);
                const int right_plus = endpoints.source == endpoints.target
                                           ? left_plus
                                           : topov::decode_block_node_degree_plus(right_code);
                const int right_minus = endpoints.source == endpoints.target
                                            ? left_minus
                                            : topov::decode_block_node_degree_minus(right_code);
                const Sign edge_left = source_sign(input_orientation(edge));
                const Sign edge_right = endpoints.source == endpoints.target
                                            ? edge_left
                                            : target_sign(input_orientation(edge));

                const auto check = [](int plus, int minus, Sign wanted, Sign edge_sign)
                {
                    if (wanted == Sign::plus)
                    {
                        if (edge_sign == Sign::plus)
                        {
                            return plus - 1 == 0 && minus > 0;
                        }
                        return minus - 1 == 0 && plus > 0;
                    }
                    if (edge_sign == Sign::minus)
                    {
                        return minus - 1 == 0 && plus > 0;
                    }
                    return plus - 1 == 0 && minus > 0;
                };
                const auto test = [&](Sign left_sign, Sign right_sign, bool flipped)
                {
                    if (!check(left_plus, left_minus, left_sign, edge_left) ||
                        !check(right_plus, right_minus, right_sign, edge_right))
                    {
                        return;
                    }
                    if (flipped && share_s_node(endpoints.source, endpoints.target))
                    {
                        return;
                    }
                    push_pair(sink, {left, left_sign}, {right, right_sign});
                };
                test(edge_left, edge_right, false);
                test(opposite(edge_left), opposite(edge_right), true);
            }
        }

        void finish(RawTopologySink &)
        {
            if (!is_prepared || is_finished)
                return;
            if (p_remaining != 0u)
            {
                throw std::logic_error("snarl P-node readiness is incomplete");
            }
            is_finished = true;
        }

        void validate_and_prepare(const spqrv::BorrowedSpqrTree &borrowed_tree,
                                  const topov::MappedTopologyView &mapped_topology,
                                  const topov::TopologyBlockRecord &topology_block,
                                  const SpqrTraversalPlan &traversal_plan)
        {
            require_spqr_traversal_plan_binding(borrowed_tree, traversal_plan);
            if (!mapped_topology.valid() || topology_block.block != borrowed_tree.block() ||
                traversal_plan.block() != borrowed_tree.block())
            {
                throw std::invalid_argument("snarl block/view binding mismatch");
            }
            const std::uint64_t required = topov::required_header_flags |
                                           topov::has_snarl_ready_node_metadata_flag |
                                           topov::has_block_node_degree_codes_flag;
            if ((mapped_topology.header().flags & required) != required)
            {
                throw std::runtime_error("TOPOLOGY lacks snarl-ready columns");
            }

            tree = &borrowed_tree;
            topology = &mapped_topology;
            plan = &traversal_plan;
            block = topology_block;
            nodes = topology->nodes();
            edges = topology->edges();
            csr_offsets = topology->csr_offsets();
            csr_arcs = topology->csr_arcs();
            block_nodes = topology->block_nodes();
            degree_codes = topology->block_node_degree_codes();
            input_orientations = topology->block_input_orientations();
            input_endpoints = topology->block_input_endpoints();

            if (block.node_begin > block.node_end || block.node_end > block_nodes.size ||
                block.node_end > degree_codes.size ||
                block.input_edge_begin > block.input_edge_end ||
                block.input_edge_end > input_orientations.size ||
                block.input_edge_end > input_endpoints.size ||
                input_edge_count() != tree->input_edge_count() ||
                nodes.size != topology->header().node_count || csr_offsets.size != nodes.size + 1u)
            {
                throw std::runtime_error("TOPOLOGY block columns are inconsistent");
            }
            if (block_node_count() > std::numeric_limits<std::uint32_t>::max() ||
                input_edge_count() > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::length_error("snarl block exceeds local id width");
            }
            for (std::uint64_t i = block.node_begin; i < block.node_end; ++i)
            {
                if (block_nodes.at(i) >= nodes.size)
                {
                    throw std::runtime_error("TOPOLOGY block node is out of range");
                }
            }
            for (std::uint64_t i = block.input_edge_begin; i < block.input_edge_end; ++i)
            {
                const auto endpoint = input_endpoints.at(i);
                if (endpoint.source >= block_node_count() ||
                    endpoint.target >= block_node_count() ||
                    (input_orientations.at(i) & ~std::uint8_t{3u}) != 0u)
                {
                    throw std::runtime_error("TOPOLOGY block input edge is invalid");
                }
            }

            states.reset(traversal_plan);
            p_pending_s_neighbors.assign(traversal_plan.tree_node_count(), 0u);
            p_status.assign(traversal_plan.tree_node_count(), 0u);
            p_remaining = 0u;
            s_memberships.clear();
            for (std::uint32_t node = 0; node < traversal_plan.tree_node_count(); ++node)
            {
                const std::uint8_t type = tree->node_type(node);
                if (type > node_type_r)
                {
                    throw std::runtime_error("SPQR node type is invalid");
                }
                if (type == node_type_p)
                {
                    ++p_remaining;
                    std::uint32_t pending = 0u;
                    if (node != traversal_plan.root() &&
                        tree->node_type(traversal_plan.parent(node)) == node_type_s)
                    {
                        ++pending;
                    }
                    for (const std::uint32_t child : traversal_plan.children(node))
                    {
                        if (tree->node_type(child) == node_type_s)
                            ++pending;
                    }
                    p_pending_s_neighbors[node] = pending;
                }
                if (type != node_type_s)
                    continue;
                const auto skeleton = tree->skeleton(node);
                for (const std::uint32_t block_local : skeleton.mapping())
                {
                    if (block_local >= block_node_count())
                    {
                        throw std::runtime_error("SPQR skeleton mapping is out of block");
                    }
                    s_memberships.emplace_back(block_local, node);
                }
            }
            std::sort(s_memberships.begin(), s_memberships.end());
            s_memberships.erase(std::unique(s_memberships.begin(), s_memberships.end()),
                                s_memberships.end());

            unique_neighbors.clear();
            reroot_seen = 0;
            reroot_begun = false;
            is_finished = false;
            is_prepared = true;
        }

        void make_clique_factor(const std::vector<OrientedEndpoint> &oriented,
                                std::uint64_t factor_id, RawTopologySink &sink)
        {
            oriented_raw.clear();
            oriented_raw.reserve(oriented.size());
            for (const auto &endpoint : oriented)
            {
                if (endpoint.node == invalid32 || endpoint.sign == Sign::none ||
                    trash(endpoint.node))
                {
                    continue;
                }
                oriented_raw.emplace_back(raw_node(endpoint.node), endpoint.node, endpoint.sign);
            }
            std::sort(oriented_raw.begin(), oriented_raw.end());
            oriented_raw.erase(std::unique(oriented_raw.begin(), oriented_raw.end()),
                               oriented_raw.end());
            if (oriented_raw.size() < 2u)
                return;

            clique_endpoints.clear();
            clique_group_offsets.clear();
            clique_single_nodes.clear();
            for (std::size_t i = 0; i < oriented_raw.size(); ++i)
            {
                const auto &item = oriented_raw[i];
                const std::uint64_t raw = std::get<0>(item);
                if (clique_endpoints.empty() || clique_endpoints.back() != raw)
                {
                    clique_endpoints.push_back(raw);
                    clique_group_offsets.push_back(static_cast<std::uint64_t>(i));
                    clique_single_nodes.push_back(std::get<1>(item));
                }
                else if (clique_single_nodes.back() != std::get<1>(item))
                {
                    // Several nodes map to the same graph node, so no pair in this group can be trivial
                    clique_single_nodes.back() = invalid32;
                }
            }
            clique_group_offsets.push_back(static_cast<std::uint64_t>(oriented_raw.size()));
            if (clique_endpoints.size() < 2u)
                return;

            candidate_index_pairs.clear();
            for (std::size_t i = 0; i < oriented_raw.size(); ++i)
            {
                const std::uint32_t node = std::get<1>(oriented_raw[i]);
                const Sign sign = std::get<2>(oriented_raw[i]);
                const std::uint32_t neighbor = unique_neighbor(node, sign);
                if (neighbor == invalid32)
                    continue;
                const std::uint64_t neighbor_raw = raw_node(neighbor);
                const auto found = std::lower_bound(clique_endpoints.begin(),
                                                    clique_endpoints.end(), neighbor_raw);
                if (found == clique_endpoints.end() || *found != neighbor_raw)
                    continue;
                const std::uint64_t first = static_cast<std::uint64_t>(
                    std::lower_bound(clique_endpoints.begin(), clique_endpoints.end(),
                                     std::get<0>(oriented_raw[i])) -
                    clique_endpoints.begin());
                const std::uint64_t second =
                    static_cast<std::uint64_t>(found - clique_endpoints.begin());
                if (first == second)
                    continue;
                candidate_index_pairs.push_back(first < second ? std::make_pair(first, second)
                                                               : std::make_pair(second, first));
            }
            std::sort(candidate_index_pairs.begin(), candidate_index_pairs.end(), pair_less);
            candidate_index_pairs.erase(
                std::unique(candidate_index_pairs.begin(), candidate_index_pairs.end()),
                candidate_index_pairs.end());

            clique_exceptions.clear();
            for (const auto &candidate : candidate_index_pairs)
            {
                const std::uint32_t first_node = clique_single_nodes.at(candidate.first);
                const std::uint32_t second_node = clique_single_nodes.at(candidate.second);
                if (first_node == invalid32 || second_node == invalid32)
                    continue;

                bool all_trivial = true;
                const auto check_group = [&](std::uint64_t group, std::uint32_t expected_neighbor)
                {
                    const std::uint64_t begin = clique_group_offsets.at(group);
                    const std::uint64_t end = clique_group_offsets.at(group + 1u);
                    for (std::uint64_t i = begin; i < end; ++i)
                    {
                        const auto &endpoint = oriented_raw.at(i);
                        if (unique_neighbor(std::get<1>(endpoint), std::get<2>(endpoint)) !=
                            expected_neighbor)
                        {
                            return false;
                        }
                    }
                    return true;
                };
                all_trivial = check_group(candidate.first, second_node) &&
                              check_group(candidate.second, first_node);
                if (all_trivial)
                {
                    clique_exceptions.push_back({candidate.first, candidate.second, 0u, {}});
                }
            }

            sink.push_clique(make_raw_topology_clique_view(
                clique_endpoints.data(), clique_endpoints.size(), snarl_mask(), snarl_mask(),
                factor_id, clique_exceptions.empty() ? nullptr : clique_exceptions.data(),
                clique_exceptions.size()));
        }
    };

    SnarlWorkspace::SnarlWorkspace() : impl_(std::make_unique<Impl>()) {}
    SnarlWorkspace::~SnarlWorkspace() = default;
    SnarlWorkspace::SnarlWorkspace(SnarlWorkspace &&) noexcept = default;
    SnarlWorkspace &SnarlWorkspace::operator=(SnarlWorkspace &&) noexcept = default;

    std::uint64_t SnarlWorkspace::scratch_bytes() const noexcept
    {
        return impl_ == nullptr ? 0u : impl_->scratch_bytes();
    }

    SnarlRerootPolicy::SnarlRerootPolicy(SnarlWorkspace &workspace) noexcept
        : workspace_(&workspace)
    {
    }
    SnarlRerootPolicy::~SnarlRerootPolicy() = default;

    void SnarlRerootPolicy::prepare_block(const spqrv::BorrowedSpqrTree &tree,
                                          const topov::MappedTopologyView &topology,
                                          const topov::TopologyBlockRecord &block,
                                          const SpqrTraversalPlan &plan)
    {
        if (workspace_ == nullptr || workspace_->impl_ == nullptr)
        {
            throw std::logic_error("snarl policy has no workspace");
        }
        workspace_->impl_->validate_and_prepare(tree, topology, block, plan);
    }

    void SnarlRerootPolicy::postorder(const spqrv::BorrowedSpqrTree &tree,
                                      const SpqrTraversalPlan &plan, std::uint32_t tree_node,
                                      RawTopologySink &)
    {
        auto &impl = *workspace_->impl_;
        if (!impl.is_prepared || impl.tree != &tree || impl.plan != &plan)
        {
            throw std::logic_error("snarl policy postorder before prepare");
        }
        impl.compute_down(tree_node);
    }

    void SnarlRerootPolicy::begin_reroot(const spqrv::BorrowedSpqrTree &tree,
                                         const SpqrTraversalPlan &plan, std::uint32_t root,
                                         RawTopologySink &sink)
    {
        auto &impl = *workspace_->impl_;
        if (!impl.is_prepared || impl.tree != &tree || impl.plan != &plan || root != plan.root())
        {
            throw std::logic_error("snarl policy root binding mismatch");
        }
        if (impl.reroot_begun || impl.is_finished)
        {
            throw std::logic_error("snarl policy reroot began twice");
        }
        impl.reroot_begun = true;
        impl.emit_e(sink);
        impl.mark_tree_node_ready(root, sink);
        if (plan.tree_arc_count() == 0u)
            impl.finish(sink);
    }

    void SnarlRerootPolicy::reroot(const spqrv::BorrowedSpqrTree &tree,
                                   const SpqrTraversalPlan &plan, std::uint32_t parent,
                                   std::uint32_t child, RawTopologySink &sink)
    {
        auto &impl = *workspace_->impl_;
        if (!impl.is_prepared || impl.tree != &tree || impl.plan != &plan ||
            plan.parent(child) != parent || !impl.reroot_begun || impl.is_finished)
        {
            throw std::logic_error("snarl policy reroot binding mismatch");
        }
        impl.compute_up(parent, child);
        impl.emit_rr(parent, child, sink);
        impl.mark_tree_node_ready(child, sink);
        ++impl.reroot_seen;
        if (impl.reroot_seen == plan.tree_arc_count())
            impl.finish(sink);
    }

    void SnarlRerootPolicy::finish_block(RawTopologySink &sink)
    {
        if (workspace_ == nullptr || workspace_->impl_ == nullptr)
            return;
        workspace_->impl_->finish(sink);
    }

    bool SnarlRerootPolicy::finished() const noexcept
    {
        return workspace_ != nullptr && workspace_->impl_ != nullptr &&
               workspace_->impl_->is_finished;
    }

    SpqrTopologyCertificate emit_cut_snarl_factors(const topov::MappedTopologyView &topology,
                                                   const topov::TopologyComponentRecord &component,
                                                   std::uint64_t component_id,
                                                   SnarlWorkspace &workspace, RawTopologySink &sink)
    {
        if (!topology.valid() || workspace.impl_ == nullptr)
        {
            throw std::invalid_argument("CUT snarl input is not bound");
        }
        const std::uint64_t required =
            topov::required_header_flags | topov::has_snarl_ready_node_metadata_flag;
        if ((topology.header().flags & required) != required)
        {
            throw std::runtime_error("TOPOLOGY lacks CUT snarl columns");
        }

        auto &impl = *workspace.impl_;
        impl.topology = &topology;
        impl.nodes = topology.nodes();
        impl.edges = topology.edges();
        impl.csr_offsets = topology.csr_offsets();
        impl.csr_arcs = topology.csr_arcs();
        impl.unique_neighbors.clear();

        if (component.node_begin > component.node_end || component.node_end > impl.nodes.size ||
            impl.csr_offsets.size != impl.nodes.size + 1u)
        {
            throw std::runtime_error("TOPOLOGY component range is invalid");
        }
        const std::uint64_t count = component.node_end - component.node_begin;
        if (component.node_end >
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1u)
        {
            throw std::length_error("CUT component exceeds TOPOLOGY local id width");
        }
        if (count > std::numeric_limits<std::size_t>::max())
        {
            throw std::length_error("CUT component is too large");
        }

        impl.component_state.assign(static_cast<std::size_t>(count), 0u);
        constexpr std::uint8_t minus_visited = 1u;
        constexpr std::uint8_t plus_visited = 2u;
        constexpr std::uint8_t both_visited = 3u;
        constexpr std::uint8_t stop_node = 4u;
        constexpr std::uint8_t trash_node = 8u;

        for (std::uint64_t node = component.node_begin; node < component.node_end; ++node)
        {
            std::uint8_t flags = 0u;
            const std::uint32_t local = static_cast<std::uint32_t>(node);
            if (impl.good_cut(local) || impl.tip(local))
                flags |= stop_node;
            if (impl.trash(local))
                flags |= trash_node;
            impl.component_state[static_cast<std::size_t>(node - component.node_begin)] = flags;
        }

        CountingRawTopologySink counted(sink);
        for (std::uint64_t start64 = component.node_begin; start64 < component.node_end; ++start64)
        {
            const std::uint32_t start = static_cast<std::uint32_t>(start64);
            for (const std::uint8_t start_bit : {plus_visited, minus_visited})
            {
                std::uint8_t &start_state =
                    impl.component_state[static_cast<std::size_t>(start64 - component.node_begin)];
                if ((start_state & start_bit) != 0u)
                    continue;

                impl.cut_oriented.clear();
                impl.dfs_stack.clear();
                impl.dfs_stack.push_back({start, start_bit});
                while (!impl.dfs_stack.empty())
                {
                    const auto frame = impl.dfs_stack.back();
                    impl.dfs_stack.pop_back();
                    if (frame.first < component.node_begin || frame.first >= component.node_end)
                    {
                        throw std::runtime_error("TOPOLOGY CSR crosses its component range");
                    }
                    std::uint8_t &state = impl.component_state[static_cast<std::size_t>(
                        frame.first - component.node_begin)];
                    const bool stop = (state & stop_node) != 0u;
                    if ((!stop && (state & both_visited) == both_visited) ||
                        (stop && (state & frame.second) != 0u))
                    {
                        continue;
                    }

                    if (stop && (state & trash_node) == 0u)
                    {
                        impl.cut_oriented.push_back(
                            {frame.first, frame.second == plus_visited ? Sign::plus : Sign::minus});
                    }
                    if (stop)
                        state |= frame.second;
                    else
                        state |= both_visited;

                    const bool can_other = !stop;
                    const std::uint8_t other = frame.second ^ both_visited;
                    const auto range = impl.csr_range(frame.first);
                    for (std::uint64_t i = range.first; i < range.second; ++i)
                    {
                        const auto &arc = impl.csr_arcs.at(i);
                        if (arc.neighbor < component.node_begin ||
                            arc.neighbor >= component.node_end)
                        {
                            throw std::runtime_error("TOPOLOGY CSR neighbor leaves component");
                        }
                        const auto signs = impl.arc_signs(frame.first, arc);
                        const std::uint8_t out = visit_bit(signs.first);
                        const std::uint8_t in = visit_bit(signs.second);
                        if (out == 0u || in == 0u ||
                            (out != frame.second && (!can_other || out != other)))
                        {
                            continue;
                        }
                        const std::uint8_t target_state =
                            impl.component_state[static_cast<std::size_t>(arc.neighbor -
                                                                          component.node_begin)];
                        if ((target_state & in) == 0u)
                        {
                            impl.dfs_stack.push_back({arc.neighbor, in});
                        }
                    }
                }

                if (impl.cut_oriented.size() >= 2u)
                {
                    const std::uint64_t factor_id = (start64 - component.node_begin) * 2u +
                                                    (start_bit == minus_visited ? 1u : 0u);
                    // factor_id is only local, and mixing in component_id does not make it globally unique
                    impl.make_clique_factor(impl.cut_oriented,
                                            factor_id ^ (component_id * 0x9e3779b97f4a7c15ull),
                                            counted);
                }
            }
        }

        SpqrTopologyCertificate certificate;
        certificate.pair_factors = counted.pair_factors();
        certificate.clique_factors = counted.clique_factors();
        certificate.clique_endpoints = counted.clique_endpoints();
        certificate.clique_exceptions = counted.clique_exceptions();
        return certificate;
    }

    SpqrTopologyCertificate run_spqr_snarl_kernel(const spqrv::BorrowedSpqrTree &tree,
                                                  const topov::MappedTopologyView &topology,
                                                  const topov::TopologyBlockRecord &block,
                                                  const SpqrTraversalPlan &plan,
                                                  SnarlWorkspace &workspace, RawTopologySink &sink)
    {
        struct EmptyState
        {
        };
        struct Adapter
        {
            SnarlRerootPolicy &policy;

            void postorder(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                           std::uint32_t node, SpqrRerootWorkspace<EmptyState> &,
                           RawTopologySink &sink)
            {
                policy.postorder(tree, plan, node, sink);
            }

            void begin_reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                              std::uint32_t root, SpqrRerootWorkspace<EmptyState> &,
                              RawTopologySink &sink)
            {
                policy.begin_reroot(tree, plan, root, sink);
            }

            void reroot(const spqrv::BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                        std::uint32_t parent, std::uint32_t child,
                        SpqrRerootWorkspace<EmptyState> &, RawTopologySink &sink)
            {
                policy.reroot(tree, plan, parent, child, sink);
            }
        };

        SnarlRerootPolicy policy(workspace);
        policy.prepare_block(tree, topology, block, plan);
        SpqrRerootWorkspace<EmptyState> scheduler_workspace;
        Adapter adapter{policy};
        SpqrTopologyCertificate certificate =
            run_spqr_reroot(tree, plan, scheduler_workspace, sink, adapter);
        policy.finish_block(sink);
        return certificate;
    }

    // Finds superbubbles on the SPQR data, one component at a time, with feedback arc handling.
    namespace
    {

        namespace split_view = spqr_partition_index::split_view;
        namespace spqr_view = spqr_partition_index::spqr_view;
        namespace topology_view = spqr_partition_index::topology_view;

        constexpr std::uint32_t invalid_id = std::numeric_limits<std::uint32_t>::max();
        constexpr std::uint8_t s_node_type = 0u;
        constexpr std::uint8_t p_node_type = 1u;
        constexpr std::uint8_t r_node_type = 2u;

        [[noreturn]] void fail(const char *detail)
        {
            throw std::invalid_argument(std::string("invalid DIRSPQR superbubble component: ") +
                                        detail);
        }

        class DiscardRawTopologySink final : public RawTopologySink
        {
          public:
            void push_pair(const RawTopologyPair &) override {}
            void push_clique(const RawTopologyCliqueView &) override {}
        };

        void checked_add(std::uint64_t &value, std::uint64_t increment, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - increment)
            {
                throw std::overflow_error(detail);
            }
            value += increment;
        }

        struct EdgeState
        {
            std::uint32_t s = invalid_id;
            std::uint32_t t = invalid_id;
            std::uint64_t local_out_s = 0;
            std::uint64_t local_in_t = 0;
            std::uint64_t local_out_t = 0;
            std::uint64_t local_in_s = 0;
            bool global_source_sink = false;
            bool direct_st = false;
            bool direct_ts = false;
            bool leakage = false;
            bool acyclic = true;

            int direction() const noexcept
            {
                if (acyclic && !global_source_sink && local_out_s != 0u && local_in_t != 0u)
                {
                    return 1;
                }
                if (acyclic && !global_source_sink && local_out_t != 0u && local_in_s != 0u)
                {
                    return -1;
                }
                return 0;
            }
        };

        struct TreeNodeState
        {
            EdgeState down{};
            EdgeState up{};
        };

        struct OrientedCandidate
        {
            std::uint32_t source = invalid_id;
            std::uint32_t sink = invalid_id;
        };

        struct SparseCandidateRecord
        {
            std::uint32_t source = invalid_id;
            std::uint32_t sink = invalid_id;
            std::uint32_t next = invalid_id;
        };
        static_assert(sizeof(SparseCandidateRecord) == 12u);

        struct FlatGraphScratch
        {
            std::uint32_t node_count = 0;
            std::vector<std::uint32_t> sources;
            std::vector<std::uint32_t> targets_by_edge;
            std::vector<std::uint64_t> offsets;
            std::vector<std::uint64_t> cursor;
            std::vector<std::uint32_t> csr_targets;
            std::vector<std::uint32_t> csr_edge_ids;
            std::vector<std::uint32_t> indegree;
            std::vector<std::uint32_t> queue;

            void reset(std::uint32_t nodes, std::uint32_t reserve_edges)
            {
                node_count = nodes;
                sources.clear();
                targets_by_edge.clear();
                sources.reserve(reserve_edges);
                targets_by_edge.reserve(reserve_edges);
            }

            std::uint32_t add(std::uint32_t source, std::uint32_t target)
            {
                if (source >= node_count || target >= node_count ||
                    sources.size() >= static_cast<std::size_t>(invalid_id))
                {
                    fail("contracted skeleton edge");
                }
                const std::uint32_t id = static_cast<std::uint32_t>(sources.size());
                sources.push_back(source);
                targets_by_edge.push_back(target);
                return id;
            }

            bool acyclic(const DirectedCsrView &view, std::uint32_t skipped_edge = invalid_id)
            {
                indegree.assign(node_count, 0u);
                for (std::uint64_t position = 0; position < view.edge_count; ++position)
                {
                    if (view.edge_ids[position] != skipped_edge)
                    {
                        ++indegree[view.targets[position]];
                    }
                }
                queue.resize(node_count);
                std::uint32_t head = 0;
                std::uint32_t tail = 0;
                for (std::uint32_t node = 0; node < node_count; ++node)
                {
                    if (indegree[node] == 0u)
                        queue[tail++] = node;
                }
                std::uint32_t seen = 0;
                while (head < tail)
                {
                    const std::uint32_t source = queue[head++];
                    ++seen;
                    for (std::uint64_t position = view.offsets[source];
                         position < view.offsets[static_cast<std::uint64_t>(source) + 1u];
                         ++position)
                    {
                        if (view.edge_ids[position] == skipped_edge)
                            continue;
                        const std::uint32_t target = view.targets[position];
                        if (--indegree[target] == 0u)
                            queue[tail++] = target;
                    }
                }
                return seen == node_count;
            }

            DirectedCsrView materialize_csr()
            {
                offsets.assign(static_cast<std::size_t>(node_count) + 1u, 0u);
                for (const std::uint32_t source : sources)
                {
                    ++offsets[static_cast<std::size_t>(source) + 1u];
                }
                for (std::uint32_t node = 0; node < node_count; ++node)
                {
                    offsets[static_cast<std::size_t>(node) + 1u] += offsets[node];
                }
                csr_targets.resize(sources.size());
                csr_edge_ids.resize(sources.size());
                cursor = offsets;
                for (std::uint32_t edge = 0; edge < sources.size(); ++edge)
                {
                    const std::size_t position = static_cast<std::size_t>(cursor[sources[edge]]++);
                    csr_targets[position] = targets_by_edge[edge];
                    csr_edge_ids[position] = edge;
                }
                return {node_count, static_cast<std::uint64_t>(sources.size()), offsets.data(),
                        csr_targets.empty() ? nullptr : csr_targets.data(),
                        csr_edge_ids.empty() ? nullptr : csr_edge_ids.data()};
            }
        };

        struct VirtualBranch
        {
            std::uint32_t graph_edge = invalid_id;
            std::uint32_t neighbor = invalid_id;
            EdgeState *incoming = nullptr;
            EdgeState *outgoing = nullptr;
        };

        using CandidateOrigin = DirectedRawSuperbubbleOrigin;

        void add_traversal_certificate(SpqrTopologyCertificate &total,
                                       const SpqrTopologyCertificate &part)
        {
            if (total.certificate_version != part.certificate_version)
            {
                throw std::logic_error("SPQR certificate version mismatch");
            }
            checked_add(total.trees, part.trees, "SPQR tree counter overflow");
            checked_add(total.tree_nodes, part.tree_nodes, "SPQR tree-node counter overflow");
            checked_add(total.tree_arcs, part.tree_arcs, "SPQR tree-arc counter overflow");
            checked_add(total.postorder_visits, part.postorder_visits,
                        "SPQR postorder counter overflow");
            checked_add(total.preorder_visits, part.preorder_visits,
                        "SPQR preorder counter overflow");
            checked_add(total.reroot_edges, part.reroot_edges, "SPQR reroot counter overflow");
            checked_add(total.pair_factors, part.pair_factors, "SPQR pair counter overflow");
            checked_add(total.clique_factors, part.clique_factors, "SPQR clique counter overflow");
            checked_add(total.clique_endpoints, part.clique_endpoints,
                        "SPQR clique-endpoint counter overflow");
            checked_add(total.clique_exceptions, part.clique_exceptions,
                        "SPQR clique-exception counter overflow");
        }

    }

    struct SuperbubbleWorkspace::Impl
    {
        std::uint32_t component_begin = 0;
        std::uint32_t component_end = 0;
        std::vector<std::uint8_t> entry_used;
        std::vector<std::uint8_t> exit_used;
        std::vector<OrientedCandidate> mini_pending;
        DirectedRawSuperbubbleSink *directed_sink = nullptr;

        SpqrRerootWorkspace<TreeNodeState> reroot;
        std::vector<std::uint32_t> block_to_skeleton;
        std::vector<std::uint32_t> mapped_block_vertices;
        std::vector<std::uint64_t> local_in;
        std::vector<std::uint64_t> local_out;
        std::vector<std::uint8_t> local_source_sink;
        std::vector<std::uint8_t> local_leakage;
        FlatGraphScratch graph;
        DirectedFeedbackArcWorkspace feedback_workspace;
        std::vector<std::uint8_t> feedback_mark;
        std::vector<VirtualBranch> branches;
        // Node ids match StaticSPQRTree. Results are written in two phases,
        // tree edges by child id, then tree nodes by node id
        std::vector<std::uint32_t> candidate_heads;
        std::vector<std::uint32_t> candidate_tails;
        std::vector<std::uint8_t> candidate_counts;
        std::vector<SparseCandidateRecord> candidate_records;
        std::vector<std::uint8_t> edge_slot_ready;
        std::vector<std::uint8_t> p_slot_ready;
        std::uint32_t active_tree_nodes = 0;
        std::uint32_t active_tree_root = invalid_id;
        std::uint32_t next_edge_slot = 0;
        std::uint32_t next_p_slot = 0;
        bool edge_phase_complete = false;

        std::vector<const EdgeState *> good_s;
        std::vector<const EdgeState *> good_t;

        std::vector<std::uint64_t> block_offsets;
        std::vector<std::uint64_t> block_cursor;
        std::vector<std::uint32_t> block_adjacency;
        std::vector<std::uint32_t> component_arc_sources;
        std::vector<std::uint64_t> block_indegree;
        std::vector<std::uint32_t> block_queue;
        std::vector<std::uint8_t> block_seen;
        std::uint64_t contracted_csr_materialization_count = 0;
        std::uint64_t contracted_csr_reuse_count = 0;
        std::uint64_t feedback_cyclic_skeleton_count = 0;
        std::uint64_t feedback_csr_materialization_count = 0;
        std::uint64_t feedback_csr_reuse_count = 0;

        void reset_component(std::uint32_t begin, std::uint32_t end)
        {
            component_begin = begin;
            component_end = end;
            const std::size_t count = static_cast<std::size_t>(end - begin);
            entry_used.assign(count, 0u);
            exit_used.assign(count, 0u);
            mini_pending.clear();
            contracted_csr_materialization_count = 0u;
            contracted_csr_reuse_count = 0u;
            feedback_cyclic_skeleton_count = 0u;
            feedback_csr_materialization_count = 0u;
            feedback_csr_reuse_count = 0u;
        }

        static std::uint8_t edge_candidate_count(std::uint8_t packed) noexcept
        {
            return packed & 0x0fu;
        }

        static std::uint8_t p_candidate_count(std::uint8_t packed) noexcept { return packed >> 4u; }

        void reset_candidate_slots(std::uint32_t node_count)
        {
            candidate_heads.assign(node_count, invalid_id);
            candidate_tails.assign(node_count, invalid_id);
            candidate_counts.assign(node_count, 0u);
            candidate_records.clear();
        }

        void append_candidate(std::uint32_t node, bool edge_phase, std::uint32_t source,
                              std::uint32_t sink)
        {
            if (node >= candidate_heads.size() || candidate_records.size() >= invalid_id)
            {
                fail("sparse superbubble candidate identity");
            }
            std::uint8_t &packed = candidate_counts.at(node);
            const std::uint8_t edge_count = edge_candidate_count(packed);
            const std::uint8_t p_count = p_candidate_count(packed);
            if (edge_phase)
            {
                if (p_count != 0u || edge_count >= 8u)
                {
                    fail("edge superbubble candidate slot overflow");
                }
                packed = static_cast<std::uint8_t>((packed & 0xf0u) | (edge_count + 1u));
            }
            else
            {
                if (p_count >= 2u)
                {
                    fail("P superbubble candidate slot overflow");
                }
                packed = static_cast<std::uint8_t>((packed & 0x0fu) | ((p_count + 1u) << 4u));
            }

            const std::uint32_t record = static_cast<std::uint32_t>(candidate_records.size());
            candidate_records.push_back({source, sink, invalid_id});
            std::uint32_t &head = candidate_heads.at(node);
            std::uint32_t &tail = candidate_tails.at(node);
            if (tail == invalid_id)
            {
                if (head != invalid_id)
                {
                    fail("sparse superbubble candidate head/tail");
                }
                head = record;
            }
            else
            {
                candidate_records.at(tail).next = record;
            }
            tail = record;
        }

        const SparseCandidateRecord &candidate_record(std::uint32_t record) const
        {
            if (record == invalid_id || record >= candidate_records.size())
            {
                fail("sparse superbubble candidate chain");
            }
            return candidate_records[record];
        }

        std::size_t component_index(std::uint32_t split_vertex) const
        {
            if (split_vertex < component_begin || split_vertex >= component_end)
            {
                fail("candidate endpoint leaves component envelope");
            }
            return static_cast<std::size_t>(split_vertex - component_begin);
        }

        bool commit(const split_view::SplitView &split,
                    const topology_view::MappedTopologyView &raw_projection, std::uint32_t source,
                    std::uint32_t target, bool nontrivial, CandidateOrigin origin,
                    SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            switch (origin)
            {
            case CandidateOrigin::mini:
                checked_add(certificate.mini_candidates, 1u, "mini candidate counter overflow");
                break;
            case CandidateOrigin::spqr:
                checked_add(certificate.spqr_candidates, 1u, "SPQR candidate counter overflow");
                break;
            case CandidateOrigin::whole_block:
                checked_add(certificate.whole_block_candidates, 1u,
                            "whole-block candidate counter overflow");
                break;
            }

            const std::size_t source_index = component_index(source);
            const std::size_t target_index = component_index(target);
            const split_view::RawProjection source_raw = split.projection(source);
            const split_view::RawProjection target_raw = split.projection(target);
            const split_view::SplitViewHeaderDisk &split_header = split.header();
            if (source_raw.raw_ordinal >= split_header.raw_node_count ||
                target_raw.raw_ordinal >= split_header.raw_node_count)
            {
                fail("candidate raw projection");
            }
            const auto topology_nodes = raw_projection.nodes();
            const auto source_node = topology_nodes.at(source_raw.raw_ordinal);
            const auto target_node = topology_nodes.at(target_raw.raw_ordinal);
            if (((source_node.flags | target_node.flags) & topology_view::node_trash_flag) != 0u)
            {
                return false;
            }
            const std::uint64_t source_global = raw_projection.global_node(source_raw.raw_ordinal);
            const std::uint64_t target_global = raw_projection.global_node(target_raw.raw_ordinal);
            if (entry_used[source_index] != 0u || exit_used[target_index] != 0u)
            {
                checked_add(certificate.rejected_entry_exit, 1u,
                            "entry/exit rejection counter overflow");
                return false;
            }
            entry_used[source_index] = 1u;
            exit_used[target_index] = 1u;

            if (source_global == target_global)
            {
                checked_add(certificate.self_collapsed, 1u, "raw self-collapse counter overflow");
                return false;
            }

            if (directed_sink != nullptr)
            {
                directed_sink->push({source_raw.raw_ordinal, target_raw.raw_ordinal, source_global,
                                     target_global, source_raw.reverse, target_raw.reverse,
                                     nontrivial, origin});
            }

            constexpr std::uint8_t superbubble_mask =
                static_cast<std::uint8_t>(haplobubble::TopologySuperbubble);
            sink.push_pair(make_raw_topology_pair(source_global, target_global, superbubble_mask,
                                                  nontrivial ? superbubble_mask : 0u));

            switch (origin)
            {
            case CandidateOrigin::mini:
                checked_add(certificate.mini_pairs, 1u, "mini pair counter overflow");
                break;
            case CandidateOrigin::spqr:
                checked_add(certificate.spqr_pairs, 1u, "SPQR pair counter overflow");
                break;
            case CandidateOrigin::whole_block:
                checked_add(certificate.whole_block_pairs, 1u, "whole-block pair counter overflow");
                break;
            }
            return true;
        }

        static bool contains_arc(const split_view::SplitView &split, std::uint32_t source,
                                 std::uint32_t target)
        {
            const auto outgoing = split.outgoing(source);
            std::uint64_t first = 0;
            std::uint64_t last = outgoing.size;
            while (first < last)
            {
                const std::uint64_t middle = first + (last - first) / 2u;
                if (outgoing.at(middle).target < target)
                {
                    first = middle + 1u;
                }
                else
                {
                    last = middle;
                }
            }
            return first < outgoing.size && outgoing.at(first).target == target;
        }

        void prepare_mini(const split_view::SplitView &split,
                          const split_view::SplitComponentRecord &component,
                          SuperbubbleKernelCertificate &certificate)
        {
            const auto degrees = split.vertex_degrees();
            const auto offsets = split.out_offsets();
            const auto arcs = split.arcs();
            const std::uint64_t component_arc_count = component.arc_end - component.arc_begin;
            component_arc_sources.assign(static_cast<std::size_t>(component_arc_count), invalid_id);
            certificate.performance.source_table_build_count = 1u;
            certificate.performance.peak_component_source_records = component_arc_count;
            mini_pending.clear();
            std::uint64_t next_component_arc = component.arc_begin;
            std::uint64_t filled_component_arcs = 0u;
            for (std::uint32_t source = component_begin; source < component_end; ++source)
            {
                const std::uint64_t begin = offsets.at(source);
                const std::uint64_t end = offsets.at(static_cast<std::uint64_t>(source) + 1u);
                if (begin != next_component_arc || begin > end || begin < component.arc_begin ||
                    end > component.arc_end)
                {
                    fail("component CSR source partition");
                }
                for (std::uint64_t arc = begin; arc < end; ++arc)
                {
                    const std::uint64_t local = arc - component.arc_begin;
                    std::uint32_t &stored =
                        component_arc_sources.at(static_cast<std::size_t>(local));
                    if (stored != invalid_id)
                    {
                        fail("duplicate component CSR arc source");
                    }
                    stored = source;
                    ++filled_component_arcs;
                    const std::uint32_t target = arcs.at(arc).target;
                    (void)component_index(target);
                }
                next_component_arc = end;
                const std::uint64_t outgoing_size = end - begin;
                if (degrees.at(source).global_out != 1u || outgoing_size != 1u)
                {
                    continue;
                }
                const std::uint32_t target = arcs.at(begin).target;
                if (degrees.at(target).global_in == 1u && !contains_arc(split, target, source))
                {
                    mini_pending.push_back({source, target});
                }
            }
            if (next_component_arc != component.arc_end ||
                filled_component_arcs != component_arc_count)
            {
                fail("incomplete component CSR arc sources");
            }
            certificate.performance.component_csr_vertex_visits =
                component.vertex_end - component.vertex_begin;
            certificate.performance.component_csr_arc_visits = filled_component_arcs;
        }

        void flush_mini(const split_view::SplitView &split,
                        const topology_view::MappedTopologyView &raw_projection,
                        SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            for (const OrientedCandidate &candidate : mini_pending)
            {
                commit(split, raw_projection, candidate.source, candidate.sink, false,
                       CandidateOrigin::mini, certificate, sink);
            }
        }

        void validate_block(const split_view::SplitView &split,
                            const split_view::SplitComponentRecord &component,
                            std::uint64_t component_id, std::uint64_t block_index,
                            SuperbubbleKernelCertificate &certificate)
        {
            const auto &record = split.blocks().at(block_index);
            if (record.component != component_id || record.vertex_begin > record.vertex_end ||
                record.vertex_end > split.block_vertices().size ||
                record.arc_begin > record.arc_end || record.arc_end > split.block_arcs().size)
            {
                fail("block range or component binding");
            }
            const split_view::SplitBlockView block = split.block(block_index);
            const auto vertices = block.vertices();
            for (std::uint64_t local = 0; local < vertices.size; ++local)
            {
                (void)component_index(vertices.at(local).split_vertex);
            }
            const auto block_arcs = block.arcs();
            for (std::uint64_t local = 0; local < block_arcs.size; ++local)
            {
                const auto &block_arc = block_arcs.at(local);
                if (block_arc.source >= vertices.size || block_arc.target >= vertices.size ||
                    block_arc.arc < component.arc_begin || block_arc.arc >= component.arc_end ||
                    block_arc.arc >= split.arcs().size)
                {
                    fail("block arc range");
                }
                const std::uint32_t global_source = component_arc_sources.at(
                    static_cast<std::size_t>(block_arc.arc - component.arc_begin));
                const auto global_arc = split.arcs().at(block_arc.arc);
                if (global_source != vertices.at(block_arc.source).split_vertex ||
                    global_arc.target != vertices.at(block_arc.target).split_vertex)
                {
                    fail("block arc provenance");
                }
            }
            checked_add(certificate.performance.validated_blocks, 1u,
                        "validated block counter overflow");
            checked_add(certificate.performance.block_vertex_validation_visits, vertices.size,
                        "block vertex validation counter overflow");
            checked_add(certificate.performance.block_arc_validation_visits, block_arcs.size,
                        "block arc validation counter overflow");
        }

        split_view::SplitBlockVertexRecord block_vertex(const split_view::SplitBlockView &block,
                                                        std::uint32_t local_vertex) const
        {
            return block.vertices().at(local_vertex);
        }

        split_view::SplitVertexDegreeRecord global_degree(const split_view::SplitView &split,
                                                          const split_view::SplitBlockView &block,
                                                          std::uint32_t local_vertex) const
        {
            return split.vertex_degrees().at(block_vertex(block, local_vertex).split_vertex);
        }

        template <class Skeleton>
        void prepare_skeleton(const split_view::SplitBlockView &block, const Skeleton &skeleton)
        {
            const std::uint32_t nodes = skeleton.node_count();
            if (nodes == 0u)
                fail("empty SPQR skeleton");
            const auto mapping = skeleton.mapping();
            if (mapping.size() != nodes)
                fail("SPQR skeleton mapping width");
            if (block_to_skeleton.size() != block.vertices().size)
            {
                fail("SPQR block mapping workspace");
            }
            for (const std::uint32_t block_local : mapped_block_vertices)
            {
                if (block_local >= block_to_skeleton.size())
                {
                    throw std::logic_error("stale SPQR mapping workspace");
                }
                block_to_skeleton[block_local] = invalid_id;
            }
            mapped_block_vertices.clear();
            mapped_block_vertices.reserve(nodes);
            local_in.assign(nodes, 0u);
            local_out.assign(nodes, 0u);
            local_source_sink.assign(nodes, 0u);
            local_leakage.assign(nodes, 0u);
            graph.reset(nodes, skeleton.edge_count());
            branches.clear();
            branches.reserve(skeleton.edge_count());
            for (std::uint32_t local = 0; local < nodes; ++local)
            {
                const std::uint32_t block_local = skeleton.original(local);
                if (block_local >= block_to_skeleton.size())
                {
                    fail("SPQR skeleton references missing block vertex");
                }
                if (block_to_skeleton[block_local] != invalid_id)
                {
                    fail("duplicate SPQR skeleton mapping");
                }
                block_to_skeleton[block_local] = local;
                mapped_block_vertices.push_back(block_local);
            }
        }

        std::uint32_t skeleton_vertex(std::uint32_t block_local) const
        {
            if (block_local >= block_to_skeleton.size() ||
                block_to_skeleton[block_local] == invalid_id)
            {
                fail("SPQR pole is absent from owning skeleton");
            }
            return block_to_skeleton[block_local];
        }

        struct DirectedRealEdge
        {
            std::uint32_t block_source = invalid_id;
            std::uint32_t block_target = invalid_id;
            std::uint32_t skeleton_source = invalid_id;
            std::uint32_t skeleton_target = invalid_id;
        };

        template <class Skeleton>
        DirectedRealEdge directed_real_edge(const split_view::SplitBlockView &block,
                                            const Skeleton &skeleton,
                                            std::uint32_t skeleton_edge) const
        {
            if (skeleton.is_virtual(skeleton_edge))
            {
                fail("virtual SPQR edge has no directed real arc");
            }
            const std::uint32_t real_edge = skeleton.real_edge(skeleton_edge);
            const auto arcs = block.arcs();
            if (real_edge >= arcs.size)
            {
                fail("SPQR real edge is outside split block arcs");
            }
            const auto &arc = arcs.at(real_edge);
            const std::uint32_t source = skeleton_vertex(arc.source);
            const std::uint32_t target = skeleton_vertex(arc.target);
            const auto &incidence = skeleton.edge(skeleton_edge);
            const bool same_incidence =
                (incidence.source == source && incidence.target == target) ||
                (incidence.source == target && incidence.target == source);
            if (!same_incidence)
            {
                fail("SPQR real edge incidence disagrees with split block arc");
            }
            return {arc.source, arc.target, source, target};
        }

        static void add_branch_degrees(const EdgeState &state, std::uint32_t s, std::uint32_t t,
                                       std::vector<std::uint64_t> &in,
                                       std::vector<std::uint64_t> &out)
        {
            out[s] += state.local_out_s;
            in[s] += state.local_in_s;
            out[t] += state.local_out_t;
            in[t] += state.local_in_t;
        }

        template <class Tree>
        void process_down(const split_view::SplitView &split,
                          const split_view::SplitBlockView &block, const Tree &tree,
                          const SpqrTraversalPlan &plan, std::uint32_t node,
                          SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (node == plan.root())
                return;
            const std::uint32_t parent = plan.parent(node);
            const auto skeleton = tree.skeleton(node);
            prepare_skeleton(block, skeleton);

            TreeNodeState &node_state = states[node];
            node_state.down = EdgeState{};
            node_state.up = EdgeState{};
            EdgeState &state = node_state.down;

            std::uint32_t parent_edge = invalid_id;
            const auto edges = skeleton.edges();
            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                if (!skeleton.is_virtual(edge_id))
                    continue;
                const auto twin = skeleton.twin(edge_id);
                if (twin.tree_node != parent)
                    continue;
                if (parent_edge != invalid_id)
                {
                    fail("multiple parent virtual edges in SPQR skeleton");
                }
                parent_edge = edge_id;
                const auto &edge = skeleton.edge(edge_id);
                state.s = node_state.up.s = skeleton.original(edge.target);
                state.t = node_state.up.t = skeleton.original(edge.source);
            }
            if (parent_edge == invalid_id || state.s == state.t)
            {
                fail("missing or degenerate parent SPQR poles");
            }

            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                if (!skeleton.is_virtual(edge_id))
                {
                    const DirectedRealEdge directed = directed_real_edge(block, skeleton, edge_id);
                    graph.add(directed.skeleton_source, directed.skeleton_target);
                    ++local_out[directed.skeleton_source];
                    ++local_in[directed.skeleton_target];
                    continue;
                }
                if (edge_id == parent_edge)
                    continue;

                const std::uint32_t child_node = skeleton.twin(edge_id).tree_node;
                if (child_node >= tree.tree_node_count() || plan.parent(child_node) != node)
                {
                    fail("non-child virtual edge during SPQR postorder");
                }
                const EdgeState &child = states[child_node].down;
                if (child.s == invalid_id || child.t == invalid_id)
                {
                    fail("uninitialized child SPQR state");
                }
                const std::uint32_t s = skeleton_vertex(child.s);
                const std::uint32_t t = skeleton_vertex(child.t);
                const int direction = child.direction();
                if (direction > 0)
                    graph.add(s, t);
                else if (direction < 0)
                    graph.add(t, s);
                add_branch_degrees(child, s, t, local_in, local_out);
                state.acyclic = state.acyclic && child.acyclic;
                state.global_source_sink = state.global_source_sink || child.global_source_sink;
                state.leakage = state.leakage || child.leakage;
            }

            if (tree.node_type(node) == p_node_type)
            {
                for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
                {
                    if (skeleton.is_virtual(edge_id))
                        continue;
                    const DirectedRealEdge directed = directed_real_edge(block, skeleton, edge_id);
                    if (directed.block_source == state.s && directed.block_target == state.t)
                    {
                        state.direct_st = true;
                    }
                    else if (directed.block_source == state.t && directed.block_target == state.s)
                    {
                        state.direct_ts = true;
                    }
                    else
                    {
                        fail("P skeleton real edge does not join its poles");
                    }
                }
            }

            for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
            {
                const std::uint32_t block_local = skeleton.original(local);
                if (block_local == state.s || block_local == state.t)
                    continue;
                const auto &degree = global_degree(split, block, block_local);
                if (local_in[local] != degree.global_in || local_out[local] != degree.global_out)
                {
                    state.leakage = true;
                }
                if (degree.global_in == 0u || degree.global_out == 0u)
                {
                    state.global_source_sink = true;
                }
            }

            const std::uint32_t s = skeleton_vertex(state.s);
            const std::uint32_t t = skeleton_vertex(state.t);
            state.local_in_s = local_in[s];
            state.local_out_s = local_out[s];
            state.local_in_t = local_in[t];
            state.local_out_t = local_out[t];
            if (state.acyclic)
            {
                const DirectedCsrView view = graph.materialize_csr();
                checked_add(contracted_csr_materialization_count, 1u,
                            "contracted CSR materialization counter overflow");
                state.acyclic = graph.acyclic(view);
            }
        }

        static std::uint64_t subtract_degree(std::uint64_t total, std::uint64_t removed)
        {
            if (removed > total)
                fail("negative reroot pole degree");
            return total - removed;
        }

        template <class Tree>
        void process_node(const split_view::SplitView &split,
                          const split_view::SplitBlockView &block, const Tree &tree,
                          const SpqrTraversalPlan &plan, std::uint32_t node,
                          SpqrRerootWorkspace<TreeNodeState> &states)
        {
            const auto skeleton = tree.skeleton(node);
            prepare_skeleton(block, skeleton);
            const auto edges = skeleton.edges();

            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                if (!skeleton.is_virtual(edge_id))
                {
                    const DirectedRealEdge directed = directed_real_edge(block, skeleton, edge_id);
                    graph.add(directed.skeleton_source, directed.skeleton_target);
                    ++local_out[directed.skeleton_source];
                    ++local_in[directed.skeleton_target];
                    continue;
                }

                const std::uint32_t neighbor = skeleton.twin(edge_id).tree_node;
                EdgeState *incoming = nullptr;
                EdgeState *outgoing = nullptr;
                if (node != plan.root() && neighbor == plan.parent(node))
                {
                    incoming = &states[node].up;
                    outgoing = &states[node].down;
                }
                else if (neighbor < tree.tree_node_count() && neighbor != plan.root() &&
                         plan.parent(neighbor) == node)
                {
                    incoming = &states[neighbor].down;
                    outgoing = &states[neighbor].up;
                }
                else
                {
                    fail("non-adjacent SPQR virtual twin during reroot");
                }
                if (incoming->s == invalid_id || incoming->t == invalid_id ||
                    outgoing->s != incoming->s || outgoing->t != incoming->t)
                {
                    fail("inconsistent SPQR reroot poles");
                }
                const std::uint32_t s = skeleton_vertex(incoming->s);
                const std::uint32_t t = skeleton_vertex(incoming->t);
                const int direction = incoming->direction();
                const std::uint32_t graph_edge = direction < 0 ? graph.add(t, s) : graph.add(s, t);
                add_branch_degrees(*incoming, s, t, local_in, local_out);
                branches.push_back({graph_edge, neighbor, incoming, outgoing});
            }

            if (branches.empty())
                return;

            std::uint64_t local_source_sink_count = 0;
            std::uint64_t local_leakage_count = 0;
            for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
            {
                const std::uint32_t block_local = skeleton.original(local);
                const auto &degree = global_degree(split, block, block_local);
                if (degree.global_in == 0u || degree.global_out == 0u)
                {
                    local_source_sink[local] = 1u;
                    ++local_source_sink_count;
                }
                if (local_in[local] != degree.global_in || local_out[local] != degree.global_out)
                {
                    local_leakage[local] = 1u;
                    ++local_leakage_count;
                }
            }

            if (tree.node_type(node) == p_node_type)
            {
                if (skeleton.node_count() < 2u)
                    fail("P skeleton poles");
                const std::uint32_t pole0 = skeleton.original(0u);
                const std::uint32_t pole1 = skeleton.original(1u);
                bool direct01 = false;
                bool direct10 = false;
                for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
                {
                    if (skeleton.is_virtual(edge_id))
                        continue;
                    const DirectedRealEdge directed = directed_real_edge(block, skeleton, edge_id);
                    if (directed.block_source == pole0 && directed.block_target == pole1)
                    {
                        direct01 = true;
                    }
                    else if (directed.block_source == pole1 && directed.block_target == pole0)
                    {
                        direct10 = true;
                    }
                    else
                    {
                        fail("P skeleton real edge does not join its poles");
                    }
                }
                for (VirtualBranch &branch : branches)
                {
                    EdgeState &outgoing = *branch.outgoing;
                    if (outgoing.s == pole0 && outgoing.t == pole1)
                    {
                        outgoing.direct_st = outgoing.direct_st || direct01;
                        outgoing.direct_ts = outgoing.direct_ts || direct10;
                    }
                    else if (outgoing.s == pole1 && outgoing.t == pole0)
                    {
                        outgoing.direct_st = outgoing.direct_st || direct10;
                        outgoing.direct_ts = outgoing.direct_ts || direct01;
                    }
                    else
                    {
                        fail("P reroot state does not use skeleton poles");
                    }
                }
            }

            std::uint64_t cyclic_branches = 0;
            std::uint64_t source_sink_branches = 0;
            std::uint64_t leaking_branches = 0;
            std::size_t sole_cyclic_branch = branches.size();
            for (std::size_t index = 0; index < branches.size(); ++index)
            {
                const EdgeState &incoming = *branches[index].incoming;
                if (!incoming.acyclic)
                {
                    ++cyclic_branches;
                    sole_cyclic_branch = index;
                }
                if (incoming.global_source_sink)
                    ++source_sink_branches;
                if (incoming.leakage)
                    ++leaking_branches;
            }

            if (cyclic_branches >= 2u)
            {
                for (VirtualBranch &branch : branches)
                {
                    branch.outgoing->acyclic = false;
                }
            }
            else if (cyclic_branches == 1u)
            {
                for (std::size_t index = 0; index < branches.size(); ++index)
                {
                    EdgeState &outgoing = *branches[index].outgoing;
                    if (index != sole_cyclic_branch)
                    {
                        outgoing.acyclic = false;
                    }
                    else if (outgoing.acyclic)
                    {
                        const DirectedCsrView view = graph.materialize_csr();
                        checked_add(contracted_csr_materialization_count, 1u,
                                    "contracted CSR materialization counter overflow");
                        outgoing.acyclic = graph.acyclic(view, branches[index].graph_edge);
                    }
                }
            }
            else
            {
                const DirectedCsrView view = graph.materialize_csr();
                checked_add(contracted_csr_materialization_count, 1u,
                            "contracted CSR materialization counter overflow");
                if (!graph.acyclic(view))
                {
                    checked_add(feedback_cyclic_skeleton_count, 1u,
                                "feedback cyclic-skeleton counter overflow");
                    checked_add(feedback_csr_materialization_count, 1u,
                                "feedback CSR materialization counter overflow");
                    checked_add(contracted_csr_reuse_count, 1u,
                                "contracted CSR reuse counter overflow");
                    checked_add(feedback_csr_reuse_count, 1u,
                                "feedback CSR reuse counter overflow");
                    const DirectedFeedbackArcResult result =
                        compute_directed_feedback_arcs(view, feedback_workspace);
                    if (!result.acyclic)
                    {
                        feedback_mark.assign(graph.sources.size(), 0u);
                        for (std::uint64_t index = 0; index < result.feedback_edge_count; ++index)
                        {
                            const std::uint32_t edge = result.feedback_edge_ids[index];
                            if (edge >= feedback_mark.size())
                            {
                                fail("feedback arc outside contracted skeleton");
                            }
                            feedback_mark[edge] = 1u;
                        }
                        for (VirtualBranch &branch : branches)
                        {
                            branch.outgoing->acyclic =
                                branch.outgoing->acyclic && feedback_mark[branch.graph_edge] != 0u;
                        }
                    }
                }
            }

            for (VirtualBranch &branch : branches)
            {
                const EdgeState &incoming = *branch.incoming;
                EdgeState &outgoing = *branch.outgoing;
                const std::uint32_t first = graph.sources[branch.graph_edge];
                const std::uint32_t second = graph.targets_by_edge[branch.graph_edge];

                const std::uint64_t other_source_sink =
                    source_sink_branches - static_cast<std::uint64_t>(incoming.global_source_sink);
                const std::uint64_t endpoint_source_sinks =
                    static_cast<std::uint64_t>(local_source_sink[first]) +
                    static_cast<std::uint64_t>(local_source_sink[second]);
                if (other_source_sink != 0u || endpoint_source_sinks < local_source_sink_count)
                {
                    outgoing.global_source_sink = true;
                }

                const std::uint64_t other_leakage =
                    leaking_branches - static_cast<std::uint64_t>(incoming.leakage);
                const std::uint64_t endpoint_leakage =
                    static_cast<std::uint64_t>(local_leakage[first]) +
                    static_cast<std::uint64_t>(local_leakage[second]);
                if (other_leakage != 0u || endpoint_leakage < local_leakage_count)
                {
                    outgoing.leakage = true;
                }

                const std::uint32_t s = skeleton_vertex(outgoing.s);
                const std::uint32_t t = skeleton_vertex(outgoing.t);
                outgoing.local_in_s = subtract_degree(local_in[s], incoming.local_in_s);
                outgoing.local_out_s = subtract_degree(local_out[s], incoming.local_out_s);
                outgoing.local_in_t = subtract_degree(local_in[t], incoming.local_in_t);
                outgoing.local_out_t = subtract_degree(local_out[t], incoming.local_out_t);
            }
        }

        void record_try_bubble(const split_view::SplitView &split,
                               const split_view::SplitBlockView &block, const EdgeState &current,
                               const EdgeState &back, bool swap, bool additional_check,
                               std::uint32_t tree_node)
        {
            if (current.s == invalid_id || current.t == invalid_id || back.s == invalid_id ||
                back.t == invalid_id)
            {
                return;
            }
            std::uint64_t out_s = swap ? current.local_out_t : current.local_out_s;
            std::uint64_t out_t = swap ? current.local_out_s : current.local_out_t;
            std::uint64_t in_s = swap ? current.local_in_t : current.local_in_s;
            std::uint64_t in_t = swap ? current.local_in_s : current.local_in_t;

            if (back.direct_st)
            {
                if (!swap)
                {
                    ++out_s;
                    ++in_t;
                }
                else
                {
                    ++in_s;
                    ++out_t;
                }
            }
            if (back.direct_ts)
            {
                if (!swap)
                {
                    ++in_s;
                    ++out_t;
                }
                else
                {
                    ++out_s;
                    ++in_t;
                }
            }

            bool back_good = true;
            if (back.s == current.s && back.t == current.t)
            {
                back_good = !back.direct_ts;
            }
            else if (back.s == current.t && back.t == current.s)
            {
                back_good = !back.direct_st;
            }

            const std::uint32_t source_local = swap ? current.t : current.s;
            const std::uint32_t target_local = swap ? current.s : current.t;
            const auto &source_degree = global_degree(split, block, source_local);
            const auto &target_degree = global_degree(split, block, target_local);
            const bool pass = current.acyclic && !current.global_source_sink && !current.leakage &&
                              back_good && out_s != 0u && in_t != 0u && in_s == 0u && out_t == 0u &&
                              out_s == source_degree.global_out && in_t == target_degree.global_in;
            if (!pass)
                return;
            if (additional_check && !((!swap && back.direct_st) || (swap && back.direct_ts)))
            {
                return;
            }
            append_candidate(tree_node, true, block_vertex(block, source_local).split_vertex,
                             block_vertex(block, target_local).split_vertex);
        }

        template <class Tree>
        void record_edge_candidates(const split_view::SplitView &split,
                                    const split_view::SplitBlockView &block, const Tree &tree,
                                    std::uint32_t parent, std::uint32_t child,
                                    SpqrRerootWorkspace<TreeNodeState> &states)
        {
            const EdgeState &down = states[child].down;
            const EdgeState &up = states[child].up;
            const std::uint8_t parent_type = tree.node_type(parent);
            const std::uint8_t child_type = tree.node_type(child);
            if (parent_type > r_node_type || child_type > r_node_type)
            {
                fail("unknown SPQR node type");
            }

            if ((child_type == r_node_type && parent_type != p_node_type) ||
                (child_type == p_node_type && parent_type == s_node_type))
            {
                const bool check = child_type == p_node_type;
                record_try_bubble(split, block, down, up, false, check, child);
                record_try_bubble(split, block, down, up, true, check, child);
            }
            if (child_type == s_node_type && parent_type == p_node_type)
            {
                record_try_bubble(split, block, down, up, false, true, child);
                record_try_bubble(split, block, down, up, true, true, child);
            }
            if ((parent_type == r_node_type && child_type != p_node_type) ||
                (parent_type == p_node_type && child_type == s_node_type))
            {
                const bool check = parent_type == p_node_type;
                record_try_bubble(split, block, up, down, false, check, child);
                record_try_bubble(split, block, up, down, true, check, child);
            }
            if (parent_type == s_node_type && child_type == p_node_type)
            {
                record_try_bubble(split, block, up, down, false, true, child);
                record_try_bubble(split, block, up, down, true, true, child);
            }
        }

        template <class Tree>
        void record_p_candidates(const split_view::SplitView &split,
                                 const split_view::SplitBlockView &block, const Tree &tree,
                                 const SpqrTraversalPlan &plan, std::uint32_t node,
                                 SpqrRerootWorkspace<TreeNodeState> &states)
        {
            if (tree.node_type(node) != p_node_type)
                return;
            const auto skeleton = tree.skeleton(node);
            if (skeleton.node_count() < 2u)
                fail("P skeleton poles");
            std::uint32_t pole_s = skeleton.original(0u);
            std::uint32_t pole_t = skeleton.original(1u);
            std::uint64_t direct_st = 0;
            std::uint64_t direct_ts = 0;
            const auto edges = skeleton.edges();
            for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
            {
                if (skeleton.is_virtual(edge_id))
                    continue;
                const DirectedRealEdge directed = directed_real_edge(block, skeleton, edge_id);
                if (directed.block_source == pole_s && directed.block_target == pole_t)
                {
                    ++direct_st;
                }
                else if (directed.block_source == pole_t && directed.block_target == pole_s)
                {
                    ++direct_ts;
                }
                else
                {
                    fail("P skeleton real edge does not join its poles");
                }
            }

            for (unsigned orientation = 0; orientation < 2u; ++orientation)
            {
                good_s.clear();
                good_t.clear();
                std::uint32_t single_good_neighbor = invalid_id;
                std::uint64_t local_out_s_sum = direct_st;
                std::uint64_t local_in_t_sum = direct_st;

                for (std::uint32_t edge_id = 0; edge_id < edges.size(); ++edge_id)
                {
                    if (!skeleton.is_virtual(edge_id))
                        continue;
                    const std::uint32_t neighbor = skeleton.twin(edge_id).tree_node;
                    const EdgeState *state = nullptr;
                    if (node != plan.root() && neighbor == plan.parent(node))
                    {
                        state = &states[node].up;
                    }
                    else if (neighbor < tree.tree_node_count() && neighbor != plan.root() &&
                             plan.parent(neighbor) == node)
                    {
                        state = &states[neighbor].down;
                    }
                    else
                    {
                        fail("P skeleton virtual twin is not adjacent");
                    }
                    const std::uint64_t local_out_s =
                        state->s == pole_s ? state->local_out_s : state->local_out_t;
                    const std::uint64_t local_in_t =
                        state->t == pole_t ? state->local_in_t : state->local_in_s;
                    local_out_s_sum += local_out_s;
                    local_in_t_sum += local_in_t;
                    if (local_out_s != 0u)
                    {
                        good_s.push_back(state);
                        single_good_neighbor = neighbor;
                    }
                    if (local_in_t != 0u)
                        good_t.push_back(state);
                }

                bool good = true;
                for (const EdgeState *state : good_s)
                {
                    if ((state->s == pole_s && state->local_in_s != 0u) ||
                        (state->s == pole_t && state->local_in_t != 0u))
                    {
                        good = false;
                    }
                    good = good && state->acyclic && !state->global_source_sink && !state->leakage;
                }
                for (const EdgeState *state : good_t)
                {
                    if ((state->t == pole_t && state->local_out_t != 0u) ||
                        (state->t == pole_s && state->local_out_s != 0u))
                    {
                        good = false;
                    }
                    good = good && state->acyclic && !state->global_source_sink && !state->leakage;
                }
                good = good && direct_ts == 0u;
                good = good && good_s == good_t;
                good = good && !good_s.empty();
                if (good_s.size() == 1u &&
                    (single_good_neighbor == invalid_id ||
                     tree.node_type(single_good_neighbor) == s_node_type) &&
                    direct_st == 0u)
                {
                    good = false;
                }
                const auto &source_degree = global_degree(split, block, pole_s);
                const auto &target_degree = global_degree(split, block, pole_t);
                good = good && local_out_s_sum == source_degree.global_out &&
                       local_in_t_sum == target_degree.global_in;
                if (good)
                {
                    append_candidate(node, false, block_vertex(block, pole_s).split_vertex,
                                     block_vertex(block, pole_t).split_vertex);
                }
                std::swap(direct_st, direct_ts);
                std::swap(pole_s, pole_t);
            }
        }

        void flush_p_slots(const split_view::SplitView &split,
                           const topology_view::MappedTopologyView &raw_projection,
                           SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            if (!edge_phase_complete)
                return;
            while (next_p_slot < active_tree_nodes)
            {
                if (p_slot_ready[next_p_slot] == 0u)
                    return;
                const std::uint8_t packed = candidate_counts[next_p_slot];
                std::uint32_t record = candidate_heads[next_p_slot];
                for (std::uint8_t index = 0; index < edge_candidate_count(packed); ++index)
                {
                    record = candidate_record(record).next;
                }
                for (std::uint8_t index = 0; index < p_candidate_count(packed); ++index)
                {
                    const SparseCandidateRecord &candidate = candidate_record(record);
                    commit(split, raw_projection, candidate.source, candidate.sink, true,
                           CandidateOrigin::spqr, certificate, sink);
                    record = candidate.next;
                }
                if (record != invalid_id)
                    fail("trailing P candidate record");
                ++next_p_slot;
            }
        }

        void flush_edge_slots(const split_view::SplitView &split,
                              const topology_view::MappedTopologyView &raw_projection,
                              SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            while (next_edge_slot < active_tree_nodes)
            {
                if (next_edge_slot == active_tree_root)
                {
                    ++next_edge_slot;
                    continue;
                }
                if (edge_slot_ready[next_edge_slot] == 0u)
                    return;
                const std::uint8_t packed = candidate_counts[next_edge_slot];
                std::uint32_t record = candidate_heads[next_edge_slot];
                for (std::uint8_t index = 0; index < edge_candidate_count(packed); ++index)
                {
                    const SparseCandidateRecord &candidate = candidate_record(record);
                    commit(split, raw_projection, candidate.source, candidate.sink, true,
                           CandidateOrigin::spqr, certificate, sink);
                    record = candidate.next;
                }
                ++next_edge_slot;
            }
            edge_phase_complete = true;
            flush_p_slots(split, raw_projection, certificate, sink);
        }

        struct Policy
        {
            Impl &owner;
            const split_view::SplitView &split;
            const split_view::SplitBlockView &block;
            const topology_view::MappedTopologyView &raw_projection;
            SuperbubbleKernelCertificate &certificate;

            template <class Tree>
            void postorder(const Tree &tree, const SpqrTraversalPlan &plan, std::uint32_t node,
                           SpqrRerootWorkspace<TreeNodeState> &states, RawTopologySink &)
            {
                owner.process_down(split, block, tree, plan, node, states);
            }

            template <class Tree>
            void begin_reroot(const Tree &tree, const SpqrTraversalPlan &plan, std::uint32_t root,
                              SpqrRerootWorkspace<TreeNodeState> &states, RawTopologySink &sink)
            {
                owner.process_node(split, block, tree, plan, root, states);
                owner.record_p_candidates(split, block, tree, plan, root, states);
                owner.p_slot_ready[root] = 1u;
                owner.flush_edge_slots(split, raw_projection, certificate, sink);
            }

            template <class Tree>
            void reroot(const Tree &tree, const SpqrTraversalPlan &plan, std::uint32_t parent,
                        std::uint32_t child, SpqrRerootWorkspace<TreeNodeState> &states,
                        RawTopologySink &sink)
            {
                owner.record_edge_candidates(split, block, tree, parent, child, states);
                owner.process_node(split, block, tree, plan, child, states);
                owner.edge_slot_ready[child] = 1u;
                owner.flush_edge_slots(split, raw_projection, certificate, sink);
                owner.record_p_candidates(split, block, tree, plan, child, states);
                owner.p_slot_ready[child] = 1u;
                owner.flush_p_slots(split, raw_projection, certificate, sink);
            }
        };

        template <class Tree>
        void run_spqr_block_tree(const split_view::SplitView &split,
                                 const topology_view::MappedTopologyView &raw_projection,
                                 const split_view::SplitBlockView &block, const Tree &tree,
                                 SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            const auto compact_columns = [&]()
            {
                if constexpr (std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
                {
                    return tree.traversal_columns();
                }
                else
                {
                    return SpqrTraversalColumns{};
                }
            }();
            const SpqrTraversalPlan plan = [&]()
            {
                if constexpr (std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
                {
                    return build_spqr_traversal_plan(compact_columns);
                }
                else
                {
                    return build_spqr_traversal_plan(tree);
                }
            }();
            block_to_skeleton.assign(block.vertices().size, invalid_id);
            mapped_block_vertices.clear();
            reset_candidate_slots(tree.tree_node_count());
            edge_slot_ready.assign(tree.tree_node_count(), 0u);
            p_slot_ready.assign(tree.tree_node_count(), 0u);
            active_tree_nodes = tree.tree_node_count();
            active_tree_root = tree.root();
            next_edge_slot = 0u;
            next_p_slot = 0u;
            edge_phase_complete = false;
            good_s.reserve(tree.tree_node_count());
            good_t.reserve(tree.tree_node_count());

            Policy policy{*this, split, block, raw_projection, certificate};
            const std::uint64_t spqr_pairs_before = certificate.spqr_pairs;
            const SpqrTopologyCertificate tree_certificate = [&]()
            {
                if constexpr (std::is_same_v<Tree, spqr_view::CompactSpqrTree>)
                {
                    return run_compact_spqr_reroot(tree, compact_columns, plan, reroot, sink,
                                                   policy);
                }
                else
                {
                    return run_spqr_reroot(tree, plan, reroot, sink, policy);
                }
            }();
            add_traversal_certificate(certificate.traversal, tree_certificate);
            checked_add(certificate.postorder_sweeps, 1u, "postorder sweep counter overflow");
            checked_add(certificate.preorder_sweeps, 1u, "preorder sweep counter overflow");
            checked_add(certificate.performance.sparse_candidate_records, candidate_records.size(),
                        "sparse candidate record counter overflow");
            certificate.performance.peak_sparse_candidate_records =
                std::max(certificate.performance.peak_sparse_candidate_records,
                         static_cast<std::uint64_t>(candidate_records.size()));
            if (!edge_phase_complete || next_edge_slot != active_tree_nodes ||
                next_p_slot != active_tree_nodes ||
                certificate.spqr_pairs - spqr_pairs_before != tree_certificate.pair_factors ||
                tree_certificate.clique_factors != 0u)
            {
                throw std::logic_error("incomplete or miscounted fused SPQR candidate commit");
            }
        }

        void run_spqr_block(const split_view::SplitView &split,
                            const topology_view::MappedTopologyView &raw_projection,
                            const split_view::SplitBlockView &block,
                            SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            if (const auto *compact = block.owned_compact_spqr_block())
            {
                if (!compact->valid())
                    return;
                run_spqr_block_tree(split, raw_projection, block, *compact, certificate, sink);
                return;
            }
            if (block.vertices().size < 3u)
                return;
            if (const auto *owned = block.owned_spqr_block())
            {
                if (!owned->sp_reduction_stats.empty())
                {
                    const auto compact = spqr_view::CompactSpqrTree::bind_owned(
                        static_cast<std::uint32_t>(block.index()), *owned);
                    run_spqr_block_tree(split, raw_projection, block, compact, certificate, sink);
                    return;
                }
                if (owned->root == spqr_view::invalid_id)
                    return;
                const auto tree = spqr_view::BorrowedSpqrTree::bind_owned(*owned);
                run_spqr_block_tree(split, raw_projection, block, tree, certificate, sink);
                return;
            }

            const spqr_view::SpqrBlockView stored = block.spqr_block();
            if (!stored.valid())
                fail("missing embedded SPQR block");
            if (stored.has_sp_reduction_snapshot())
            {
                const auto compact = spqr_view::CompactSpqrTree::bind_mapped(stored);
                run_spqr_block_tree(split, raw_projection, block, compact, certificate, sink);
                return;
            }
            if (stored.empty())
                return;
            const auto tree = spqr_view::BorrowedSpqrTree::bind(stored);
            run_spqr_block_tree(split, raw_projection, block, tree, certificate, sink);
        }

        void run_whole_block(const split_view::SplitView &split,
                             const topology_view::MappedTopologyView &raw_projection,
                             const split_view::SplitBlockView &block,
                             SuperbubbleKernelCertificate &certificate, RawTopologySink &sink)
        {
            const auto vertices = block.vertices();
            const auto arcs = block.arcs();
            if (vertices.empty() || arcs.empty())
                return;
            if (vertices.size > invalid_id)
                fail("whole-block vertex count");
            const std::uint32_t node_count = static_cast<std::uint32_t>(vertices.size);

            block_offsets.assign(static_cast<std::size_t>(node_count) + 1u, 0u);
            for (std::uint64_t index = 0; index < arcs.size; ++index)
            {
                const auto &arc = arcs.at(index);
                if (arc.source >= node_count || arc.target >= node_count)
                {
                    fail("whole-block arc endpoint");
                }
                ++block_offsets[static_cast<std::size_t>(arc.source) + 1u];
            }
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                block_offsets[static_cast<std::size_t>(node) + 1u] += block_offsets[node];
            }
            block_adjacency.assign(static_cast<std::size_t>(arcs.size), invalid_id);
            block_cursor = block_offsets;
            for (std::uint64_t index = 0; index < arcs.size; ++index)
            {
                const auto &arc = arcs.at(index);
                block_adjacency[static_cast<std::size_t>(block_cursor[arc.source]++)] = arc.target;
            }

            std::uint32_t source = invalid_id;
            std::uint32_t target = invalid_id;
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                const auto &local = vertices.at(node);
                const auto global = split.vertex_degrees().at(local.split_vertex);
                const bool is_source = local.local_in == 0u && local.local_out == global.global_out;
                const bool is_target = local.local_out == 0u && local.local_in == global.global_in;
                if (is_source == is_target)
                    continue;
                if (is_source)
                {
                    if (source != invalid_id)
                        return;
                    source = node;
                }
                else
                {
                    if (target != invalid_id)
                        return;
                    target = node;
                }
            }
            if (source == invalid_id || target == invalid_id || source == target)
            {
                return;
            }

            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                const auto &local = vertices.at(node);
                const auto global = split.vertex_degrees().at(local.split_vertex);
                if (node == source)
                {
                    if (local.local_in != 0u || local.local_out != global.global_out)
                        return;
                }
                else if (node == target)
                {
                    if (local.local_out != 0u || local.local_in != global.global_in)
                        return;
                }
                else if (local.local_in != global.global_in || local.local_out != global.global_out)
                {
                    return;
                }
            }

            block_indegree.assign(node_count, 0u);
            for (std::uint64_t index = 0; index < arcs.size; ++index)
            {
                ++block_indegree[arcs.at(index).target];
            }
            block_queue.resize(node_count);
            std::uint32_t head = 0;
            std::uint32_t tail = 0;
            for (std::uint32_t node = 0; node < node_count; ++node)
            {
                if (block_indegree[node] == 0u)
                    block_queue[tail++] = node;
            }
            std::uint32_t seen_count = 0;
            while (head < tail)
            {
                const std::uint32_t node = block_queue[head++];
                ++seen_count;
                for (std::uint64_t offset = block_offsets[node];
                     offset < block_offsets[static_cast<std::uint64_t>(node) + 1u]; ++offset)
                {
                    const std::uint32_t next = block_adjacency[offset];
                    if (--block_indegree[next] == 0u)
                    {
                        block_queue[tail++] = next;
                    }
                }
            }
            if (seen_count != node_count)
                return;

            block_seen.assign(node_count, 0u);
            block_queue.clear();
            block_queue.push_back(source);
            block_seen[source] = 1u;
            bool reaches = false;
            while (!block_queue.empty() && !reaches)
            {
                const std::uint32_t node = block_queue.back();
                block_queue.pop_back();
                for (std::uint64_t offset = block_offsets[node];
                     offset < block_offsets[static_cast<std::uint64_t>(node) + 1u]; ++offset)
                {
                    const std::uint32_t next = block_adjacency[offset];
                    if (next == target)
                    {
                        reaches = true;
                        break;
                    }
                    if (block_seen[next] == 0u)
                    {
                        block_seen[next] = 1u;
                        block_queue.push_back(next);
                    }
                }
            }
            if (!reaches)
                return;

            commit(split, raw_projection, vertices.at(source).split_vertex,
                   vertices.at(target).split_vertex, node_count > 2u, CandidateOrigin::whole_block,
                   certificate, sink);
        }
    };

    SuperbubbleWorkspace::SuperbubbleWorkspace() : impl_(std::make_unique<Impl>()) {}

    SuperbubbleWorkspace::~SuperbubbleWorkspace() = default;
    SuperbubbleWorkspace::SuperbubbleWorkspace(SuperbubbleWorkspace &&) noexcept = default;
    SuperbubbleWorkspace &
    SuperbubbleWorkspace::operator=(SuperbubbleWorkspace &&) noexcept = default;

    std::size_t SuperbubbleWorkspace::scratch_bytes() const noexcept
    {
        if (!impl_)
            return 0u;
        std::size_t total = sizeof(Impl);
        const auto add_bytes = [&total](std::size_t bytes) noexcept
        {
            if (bytes > std::numeric_limits<std::size_t>::max() - total)
            {
                total = std::numeric_limits<std::size_t>::max();
            }
            else
            {
                total += bytes;
            }
        };
        const auto add = [&add_bytes](const auto &values) noexcept
        {
            using Vector = std::decay_t<decltype(values)>;
            constexpr std::size_t width = sizeof(typename Vector::value_type);
            if (values.capacity() > std::numeric_limits<std::size_t>::max() / width)
            {
                add_bytes(std::numeric_limits<std::size_t>::max());
            }
            else
            {
                add_bytes(values.capacity() * width);
            }
        };
        add(impl_->entry_used);
        add(impl_->exit_used);
        add(impl_->mini_pending);
        if (impl_->reroot.capacity() >
            std::numeric_limits<std::size_t>::max() / sizeof(TreeNodeState))
        {
            add_bytes(std::numeric_limits<std::size_t>::max());
        }
        else
        {
            add_bytes(impl_->reroot.capacity() * sizeof(TreeNodeState));
        }
        add(impl_->block_to_skeleton);
        add(impl_->local_in);
        add(impl_->mapped_block_vertices);
        add(impl_->local_out);
        add(impl_->local_source_sink);
        add(impl_->local_leakage);
        add(impl_->feedback_mark);
        add(impl_->branches);
        add(impl_->candidate_heads);
        add(impl_->candidate_tails);
        add(impl_->candidate_counts);
        add(impl_->candidate_records);
        add(impl_->good_s);
        add(impl_->good_t);
        add(impl_->edge_slot_ready);
        add(impl_->p_slot_ready);
        add(impl_->graph.sources);
        add(impl_->graph.targets_by_edge);
        add(impl_->graph.offsets);
        add(impl_->graph.cursor);
        add(impl_->graph.csr_targets);
        add(impl_->graph.csr_edge_ids);
        add(impl_->graph.indegree);
        add(impl_->graph.queue);
        add(impl_->block_offsets);
        add(impl_->block_cursor);
        add(impl_->block_adjacency);
        add(impl_->component_arc_sources);
        add(impl_->block_indegree);
        add(impl_->block_queue);
        add(impl_->block_seen);
        add_bytes(impl_->feedback_workspace.scratch_bytes());
        return total;
    }

    struct OwnedSplitSuperbubbleComponentStream::Impl
    {
        const split_view::SplitGraphData *graph = nullptr;
        split_view::SplitView split{};
        const topology_view::MappedTopologyView *raw_projection = nullptr;
        const split_view::SplitComponentRecord *component = nullptr;
        SuperbubbleWorkspace::Impl *workspace = nullptr;
        DirectedRawSuperbubbleSink *directed_sink = nullptr;
        DiscardRawTopologySink discard{};
        SuperbubbleKernelCertificate certificate{};
        std::uint64_t component_id = 0u;
        std::uint64_t next_block = 0u;
        bool finished = false;

        void release_source_table() noexcept
        {
            if (workspace != nullptr)
            {
                std::vector<std::uint32_t>().swap(workspace->component_arc_sources);
            }
        }

        void unbind() noexcept
        {
            release_source_table();
            if (workspace != nullptr && workspace->directed_sink == directed_sink)
            {
                workspace->directed_sink = nullptr;
            }
        }

        ~Impl() { unbind(); }
    };

    OwnedSplitSuperbubbleComponentStream::OwnedSplitSuperbubbleComponentStream(
        const split_view::SplitGraphData &graph,
        const topology_view::MappedTopologyView &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink)
        : impl_(std::make_unique<Impl>())
    {
        Impl &stream = *impl_;
        stream.graph = &graph;
        stream.raw_projection = &raw_projection;
        stream.component_id = component_id;
        stream.directed_sink = &directed_sink;
        stream.split = split_view::SplitView::bind_owned_graph_for_streaming(graph);
        stream.split.require_all_superbubbles(graph.graph_profile);
        if (component_id > invalid_id)
            fail("component id exceeds u32");
        if (!raw_projection.valid())
            fail("unbound raw projection view");
        const auto &split_header = stream.split.header();
        const auto &projection_header = raw_projection.header();
        if (split_header.shard_index != projection_header.shard_index ||
            split_header.raw_node_count != projection_header.node_count ||
            split_header.raw_node_count != raw_projection.counts().nodes ||
            split_header.raw_edge_count != projection_header.edge_count ||
            split_header.raw_edge_count != raw_projection.counts().edges ||
            (raw_projection.physical_binding() &&
             (split_header.shard_offset != projection_header.shard_offset ||
              split_header.shard_size != projection_header.shard_size)))
        {
            fail("DIRSPQR/TOPOLOGY raw projection binding");
        }
        const auto components = stream.split.components();
        if (component_id >= components.size || components.data == nullptr)
        {
            fail("component identity");
        }
        stream.component = &components.at(component_id);
        const auto &component = *stream.component;
        if (split_header.split_vertex_count > invalid_id ||
            component.vertex_begin > component.vertex_end ||
            component.vertex_end > split_header.split_vertex_count ||
            component.arc_begin > component.arc_end || component.arc_end > split_header.arc_count ||
            component.block_begin > component.block_end ||
            component.block_end > split_header.block_count)
        {
            fail("component ranges");
        }
        const auto offsets = stream.split.out_offsets();
        if (offsets.size != split_header.split_vertex_count + 1u ||
            offsets.at(component.vertex_begin) != component.arc_begin ||
            offsets.at(component.vertex_end) != component.arc_end)
        {
            fail("component CSR range");
        }

        if (!workspace.impl_)
        {
            workspace.impl_ = std::make_unique<SuperbubbleWorkspace::Impl>();
        }
        stream.workspace = workspace.impl_.get();
        if (stream.workspace->directed_sink != nullptr)
        {
            fail("superbubble workspace event sink is already bound");
        }
        stream.workspace->directed_sink = &directed_sink;
        try
        {
            stream.workspace->reset_component(static_cast<std::uint32_t>(component.vertex_begin),
                                              static_cast<std::uint32_t>(component.vertex_end));
            stream.certificate.component_id = component_id;
            stream.next_block = component.block_begin;
            stream.workspace->prepare_mini(stream.split, component, stream.certificate);
            stream.workspace->flush_mini(stream.split, raw_projection, stream.certificate,
                                         stream.discard);
        }
        catch (...)
        {
            stream.unbind();
            throw;
        }
    }

    OwnedSplitSuperbubbleComponentStream::~OwnedSplitSuperbubbleComponentStream() = default;

    void OwnedSplitSuperbubbleComponentStream::consume_block(std::uint64_t block_index,
                                                             const spqr_view::CompactSpqrTree *tree)
    {
        if (!impl_ || impl_->finished || impl_->component == nullptr || impl_->workspace == nullptr)
        {
            fail("inactive streamed component");
        }
        Impl &stream = *impl_;
        const auto &component = *stream.component;
        if (block_index != stream.next_block || block_index >= component.block_end)
        {
            fail("streamed block order");
        }
        stream.workspace->validate_block(stream.split, component, stream.component_id, block_index,
                                         stream.certificate);
        const split_view::SplitBlockView block = stream.split.block(block_index);
        const bool tree_required = block.vertices().size >= 3u;
        if (tree_required)
        {
            if (tree == nullptr || !tree->valid() || tree->block() != block.record().spqr_block ||
                tree->input_edge_count() != block.arcs().size)
            {
                fail("streamed compact SPQR block binding");
            }
        }
        else if (tree != nullptr && tree->valid())
        {
            fail("unexpected streamed compact SPQR tree");
        }

        checked_add(stream.certificate.blocks, 1u, "block counter overflow");
        if (tree_required)
        {
            stream.workspace->run_spqr_block_tree(stream.split, *stream.raw_projection, block,
                                                  *tree, stream.certificate, stream.discard);
        }
        stream.workspace->run_whole_block(stream.split, *stream.raw_projection, block,
                                          stream.certificate, stream.discard);
        ++stream.next_block;
    }

    SuperbubbleKernelCertificate OwnedSplitSuperbubbleComponentStream::finish()
    {
        if (!impl_ || impl_->finished || impl_->component == nullptr ||
            impl_->workspace == nullptr || impl_->graph == nullptr)
        {
            fail("inactive streamed component");
        }
        Impl &stream = *impl_;
        const auto &component = *stream.component;
        if (stream.next_block != component.block_end)
        {
            fail("incomplete streamed block catalogue");
        }
        // Run after the producer threads finish. All blocks are ready and the traversal plans can be freed
        split_view::validate_split_graph_data(*stream.graph);

        stream.release_source_table();
        stream.certificate.performance.retained_component_source_records =
            stream.workspace->component_arc_sources.capacity();
        stream.certificate.performance.contracted_csr_materialization_count =
            stream.workspace->contracted_csr_materialization_count;
        stream.certificate.performance.contracted_csr_reuse_count =
            stream.workspace->contracted_csr_reuse_count;
        stream.certificate.performance.feedback_cyclic_skeleton_count =
            stream.workspace->feedback_cyclic_skeleton_count;
        stream.certificate.performance.feedback_csr_materialization_count =
            stream.workspace->feedback_csr_materialization_count;
        stream.certificate.performance.feedback_csr_reuse_count =
            stream.workspace->feedback_csr_reuse_count;
        const std::uint64_t component_vertex_count = component.vertex_end - component.vertex_begin;
        const std::uint64_t component_arc_count = component.arc_end - component.arc_begin;
        const std::uint64_t component_block_count = component.block_end - component.block_begin;
        if (stream.certificate.performance.certificate_version !=
                superbubble_performance_certificate_version ||
            stream.certificate.performance.source_table_build_count != 1u ||
            stream.certificate.performance.source_table_replay_count != 0u ||
            stream.certificate.performance.component_csr_vertex_visits != component_vertex_count ||
            stream.certificate.performance.component_csr_arc_visits != component_arc_count ||
            stream.certificate.performance.validated_blocks != component_block_count ||
            stream.certificate.blocks != component_block_count ||
            stream.certificate.performance.contracted_csr_reuse_count >
                stream.certificate.performance.contracted_csr_materialization_count ||
            stream.certificate.performance.feedback_cyclic_skeleton_count !=
                stream.certificate.performance.feedback_csr_materialization_count ||
            stream.certificate.performance.feedback_csr_reuse_count !=
                stream.certificate.performance.feedback_csr_materialization_count ||
            stream.certificate.performance.feedback_csr_materialization_count >
                stream.certificate.performance.contracted_csr_materialization_count ||
            stream.certificate.performance.feedback_csr_reuse_count !=
                stream.certificate.performance.contracted_csr_reuse_count ||
            stream.certificate.performance.retained_component_source_records != 0u)
        {
            throw std::logic_error("incomplete fused streamed superbubble performance certificate");
        }
        SuperbubbleKernelCertificate result = stream.certificate;
        stream.workspace->directed_sink = nullptr;
        stream.finished = true;
        return result;
    }

    SuperbubbleKernelCertificate run_split_superbubble_component(
        const split_view::SplitView &split, const split_view::SplitComponentRecord &component,
        const topology_view::MappedTopologyView &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, RawTopologySink &sink,
        DirectedRawSuperbubbleSink *directed_sink)
    {
        if (!split.valid())
            fail("unbound split view");
        split.require_all_superbubbles(split.header().graph_profile);
        if (component_id > invalid_id)
            fail("component id exceeds u32");
        if (!raw_projection.valid())
            fail("unbound raw projection view");
        const auto &split_header = split.header();
        const auto &projection_header = raw_projection.header();
        if (split_header.shard_index != projection_header.shard_index ||
            split_header.raw_node_count != projection_header.node_count ||
            split_header.raw_node_count != raw_projection.counts().nodes ||
            split_header.raw_edge_count != projection_header.edge_count ||
            split_header.raw_edge_count != raw_projection.counts().edges ||
            (raw_projection.physical_binding() &&
             (split_header.shard_offset != projection_header.shard_offset ||
              split_header.shard_size != projection_header.shard_size)))
        {
            fail("DIRSPQR/TOPOLOGY raw projection binding");
        }
        const auto components = split.components();
        if (component_id >= components.size || components.data == nullptr ||
            &component != components.data + static_cast<std::size_t>(component_id))
        {
            fail("component identity");
        }
        const auto &header = split.header();
        if (header.split_vertex_count > invalid_id ||
            component.vertex_begin > component.vertex_end ||
            component.vertex_end > header.split_vertex_count ||
            component.arc_begin > component.arc_end || component.arc_end > header.arc_count ||
            component.block_begin > component.block_end || component.block_end > header.block_count)
        {
            fail("component ranges");
        }
        const auto offsets = split.out_offsets();
        if (offsets.size != header.split_vertex_count + 1u ||
            offsets.at(component.vertex_begin) != component.arc_begin ||
            offsets.at(component.vertex_end) != component.arc_end)
        {
            fail("component CSR range");
        }

        if (!workspace.impl_)
            workspace.impl_ = std::make_unique<SuperbubbleWorkspace::Impl>();
        SuperbubbleWorkspace::Impl &impl = *workspace.impl_;
        if (impl.directed_sink != nullptr)
        {
            fail("superbubble workspace event sink is already bound");
        }
        impl.directed_sink = directed_sink;
        struct DirectedSinkReset
        {
            DirectedRawSuperbubbleSink *&slot;
            ~DirectedSinkReset() { slot = nullptr; }
        } directed_sink_reset{impl.directed_sink};

        const std::uint32_t component_begin = static_cast<std::uint32_t>(component.vertex_begin);
        const std::uint32_t component_end = static_cast<std::uint32_t>(component.vertex_end);
        impl.reset_component(component_begin, component_end);

        const std::uint64_t component_arc_count = component.arc_end - component.arc_begin;
        if (component_arc_count >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
        {
            fail("component arc-source table width");
        }
        SuperbubbleKernelCertificate certificate;
        certificate.component_id = component_id;
        struct ComponentSourceReset
        {
            std::vector<std::uint32_t> &values;
            void release() noexcept { std::vector<std::uint32_t>().swap(values); }
            ~ComponentSourceReset() { release(); }
        } source_reset{impl.component_arc_sources};

        impl.prepare_mini(split, component, certificate);
        for (std::uint64_t block_index = component.block_begin; block_index < component.block_end;
             ++block_index)
        {
            impl.validate_block(split, component, component_id, block_index, certificate);
        }
        source_reset.release();
        certificate.performance.retained_component_source_records =
            impl.component_arc_sources.capacity();
        impl.flush_mini(split, raw_projection, certificate, sink);

        for (std::uint64_t block_index = component.block_begin; block_index < component.block_end;
             ++block_index)
        {
            const split_view::SplitBlockView block = split.block(block_index);
            checked_add(certificate.blocks, 1u, "block counter overflow");
            impl.run_spqr_block(split, raw_projection, block, certificate, sink);
            impl.run_whole_block(split, raw_projection, block, certificate, sink);
        }
        certificate.performance.contracted_csr_materialization_count =
            impl.contracted_csr_materialization_count;
        certificate.performance.contracted_csr_reuse_count = impl.contracted_csr_reuse_count;
        certificate.performance.feedback_cyclic_skeleton_count =
            impl.feedback_cyclic_skeleton_count;
        certificate.performance.feedback_csr_materialization_count =
            impl.feedback_csr_materialization_count;
        certificate.performance.feedback_csr_reuse_count = impl.feedback_csr_reuse_count;
        const std::uint64_t component_vertex_count = component.vertex_end - component.vertex_begin;
        const std::uint64_t component_block_count = component.block_end - component.block_begin;
        if (certificate.performance.certificate_version !=
                superbubble_performance_certificate_version ||
            certificate.performance.source_table_build_count != 1u ||
            certificate.performance.source_table_replay_count != 0u ||
            certificate.performance.component_csr_vertex_visits != component_vertex_count ||
            certificate.performance.component_csr_arc_visits != component_arc_count ||
            certificate.performance.validated_blocks != component_block_count ||
            certificate.performance.contracted_csr_reuse_count >
                certificate.performance.contracted_csr_materialization_count ||
            certificate.performance.feedback_cyclic_skeleton_count !=
                certificate.performance.feedback_csr_materialization_count ||
            certificate.performance.feedback_csr_reuse_count !=
                certificate.performance.feedback_csr_materialization_count ||
            certificate.performance.feedback_csr_materialization_count >
                certificate.performance.contracted_csr_materialization_count ||
            certificate.performance.feedback_csr_reuse_count !=
                certificate.performance.contracted_csr_reuse_count ||
            certificate.performance.retained_component_source_records != 0u)
        {
            throw std::logic_error("incomplete fused superbubble performance certificate");
        }
        return certificate;
    }

    SuperbubbleKernelCertificate run_owned_split_superbubble_component(
        const split_view::ValidatedSplitViewData &validated_split,
        const topology_view::MappedTopologyView &raw_projection, std::uint64_t component_id,
        SuperbubbleWorkspace &workspace, DirectedRawSuperbubbleSink &directed_sink)
    {
        const split_view::SplitView split = split_view::SplitView::bind_owned(validated_split);
        if (split.components().size != 1u)
        {
            fail("owned component count");
        }
        DiscardRawTopologySink discard;
        return run_split_superbubble_component(split, split.components().at(0), raw_projection,
                                               component_id, workspace, discard, &directed_sink);
    }

    // Finds ultrabubbles on the SPQR data, one block at a time.
    namespace
    {

        using BorrowedSpqrSkeleton = spqr_partition_index::spqr_view::BorrowedSpqrSkeleton;
        using SpqrSkeletonEdgeRecord = spqr_partition_index::spqr_view::SpqrSkeletonEdgeRecord;
        namespace topov = spqr_partition_index::topology_view;

        inline constexpr std::uint8_t k_spqr_s_node = 0u;
        inline constexpr std::uint8_t k_spqr_p_node = 1u;
        inline constexpr std::uint8_t k_spqr_r_node = 2u;
        inline constexpr std::uint8_t k_ultrabubble_mask = static_cast<std::uint8_t>(
            ::haplobubble::TopologyUltrabubble | ::haplobubble::TopologySnarl);
        inline constexpr std::uint64_t k_no_side = std::numeric_limits<std::uint64_t>::max();
        inline constexpr std::uint64_t k_conflicting_side = k_no_side - 1u;

        void ultrabubble_checked_add(std::uint64_t &target, std::uint64_t value, const char *detail)
        {
            if (value > std::numeric_limits<std::uint64_t>::max() - target)
            {
                throw std::overflow_error(std::string("ultrabubble degree overflow: ") + detail);
            }
            target += value;
        }

        std::uint8_t ultrabubble_source_sign(std::uint8_t orientation)
        {
            return static_cast<std::uint8_t>(orientation & 1u);
        }

        std::uint8_t ultrabubble_target_sign(std::uint8_t orientation)
        {
            return static_cast<std::uint8_t>((orientation & 2u) == 0u ? 1u : 0u);
        }

        bool one_bit(std::uint8_t value)
        {
            return value != 0u && (value & static_cast<std::uint8_t>(value - 1u)) == 0u;
        }

        std::uint8_t reach_index(std::uint8_t mask)
        {
            if (!one_bit(mask))
            {
                throw std::logic_error("acyclic ultrabubble expansion has no unique reachability");
            }
            for (std::uint8_t index = 0; index < 4u; ++index)
            {
                if ((mask & static_cast<std::uint8_t>(1u << index)) != 0u)
                {
                    return index;
                }
            }
            throw std::logic_error("invalid ultrabubble reachability mask");
        }

        std::uint8_t saturated_degree(std::uint64_t degree)
        {
            return static_cast<std::uint8_t>(
                std::min<std::uint64_t>(degree, topov::block_node_degree_saturated_max));
        }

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

        std::uint64_t scratch_product(std::uint64_t count, std::uint64_t width) noexcept
        {
            if (width != 0u && count > std::numeric_limits<std::uint64_t>::max() / width)
            {
                return std::numeric_limits<std::uint64_t>::max();
            }
            return count * width;
        }

    }

    struct UltrabubbleBlockWorkspace::Impl
    {
        enum class AcyclicValue : std::uint8_t
        {
            null_value = 0,
            false_value = 1,
            true_value = 2
        };

        struct ExpansionState
        {
            std::array<std::uint32_t, 2> poles{bidirected_invalid_node, bidirected_invalid_node};
            std::array<std::array<std::uint64_t, 2>, 2> pole_degree{};
            std::uint8_t reachability_mask = 0u;
            AcyclicValue acyclic = AcyclicValue::null_value;
            bool no_inner_extremity = false;
            bool has_internal_vertex = false;
            bool initialized = false;
        };

        struct NodeState
        {
            ExpansionState down;
            ExpansionState up;
            bool postorder_done = false;
            bool outgoing_ready = false;
        };

        struct BranchMeta
        {
            std::uint32_t local_edge = bidirected_invalid_node;
            std::uint32_t neighbor = bidirected_invalid_node;
            const ExpansionState *state = nullptr;
            BidirectedEdge summary{};
            bool has_summary = false;
        };

        struct PItem
        {
            std::array<std::array<std::uint64_t, 2>, 2> degree{};
            std::uint32_t neighbor = bidirected_invalid_node;
            bool real = false;
            bool good = false;
            bool internal = false;
        };

        struct SoloRunnerState
        {
        };

        const topov::MappedTopologyView *topology = nullptr;
        topov::TopologyBlockRecord block{};
        const spqr_partition_index::spqr_view::BorrowedSpqrTree *tree = nullptr;
        const SpqrTraversalPlan *plan = nullptr;

        std::vector<NodeState> node_states;
        std::vector<std::uint32_t> topology_nodes;
        std::vector<std::uint64_t> raw_nodes;
        std::vector<std::uint32_t> node_flags;
        std::vector<std::uint8_t> confined_masks;
        std::vector<BidirectedEdge> block_edges;
        std::vector<std::array<std::uint64_t, 2>> block_degree;

        const topov::TopologyCutRecord *cache_cuts_data = nullptr;
        std::uint64_t cache_cuts_size = 0;
        const topov::TopologyCutIncidenceRecord *cache_incidences_data = nullptr;
        std::uint64_t cache_incidences_size = 0;
        const topov::TopologyBlockRecord *cache_blocks_data = nullptr;
        std::uint64_t cache_blocks_size = 0;
        const std::uint32_t *cache_block_nodes_data = nullptr;
        std::uint64_t cache_block_nodes_size = 0;
        const std::uint8_t *cache_degree_codes_data = nullptr;
        std::uint64_t cache_degree_codes_size = 0;
        std::unordered_map<std::uint32_t, std::uint64_t> cut_by_node;
        std::vector<std::uint8_t> cut_side_block_counts;

        std::vector<std::array<std::uint64_t, 2>> local_degree;
        std::vector<std::uint8_t> local_extremity;
        std::vector<BidirectedEdge> effective_edges;
        std::vector<BranchMeta> branches;
        std::vector<PItem> p_items;
        std::vector<std::uint8_t> feedback_marks;
        std::vector<std::array<std::uint64_t, 2>> side_profiles;

        BidirectedGraphWorkspace acyclic_workspace;
        BidirectedFeedbackEdgeWorkspace feedback_workspace;
        SpqrRerootWorkspace<SoloRunnerState> solo_traversal;

        void clear()
        {
            topology = nullptr;
            block = {};
            tree = nullptr;
            plan = nullptr;
            node_states.clear();
            topology_nodes.clear();
            raw_nodes.clear();
            node_flags.clear();
            confined_masks.clear();
            block_edges.clear();
            block_degree.clear();
            cache_cuts_data = nullptr;
            cache_cuts_size = 0;
            cache_incidences_data = nullptr;
            cache_incidences_size = 0;
            cache_blocks_data = nullptr;
            cache_blocks_size = 0;
            cache_block_nodes_data = nullptr;
            cache_block_nodes_size = 0;
            cache_degree_codes_data = nullptr;
            cache_degree_codes_size = 0;
            cut_by_node.clear();
            cut_side_block_counts.clear();
            local_degree.clear();
            local_extremity.clear();
            effective_edges.clear();
            branches.clear();
            p_items.clear();
            feedback_marks.clear();
            side_profiles.clear();
            acyclic_workspace.clear();
            feedback_workspace.clear();
        }

        bool cache_matches(const topov::MappedTopologyView &view) const
        {
            const auto cuts = view.cuts();
            const auto incidences = view.cut_incidences();
            const auto blocks = view.blocks();
            const auto nodes = view.block_nodes();
            const auto degrees = view.block_node_degree_codes();
            return cache_cuts_data == cuts.data && cache_cuts_size == cuts.size &&
                   cache_incidences_data == incidences.data &&
                   cache_incidences_size == incidences.size && cache_blocks_data == blocks.data &&
                   cache_blocks_size == blocks.size && cache_block_nodes_data == nodes.data &&
                   cache_block_nodes_size == nodes.size &&
                   cache_degree_codes_data == degrees.data &&
                   cache_degree_codes_size == degrees.size;
        }

        void prepare_cut_cache(const topov::MappedTopologyView &view)
        {
            if (cache_matches(view))
                return;

            const auto cuts = view.cuts();
            const auto incidences = view.cut_incidences();
            const auto blocks = view.blocks();
            const auto block_nodes_column = view.block_nodes();
            const auto degree_codes = view.block_node_degree_codes();
            if (degree_codes.size != block_nodes_column.size)
            {
                throw std::runtime_error("ultrabubble kernel requires block-node degree codes");
            }

            cut_by_node.clear();
            if (cuts.size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                throw std::overflow_error("TOPOLOGY cut cache exceeds addressable storage");
            }
            const std::size_t cut_count = static_cast<std::size_t>(cuts.size);
            const std::size_t maximum = std::numeric_limits<std::size_t>::max();
            const std::size_t reserve_count =
                cut_count > (maximum - 1u) / 2u ? maximum : cut_count * 2u + 1u;
            cut_by_node.reserve(reserve_count);
            cut_side_block_counts.assign(static_cast<std::size_t>(cuts.size), 0u);
            for (std::uint64_t cut_index = 0; cut_index < cuts.size; ++cut_index)
            {
                const topov::TopologyCutRecord &cut = cuts.at(cut_index);
                if (!cut_by_node.emplace(cut.node, cut_index).second)
                {
                    throw std::runtime_error("TOPOLOGY repeats a cut node");
                }
                std::uint8_t plus_blocks = 0u;
                std::uint8_t minus_blocks = 0u;
                for (std::uint64_t at = cut.incidence_begin; at < cut.incidence_end; ++at)
                {
                    const topov::TopologyCutIncidenceRecord &incidence = incidences.at(at);
                    const topov::TopologyBlockRecord &incident_block = blocks.at(incidence.block);
                    const std::uint64_t local_count =
                        incident_block.node_end - incident_block.node_begin;
                    if (incidence.block_local >= local_count)
                    {
                        throw std::runtime_error("TOPOLOGY cut incidence is outside its block");
                    }
                    const std::uint64_t column = incident_block.node_begin + incidence.block_local;
                    if (block_nodes_column.at(column) != cut.node)
                    {
                        throw std::runtime_error("TOPOLOGY cut incidence names a different node");
                    }
                    const std::uint8_t code = degree_codes.at(column);
                    if (topov::decode_block_node_degree_plus(code) != 0u)
                    {
                        plus_blocks =
                            static_cast<std::uint8_t>(std::min<unsigned>(2u, plus_blocks + 1u));
                    }
                    if (topov::decode_block_node_degree_minus(code) != 0u)
                    {
                        minus_blocks =
                            static_cast<std::uint8_t>(std::min<unsigned>(2u, minus_blocks + 1u));
                    }
                }
                cut_side_block_counts[static_cast<std::size_t>(cut_index)] =
                    static_cast<std::uint8_t>(plus_blocks | (minus_blocks << 2u));
            }

            cache_cuts_data = cuts.data;
            cache_cuts_size = cuts.size;
            cache_incidences_data = incidences.data;
            cache_incidences_size = incidences.size;
            cache_blocks_data = blocks.data;
            cache_blocks_size = blocks.size;
            cache_block_nodes_data = block_nodes_column.data;
            cache_block_nodes_size = block_nodes_column.size;
            cache_degree_codes_data = degree_codes.data;
            cache_degree_codes_size = degree_codes.size;
        }

        void prepare(const topov::MappedTopologyView &view,
                     const topov::TopologyBlockRecord &block_record,
                     const spqr_partition_index::spqr_view::BorrowedSpqrTree &bound_tree,
                     const SpqrTraversalPlan &bound_plan)
        {
            require_spqr_traversal_plan_binding(bound_tree, bound_plan);
            if (!view.valid() || !bound_tree.valid())
            {
                throw std::invalid_argument("ultrabubble kernel received an unbound mapped view");
            }
            if (block_record.block != bound_tree.block() ||
                bound_plan.block() != bound_tree.block())
            {
                throw std::invalid_argument("ultrabubble block, tree and traversal plan disagree");
            }

            const auto view_nodes = view.nodes();
            const auto block_nodes_column = view.block_nodes();
            const auto degree_codes = view.block_node_degree_codes();
            const auto input_orientations = view.block_input_orientations();
            const auto input_endpoints = view.block_input_endpoints();
            const auto input_ids = view.block_input_edge_ids();
            if (block_record.node_begin > block_record.node_end ||
                block_record.node_end > block_nodes_column.size ||
                block_record.input_edge_begin > block_record.input_edge_end ||
                block_record.input_edge_end > input_orientations.size ||
                block_record.input_edge_end > input_endpoints.size ||
                block_record.input_edge_end > input_ids.size ||
                degree_codes.size != block_nodes_column.size)
            {
                throw std::invalid_argument("ultrabubble block ranges are invalid");
            }

            const std::uint64_t local_node_count = block_record.node_end - block_record.node_begin;
            const std::uint64_t local_edge_count =
                block_record.input_edge_end - block_record.input_edge_begin;
            if (local_node_count > std::numeric_limits<std::uint32_t>::max() ||
                local_edge_count > std::numeric_limits<std::uint32_t>::max() ||
                bound_tree.input_edge_count() != local_edge_count)
            {
                throw std::overflow_error("ultrabubble block does not fit SPQR local ids");
            }

            prepare_cut_cache(view);
            topology = &view;
            block = block_record;
            tree = &bound_tree;
            plan = &bound_plan;
            node_states.clear();
            node_states.resize(bound_plan.tree_node_count());

            const std::size_t node_count = static_cast<std::size_t>(local_node_count);
            topology_nodes.resize(node_count);
            raw_nodes.resize(node_count);
            node_flags.resize(node_count);
            confined_masks.assign(node_count, 0u);
            block_degree.assign(node_count, {0u, 0u});
            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint32_t topology_node =
                    block_nodes_column.at(block_record.node_begin + local);
                if (topology_node >= view_nodes.size)
                {
                    throw std::runtime_error("ultrabubble block node is outside TOPOLOGY nodes");
                }
                topology_nodes[local] = topology_node;
                raw_nodes[local] = view.global_node(topology_node);
                node_flags[local] = view_nodes.at(topology_node).flags;

                if ((node_flags[local] & topov::node_cut_flag) == 0u)
                {
                    confined_masks[local] = 3u;
                }
                else
                {
                    const auto found = cut_by_node.find(topology_node);
                    if (found == cut_by_node.end())
                    {
                        throw std::runtime_error("TOPOLOGY cut flag has no cut record");
                    }
                    const std::uint8_t counts =
                        cut_side_block_counts[static_cast<std::size_t>(found->second)];
                    const std::uint8_t plus = static_cast<std::uint8_t>(counts & 3u);
                    const std::uint8_t minus = static_cast<std::uint8_t>((counts >> 2u) & 3u);
                    confined_masks[local] =
                        static_cast<std::uint8_t>((plus == 1u ? 1u : 0u) | (minus == 1u ? 2u : 0u));
                }
            }

            block_edges.clear();
            block_edges.reserve(static_cast<std::size_t>(local_edge_count));
            for (std::uint32_t edge = 0; edge < static_cast<std::uint32_t>(local_edge_count);
                 ++edge)
            {
                const std::uint64_t column = block_record.input_edge_begin + edge;
                const topov::TopologyEndpointRecord &endpoints = input_endpoints.at(column);
                const std::uint8_t orientation = input_orientations.at(column);
                if (endpoints.source >= local_node_count || endpoints.target >= local_node_count ||
                    orientation > 3u)
                {
                    throw std::runtime_error("ultrabubble input edge has invalid endpoints/signs");
                }
                BidirectedEdge item{endpoints.source, endpoints.target,
                                    ultrabubble_source_sign(orientation),
                                    ultrabubble_target_sign(orientation), edge};
                block_edges.push_back(item);
                ultrabubble_checked_add(block_degree[item.first][item.first_sign], 1u,
                                        "block source");
                ultrabubble_checked_add(block_degree[item.second][item.second_sign], 1u,
                                        "block target");
            }

            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint8_t code = degree_codes.at(block_record.node_begin + local);
                if (topov::decode_block_node_degree_plus(code) !=
                        saturated_degree(block_degree[local][0]) ||
                    topov::decode_block_node_degree_minus(code) !=
                        saturated_degree(block_degree[local][1]))
                {
                    throw std::runtime_error("ultrabubble degree codes disagree with input signs");
                }
            }

            for (std::uint32_t node = 0; node < bound_tree.tree_node_count(); ++node)
            {
                if (bound_tree.node_type(node) > k_spqr_r_node)
                {
                    throw std::runtime_error("ultrabubble tree has an unknown SPQR node type");
                }
                const BorrowedSpqrSkeleton skeleton = bound_tree.skeleton(node);
                if (skeleton.mapping().size() != skeleton.node_count())
                {
                    throw std::runtime_error("ultrabubble skeleton mapping size disagrees");
                }
                for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
                {
                    if (skeleton.original(local) >= local_node_count)
                    {
                        throw std::runtime_error("ultrabubble skeleton original is outside block");
                    }
                }
                for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
                {
                    const SpqrSkeletonEdgeRecord &item = skeleton.edge(edge);
                    if (item.source >= skeleton.node_count() ||
                        item.target >= skeleton.node_count())
                    {
                        throw std::runtime_error("ultrabubble skeleton edge endpoint is invalid");
                    }
                    if (skeleton.is_virtual(edge))
                    {
                        const auto twin = skeleton.twin(edge);
                        if (!twin.valid())
                        {
                            throw std::runtime_error("ultrabubble virtual edge has no twin");
                        }
                    }
                    else if (skeleton.real_edge(edge) >= local_edge_count)
                    {
                        throw std::runtime_error("ultrabubble real edge id is outside block");
                    }
                }
            }

            local_degree.clear();
            local_extremity.clear();
            effective_edges.clear();
            branches.clear();
            p_items.clear();
            feedback_marks.clear();
            side_profiles.clear();
        }

        // The early cases of Algorithm 4 (ultrabubble paper) also apply to blocks with no SPQR tree
        void prepare_non_tree(const topov::MappedTopologyView &view,
                              const topov::TopologyBlockRecord &block_record)
        {
            if (!view.valid())
            {
                throw std::invalid_argument("non-tree ultrabubble kernel received an unbound view");
            }
            const auto blocks = view.blocks();
            if (block_record.block >= blocks.size)
            {
                throw std::invalid_argument("non-tree ultrabubble block id is outside TOPOLOGY");
            }
            const topov::TopologyBlockRecord &canonical = blocks.at(block_record.block);
            if (canonical.block != block_record.block ||
                canonical.component != block_record.component ||
                canonical.node_begin != block_record.node_begin ||
                canonical.node_end != block_record.node_end ||
                canonical.input_edge_begin != block_record.input_edge_begin ||
                canonical.input_edge_end != block_record.input_edge_end)
            {
                throw std::invalid_argument("non-tree ultrabubble block record is not canonical");
            }

            const auto view_nodes = view.nodes();
            const auto block_nodes_column = view.block_nodes();
            const auto degree_codes = view.block_node_degree_codes();
            const auto input_orientations = view.block_input_orientations();
            const auto input_endpoints = view.block_input_endpoints();
            const auto input_ids = view.block_input_edge_ids();
            if (block_record.node_begin > block_record.node_end ||
                block_record.node_end > block_nodes_column.size ||
                block_record.input_edge_begin > block_record.input_edge_end ||
                block_record.input_edge_end > input_orientations.size ||
                block_record.input_edge_end > input_endpoints.size ||
                block_record.input_edge_end > input_ids.size ||
                degree_codes.size != block_nodes_column.size)
            {
                throw std::invalid_argument("non-tree ultrabubble block ranges are invalid");
            }

            const std::uint64_t local_node_count = block_record.node_end - block_record.node_begin;
            const std::uint64_t local_edge_count =
                block_record.input_edge_end - block_record.input_edge_begin;
            if (local_node_count > std::numeric_limits<std::uint32_t>::max() ||
                local_edge_count > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::overflow_error("non-tree ultrabubble block does not fit local ids");
            }

            prepare_cut_cache(view);
            topology = &view;
            block = block_record;
            tree = nullptr;
            plan = nullptr;
            node_states.clear();

            const std::size_t node_count = static_cast<std::size_t>(local_node_count);
            topology_nodes.resize(node_count);
            raw_nodes.resize(node_count);
            node_flags.resize(node_count);
            confined_masks.assign(node_count, 0u);
            block_degree.assign(node_count, {0u, 0u});
            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint32_t topology_node =
                    block_nodes_column.at(block_record.node_begin + local);
                if (topology_node >= view_nodes.size)
                {
                    throw std::runtime_error("non-tree block node is outside TOPOLOGY nodes");
                }
                topology_nodes[local] = topology_node;
                raw_nodes[local] = view.global_node(topology_node);
                node_flags[local] = view_nodes.at(topology_node).flags;

                if ((node_flags[local] & topov::node_cut_flag) == 0u)
                {
                    confined_masks[local] = 3u;
                }
                else
                {
                    const auto found = cut_by_node.find(topology_node);
                    if (found == cut_by_node.end())
                    {
                        throw std::runtime_error("TOPOLOGY cut flag has no cut record");
                    }
                    const std::uint8_t counts =
                        cut_side_block_counts[static_cast<std::size_t>(found->second)];
                    const std::uint8_t plus = static_cast<std::uint8_t>(counts & 3u);
                    const std::uint8_t minus = static_cast<std::uint8_t>((counts >> 2u) & 3u);
                    confined_masks[local] =
                        static_cast<std::uint8_t>((plus == 1u ? 1u : 0u) | (minus == 1u ? 2u : 0u));
                }
            }

            block_edges.clear();
            block_edges.reserve(static_cast<std::size_t>(local_edge_count));
            for (std::uint32_t edge = 0; edge < static_cast<std::uint32_t>(local_edge_count);
                 ++edge)
            {
                const std::uint64_t column = block_record.input_edge_begin + edge;
                const topov::TopologyEndpointRecord &endpoints = input_endpoints.at(column);
                const std::uint8_t orientation = input_orientations.at(column);
                if (endpoints.source >= local_node_count || endpoints.target >= local_node_count ||
                    orientation > 3u)
                {
                    throw std::runtime_error("non-tree input edge has invalid endpoints/signs");
                }
                const BidirectedEdge item{endpoints.source, endpoints.target,
                                          ultrabubble_source_sign(orientation),
                                          ultrabubble_target_sign(orientation), edge};
                block_edges.push_back(item);
                ultrabubble_checked_add(block_degree[item.first][item.first_sign], 1u,
                                        "non-tree block source");
                ultrabubble_checked_add(block_degree[item.second][item.second_sign], 1u,
                                        "non-tree block target");
            }

            for (std::uint32_t local = 0; local < static_cast<std::uint32_t>(local_node_count);
                 ++local)
            {
                const std::uint8_t code = degree_codes.at(block_record.node_begin + local);
                if (topov::decode_block_node_degree_plus(code) !=
                        saturated_degree(block_degree[local][0]) ||
                    topov::decode_block_node_degree_minus(code) !=
                        saturated_degree(block_degree[local][1]))
                {
                    throw std::runtime_error("non-tree degree codes disagree with input signs");
                }
            }

            local_degree.clear();
            local_extremity.clear();
            effective_edges.clear();
            branches.clear();
            p_items.clear();
            feedback_marks.clear();
            side_profiles.clear();
        }

        bool is_extremity(std::uint32_t block_local) const
        {
            const std::uint32_t flags = node_flags.at(block_local);
            return (flags & (topov::node_tip_flag | topov::node_cut_flag)) != 0u;
        }

        bool side_confined(std::uint32_t block_local, std::uint8_t sign) const
        {
            return (confined_masks.at(block_local) & static_cast<std::uint8_t>(1u << sign)) != 0u;
        }

        BidirectedEdge real_skeleton_edge(const BorrowedSpqrSkeleton &skeleton,
                                          std::uint32_t local_edge) const
        {
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(local_edge);
            const BidirectedEdge &input = block_edges.at(skeleton.real_edge(local_edge));
            const std::uint32_t first_original = skeleton.original(edge.source);
            const std::uint32_t second_original = skeleton.original(edge.target);
            if (first_original == input.first && second_original == input.second)
            {
                return {edge.source, edge.target, input.first_sign, input.second_sign, local_edge};
            }
            if (first_original == input.second && second_original == input.first)
            {
                return {edge.source, edge.target, input.second_sign, input.first_sign, local_edge};
            }
            throw std::runtime_error("SPQR real edge endpoints disagree with TOPOLOGY input");
        }

        const ExpansionState &branch_state(std::uint32_t current, std::uint32_t neighbor) const
        {
            if (plan->parent(neighbor) == current)
            {
                const ExpansionState &result = node_states.at(neighbor).down;
                if (!result.initialized)
                {
                    throw std::logic_error("ultrabubble child state is not initialized");
                }
                return result;
            }
            if (plan->parent(current) == neighbor)
            {
                const ExpansionState &result = node_states.at(current).up;
                if (!result.initialized)
                {
                    throw std::logic_error("ultrabubble parent-side state is not initialized");
                }
                return result;
            }
            throw std::logic_error("ultrabubble virtual twin is not a traversal neighbor");
        }

        static std::uint32_t pole_index(const ExpansionState &state, std::uint32_t block_local)
        {
            if (state.poles[0] == block_local)
                return 0u;
            if (state.poles[1] == block_local)
                return 1u;
            throw std::runtime_error("ultrabubble branch poles disagree with skeleton edge");
        }

        static std::uint64_t degree_at(const ExpansionState &state, std::uint32_t block_local,
                                       std::uint8_t sign)
        {
            return state.pole_degree[pole_index(state, block_local)][sign];
        }

        BidirectedEdge summary_edge(const BorrowedSpqrSkeleton &skeleton, std::uint32_t local_edge,
                                    const ExpansionState &state) const
        {
            if (state.acyclic != AcyclicValue::true_value)
            {
                throw std::logic_error("cannot summarize a cyclic ultrabubble branch");
            }
            const std::uint8_t index = reach_index(state.reachability_mask);
            const std::uint8_t first_state_sign = static_cast<std::uint8_t>(index >> 1u);
            const std::uint8_t second_state_sign = static_cast<std::uint8_t>(index & 1u);
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(local_edge);
            const std::uint32_t first_original = skeleton.original(edge.source);
            const std::uint32_t second_original = skeleton.original(edge.target);
            const std::uint32_t first_pole = pole_index(state, first_original);
            const std::uint32_t second_pole = pole_index(state, second_original);
            const std::array<std::uint8_t, 2> signs{first_state_sign, second_state_sign};
            return {edge.source, edge.target, signs[first_pole], signs[second_pole], local_edge};
        }

        void add_real_degrees(const BidirectedEdge &edge,
                              std::vector<std::array<std::uint64_t, 2>> &degrees)
        {
            ultrabubble_checked_add(degrees.at(edge.first)[edge.first_sign], 1u,
                                    "real skeleton first endpoint");
            ultrabubble_checked_add(degrees.at(edge.second)[edge.second_sign], 1u,
                                    "real skeleton second endpoint");
        }

        void add_branch_degrees(const BorrowedSpqrSkeleton &skeleton, std::uint32_t local_edge,
                                const ExpansionState &state,
                                std::vector<std::array<std::uint64_t, 2>> &degrees)
        {
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(local_edge);
            const std::uint32_t first_original = skeleton.original(edge.source);
            const std::uint32_t second_original = skeleton.original(edge.target);
            for (std::uint8_t sign = 0; sign < 2u; ++sign)
            {
                ultrabubble_checked_add(degrees.at(edge.source)[sign],
                                        degree_at(state, first_original, sign),
                                        "virtual skeleton first endpoint");
                ultrabubble_checked_add(degrees.at(edge.target)[sign],
                                        degree_at(state, second_original, sign),
                                        "virtual skeleton second endpoint");
            }
        }

        std::uint32_t parent_edge(std::uint32_t node) const
        {
            if (node == plan->root())
                return bidirected_invalid_node;
            const std::uint32_t parent = plan->parent(node);
            const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
            std::uint32_t found = bidirected_invalid_node;
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                if (!skeleton.is_virtual(edge))
                    continue;
                if (skeleton.twin(edge).tree_node != parent)
                    continue;
                if (found != bidirected_invalid_node)
                {
                    throw std::runtime_error("SPQR tree repeats its parent virtual edge");
                }
                found = edge;
            }
            if (found == bidirected_invalid_node)
            {
                throw std::runtime_error("SPQR tree parent has no virtual edge");
            }
            return found;
        }

        ExpansionState compute_direct(std::uint32_t node, std::uint32_t excluded_edge)
        {
            const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
            if (excluded_edge >= skeleton.edge_count() || !skeleton.is_virtual(excluded_edge))
            {
                throw std::invalid_argument("ultrabubble state exclusion is not virtual");
            }
            const SpqrSkeletonEdgeRecord &excluded = skeleton.edge(excluded_edge);
            ExpansionState result;
            result.initialized = true;
            result.poles = {skeleton.original(excluded.source), skeleton.original(excluded.target)};
            result.no_inner_extremity = true;
            result.has_internal_vertex = skeleton.node_count() > 2u;

            local_degree.assign(static_cast<std::size_t>(skeleton.node_count()), {0u, 0u});
            for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
            {
                const std::uint32_t original = skeleton.original(local);
                if (original != result.poles[0] && original != result.poles[1] &&
                    is_extremity(original))
                {
                    result.no_inner_extremity = false;
                }
            }

            effective_edges.clear();
            bool included_cyclic = false;
            for (std::uint32_t local_edge = 0; local_edge < skeleton.edge_count(); ++local_edge)
            {
                if (local_edge == excluded_edge)
                    continue;
                if (!skeleton.is_virtual(local_edge))
                {
                    const BidirectedEdge edge = real_skeleton_edge(skeleton, local_edge);
                    add_real_degrees(edge, local_degree);
                    effective_edges.push_back(edge);
                    continue;
                }
                const std::uint32_t neighbor = skeleton.twin(local_edge).tree_node;
                const ExpansionState &sub = branch_state(node, neighbor);
                result.no_inner_extremity &= sub.no_inner_extremity;
                result.has_internal_vertex |= sub.has_internal_vertex;
                add_branch_degrees(skeleton, local_edge, sub, local_degree);
                if (sub.acyclic == AcyclicValue::true_value)
                {
                    effective_edges.push_back(summary_edge(skeleton, local_edge, sub));
                }
                else
                {
                    included_cyclic = true;
                }
            }

            for (std::uint8_t sign = 0; sign < 2u; ++sign)
            {
                result.pole_degree[0][sign] = local_degree.at(excluded.source)[sign];
                result.pole_degree[1][sign] = local_degree.at(excluded.target)[sign];
            }

            if (!result.no_inner_extremity)
            {
                result.acyclic = AcyclicValue::null_value;
                return result;
            }
            if (included_cyclic)
            {
                result.acyclic = AcyclicValue::false_value;
                return result;
            }

            const BidirectedGraphView graph{
                skeleton.node_count(), effective_edges.empty() ? nullptr : effective_edges.data(),
                static_cast<std::uint64_t>(effective_edges.size())};
            const BidirectedTwoTipResult analysis = analyze_bidirected_two_tip_acyclic(
                graph, excluded.source, excluded.target, acyclic_workspace);
            if (!analysis.connected)
            {
                throw std::runtime_error("SPQR split expansion is disconnected");
            }
            if (!analysis.acyclic)
            {
                result.acyclic = AcyclicValue::false_value;
                return result;
            }
            if (!analysis.has_expected_tips || !one_bit(analysis.reachability_mask))
            {
                throw std::logic_error("acyclic SPQR expansion lacks its two pole tips");
            }
            result.acyclic = AcyclicValue::true_value;
            result.reachability_mask = analysis.reachability_mask;
            return result;
        }

        void postorder(std::uint32_t node)
        {
            NodeState &state = node_states.at(node);
            if (state.postorder_done)
            {
                throw std::logic_error("ultrabubble postorder node was visited twice");
            }
            for (const std::uint32_t child : plan->children(node))
            {
                if (!node_states.at(child).postorder_done)
                {
                    throw std::logic_error("ultrabubble postorder is not child-first");
                }
            }
            if (node != plan->root())
            {
                state.down = compute_direct(node, parent_edge(node));
            }
            state.postorder_done = true;
        }

        bool local_no_inner_for_exclusion(const BorrowedSpqrSkeleton &skeleton,
                                          const BranchMeta &excluded, std::uint64_t local_bad_count,
                                          std::uint64_t bad_branch_count) const
        {
            const ExpansionState &sub = *excluded.state;
            const std::uint64_t included_bad =
                bad_branch_count - (sub.no_inner_extremity ? 0u : 1u);
            if (included_bad != 0u)
                return false;
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(excluded.local_edge);
            std::uint64_t remaining_local_bad = local_bad_count;
            if (local_extremity.at(edge.source) != 0u)
            {
                --remaining_local_bad;
            }
            if (edge.target != edge.source && local_extremity.at(edge.target) != 0u)
            {
                --remaining_local_bad;
            }
            return remaining_local_bad == 0u;
        }

        void fill_aggregate_state(const BorrowedSpqrSkeleton &skeleton, const BranchMeta &excluded,
                                  std::uint64_t internal_branch_count, bool no_inner,
                                  ExpansionState &output)
        {
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(excluded.local_edge);
            output = ExpansionState{};
            output.initialized = true;
            output.poles = {skeleton.original(edge.source), skeleton.original(edge.target)};
            output.no_inner_extremity = no_inner;
            output.has_internal_vertex =
                skeleton.node_count() > 2u ||
                internal_branch_count - (excluded.state->has_internal_vertex ? 1u : 0u) != 0u;
            for (std::uint8_t sign = 0; sign < 2u; ++sign)
            {
                const std::uint64_t subtract_first =
                    degree_at(*excluded.state, output.poles[0], sign);
                const std::uint64_t subtract_second =
                    degree_at(*excluded.state, output.poles[1], sign);
                const std::uint64_t full_first = local_degree.at(edge.source)[sign];
                const std::uint64_t full_second = local_degree.at(edge.target)[sign];
                if (subtract_first > full_first || subtract_second > full_second)
                {
                    throw std::logic_error("ultrabubble branch degree exceeds full skeleton");
                }
                output.pole_degree[0][sign] = full_first - subtract_first;
                output.pole_degree[1][sign] = full_second - subtract_second;
            }
        }

        void set_acyclic_reach(ExpansionState &state)
        {
            std::array<std::uint8_t, 2> signs{};
            for (std::uint32_t pole = 0; pole < 2u; ++pole)
            {
                const bool plus = state.pole_degree[pole][0] != 0u;
                const bool minus = state.pole_degree[pole][1] != 0u;
                if (plus == minus)
                {
                    throw std::logic_error("acyclic complement does not have a pole tip");
                }
                signs[pole] = minus ? 1u : 0u;
            }
            state.acyclic = AcyclicValue::true_value;
            state.reachability_mask = static_cast<std::uint8_t>(1u << (2u * signs[0] + signs[1]));
        }

        std::uint8_t normalized_signature(const BidirectedEdge &edge) const
        {
            if (edge.first == 0u && edge.second == 1u)
            {
                return static_cast<std::uint8_t>(2u * edge.first_sign + edge.second_sign);
            }
            if (edge.first == 1u && edge.second == 0u)
            {
                return static_cast<std::uint8_t>(2u * edge.second_sign + edge.first_sign);
            }
            throw std::runtime_error("P-node edge does not join its two poles");
        }

        void prepare_outgoing(std::uint32_t node)
        {
            NodeState &node_state = node_states.at(node);
            if (node_state.outgoing_ready)
                return;
            if (!node_state.postorder_done)
            {
                throw std::logic_error("ultrabubble reroot began before postorder");
            }
            if (node != plan->root() && !node_state.up.initialized)
            {
                throw std::logic_error("ultrabubble parent-side state is unavailable");
            }

            const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
            local_degree.assign(static_cast<std::size_t>(skeleton.node_count()), {0u, 0u});
            local_extremity.assign(static_cast<std::size_t>(skeleton.node_count()), 0u);
            std::uint64_t local_bad_count = 0u;
            for (std::uint32_t local = 0; local < skeleton.node_count(); ++local)
            {
                if (is_extremity(skeleton.original(local)))
                {
                    local_extremity[local] = 1u;
                    ++local_bad_count;
                }
            }

            branches.clear();
            effective_edges.clear();
            std::uint64_t bad_branch_count = 0u;
            std::uint64_t cyclic_branch_count = 0u;
            std::uint64_t internal_branch_count = 0u;
            bool has_child_branch = false;
            for (std::uint32_t local_edge = 0; local_edge < skeleton.edge_count(); ++local_edge)
            {
                if (!skeleton.is_virtual(local_edge))
                {
                    const BidirectedEdge edge = real_skeleton_edge(skeleton, local_edge);
                    add_real_degrees(edge, local_degree);
                    effective_edges.push_back(edge);
                    continue;
                }
                const std::uint32_t neighbor = skeleton.twin(local_edge).tree_node;
                has_child_branch |= plan->parent(neighbor) == node;
                const ExpansionState &sub = branch_state(node, neighbor);
                add_branch_degrees(skeleton, local_edge, sub, local_degree);
                BranchMeta branch;
                branch.local_edge = local_edge;
                branch.neighbor = neighbor;
                branch.state = &sub;
                if (!sub.no_inner_extremity)
                {
                    ++bad_branch_count;
                }
                else if (sub.acyclic != AcyclicValue::true_value)
                {
                    ++cyclic_branch_count;
                }
                if (sub.has_internal_vertex)
                {
                    ++internal_branch_count;
                }
                if (sub.acyclic == AcyclicValue::true_value)
                {
                    branch.summary = summary_edge(skeleton, local_edge, sub);
                    branch.has_summary = true;
                    effective_edges.push_back(branch.summary);
                }
                branches.push_back(branch);
            }

            const bool is_p = tree->node_type(node) == k_spqr_p_node;
            if (is_p && skeleton.node_count() != 2u)
            {
                throw std::runtime_error("SPQR P-node does not have exactly two poles");
            }

            std::array<std::uint64_t, 4> p_signature_counts{};
            if (is_p)
            {
                for (const BidirectedEdge &edge : effective_edges)
                {
                    ultrabubble_checked_add(p_signature_counts[normalized_signature(edge)], 1u,
                                            "P-node signature");
                }
            }

            bool feedback_usable = false;
            BidirectedFeedbackEdgeResult feedback{};
            feedback_marks.assign(static_cast<std::size_t>(skeleton.edge_count()), 0u);
            if (!is_p && has_child_branch && bad_branch_count == 0u && cyclic_branch_count == 0u)
            {
                bool tipless = true;
                for (const auto &degree : local_degree)
                {
                    if (degree[0] == 0u || degree[1] == 0u)
                    {
                        tipless = false;
                        break;
                    }
                }
                if (tipless)
                {
                    const BidirectedGraphView full_graph{
                        skeleton.node_count(),
                        effective_edges.empty() ? nullptr : effective_edges.data(),
                        static_cast<std::uint64_t>(effective_edges.size())};
                    feedback =
                        compute_tipless_bidirected_feedback_edges(full_graph, feedback_workspace);
                    feedback_usable = true;
                    for (std::uint64_t index = 0; index < feedback.feedback_edge_count; ++index)
                    {
                        const std::uint32_t local_edge =
                            feedback.feedback_edge_ids[static_cast<std::size_t>(index)];
                        if (local_edge >= skeleton.edge_count())
                        {
                            throw std::logic_error("feedback helper returned an unknown edge");
                        }
                        feedback_marks[local_edge] = 1u;
                    }
                }
            }

            for (const BranchMeta &excluded : branches)
            {
                if (plan->parent(excluded.neighbor) != node)
                {
                    continue;
                }
                ExpansionState output;
                const bool no_inner = local_no_inner_for_exclusion(
                    skeleton, excluded, local_bad_count, bad_branch_count);
                fill_aggregate_state(skeleton, excluded, internal_branch_count, no_inner, output);
                if (!no_inner)
                {
                    output.acyclic = AcyclicValue::null_value;
                    node_states.at(excluded.neighbor).up = output;
                    continue;
                }

                const bool excluded_cyclic = excluded.state->no_inner_extremity &&
                                             excluded.state->acyclic != AcyclicValue::true_value;
                const std::uint64_t included_cyclic =
                    cyclic_branch_count - (excluded_cyclic ? 1u : 0u);
                if (included_cyclic != 0u)
                {
                    output.acyclic = AcyclicValue::false_value;
                    node_states.at(excluded.neighbor).up = output;
                    continue;
                }

                if (is_p)
                {
                    std::array<std::uint64_t, 4> counts = p_signature_counts;
                    if (excluded.has_summary)
                    {
                        const std::uint8_t signature = normalized_signature(excluded.summary);
                        if (counts[signature] == 0u)
                        {
                            throw std::logic_error("P-node summary count underflow");
                        }
                        --counts[signature];
                    }
                    std::uint32_t nonempty = 0u;
                    for (const std::uint64_t count : counts)
                    {
                        nonempty += count != 0u ? 1u : 0u;
                    }
                    if (nonempty == 1u)
                    {
                        set_acyclic_reach(output);
                    }
                    else
                    {
                        output.acyclic = AcyclicValue::false_value;
                    }
                }
                else if (feedback_usable)
                {
                    const bool acyclic =
                        feedback.acyclic || feedback_marks.at(excluded.local_edge) != 0u;
                    if (acyclic)
                    {
                        set_acyclic_reach(output);
                    }
                    else
                    {
                        output.acyclic = AcyclicValue::false_value;
                    }
                }
                else
                {
                    output = compute_direct(node, excluded.local_edge);
                }
                node_states.at(excluded.neighbor).up = output;
            }

            node_state.outgoing_ready = true;
        }

        void emit_pair(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink,
                       std::uint32_t first_local, std::uint8_t first_sign,
                       std::uint32_t second_local, std::uint8_t second_sign, bool nontrivial)
        {
            if (first_local >= raw_nodes.size() || second_local >= raw_nodes.size())
            {
                throw std::out_of_range("ultrabubble output endpoint is outside block");
            }
            const std::uint64_t first = raw_nodes[first_local];
            const std::uint64_t second = raw_nodes[second_local];
            if (first == second)
                return;
            if (signed_sink != nullptr)
            {
                if (first_local >= topology_nodes.size() || second_local >= topology_nodes.size() ||
                    first_sign > 1u || second_sign > 1u)
                {
                    throw std::out_of_range("signed ultrabubble endpoint is outside block");
                }
                signed_sink->push({topology_nodes[first_local], topology_nodes[second_local], first,
                                   second, first_sign, second_sign, k_ultrabubble_mask,
                                   nontrivial ? k_ultrabubble_mask : 0u});
            }
            sink.push_pair(make_raw_topology_pair(first, second, k_ultrabubble_mask,
                                                  nontrivial ? k_ultrabubble_mask : 0u));
        }

        void profile_side(std::uint32_t local, std::uint8_t sign, std::uint32_t other,
                          std::uint8_t other_sign)
        {
            std::uint64_t &profile = side_profiles.at(local)[sign];
            const std::uint64_t partner = 2u * static_cast<std::uint64_t>(other) + other_sign;
            if (profile == k_no_side)
            {
                profile = partner;
            }
            else if (profile != partner)
            {
                profile = k_conflicting_side;
            }
        }

        void enumerate_trivial(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink)
        {
            side_profiles.assign(raw_nodes.size(), {k_no_side, k_no_side});
            for (const BidirectedEdge &edge : block_edges)
            {
                profile_side(edge.first, edge.first_sign, edge.second, edge.second_sign);
                profile_side(edge.second, edge.second_sign, edge.first, edge.first_sign);
            }
            for (std::uint32_t local = 0; local < raw_nodes.size(); ++local)
            {
                for (std::uint8_t sign = 0; sign < 2u; ++sign)
                {
                    const std::uint64_t partner = side_profiles[local][sign];
                    if (partner >= k_conflicting_side || !side_confined(local, sign))
                    {
                        continue;
                    }
                    const std::uint32_t other = static_cast<std::uint32_t>(partner >> 1u);
                    const std::uint8_t other_sign = static_cast<std::uint8_t>(partner & 1u);
                    if (other >= raw_nodes.size() || !side_confined(other, other_sign) ||
                        side_profiles[other][other_sign] !=
                            2u * static_cast<std::uint64_t>(local) + sign)
                    {
                        continue;
                    }
                    const std::uint64_t this_side = 2u * static_cast<std::uint64_t>(local) + sign;
                    if (this_side >= partner)
                        continue;
                    emit_pair(sink, signed_sink, local, sign, other, other_sign, false);
                }
            }
        }

        void enumerate_whole_block(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink)
        {
            if (raw_nodes.size() <= 2u)
                return;
            const BidirectedGraphView graph{static_cast<std::uint32_t>(raw_nodes.size()),
                                            block_edges.empty() ? nullptr : block_edges.data(),
                                            static_cast<std::uint64_t>(block_edges.size())};
            const BidirectedTwoTipResult analysis =
                analyze_bidirected_two_tip_acyclic(graph, acyclic_workspace);
            if (!analysis.connected || !analysis.acyclic || analysis.tip_count != 2u ||
                !analysis.has_expected_tips)
            {
                return;
            }
            for (std::uint32_t local = 0; local < raw_nodes.size(); ++local)
            {
                if (local != analysis.first_tip && local != analysis.second_tip &&
                    is_extremity(local))
                {
                    return;
                }
            }
            if (!side_confined(analysis.first_tip, analysis.first_tip_sign) ||
                !side_confined(analysis.second_tip, analysis.second_tip_sign))
            {
                return;
            }
            emit_pair(sink, signed_sink, analysis.first_tip, analysis.first_tip_sign,
                      analysis.second_tip, analysis.second_tip_sign, true);
        }

        std::array<std::array<std::uint64_t, 2>, 2>
        state_degrees_in_poles(const BorrowedSpqrSkeleton &skeleton, std::uint32_t local_edge,
                               const ExpansionState &state) const
        {
            const SpqrSkeletonEdgeRecord &edge = skeleton.edge(local_edge);
            std::array<std::array<std::uint64_t, 2>, 2> result{};
            const std::array<std::uint32_t, 2> originals{skeleton.original(0u),
                                                         skeleton.original(1u)};
            for (std::uint32_t pole = 0; pole < 2u; ++pole)
            {
                for (std::uint8_t sign = 0; sign < 2u; ++sign)
                {
                    result[pole][sign] = degree_at(state, originals[pole], sign);
                }
            }
            (void)edge;
            return result;
        }

        void enumerate_p_node(std::uint32_t node, RawTopologySink &sink,
                              SignedRawUltrabubbleSink *signed_sink)
        {
            if (tree->node_type(node) != k_spqr_p_node)
                return;
            const BorrowedSpqrSkeleton skeleton = tree->skeleton(node);
            if (skeleton.node_count() != 2u)
            {
                throw std::runtime_error("P-node candidate skeleton has wrong pole count");
            }
            const std::array<std::uint32_t, 2> poles{skeleton.original(0u), skeleton.original(1u)};

            p_items.clear();
            p_items.reserve(skeleton.edge_count());
            for (std::uint32_t local_edge = 0; local_edge < skeleton.edge_count(); ++local_edge)
            {
                PItem item;
                if (!skeleton.is_virtual(local_edge))
                {
                    const BidirectedEdge edge = real_skeleton_edge(skeleton, local_edge);
                    const std::uint8_t signature = normalized_signature(edge);
                    item.degree[0][signature >> 1u] = 1u;
                    item.degree[1][signature & 1u] = 1u;
                    item.real = true;
                    item.good = true;
                }
                else
                {
                    item.neighbor = skeleton.twin(local_edge).tree_node;
                    const ExpansionState &state = branch_state(node, item.neighbor);
                    item.degree = state_degrees_in_poles(skeleton, local_edge, state);
                    item.good =
                        state.no_inner_extremity && state.acyclic == AcyclicValue::true_value;
                    item.internal = state.has_internal_vertex;
                }
                p_items.push_back(item);
            }

            for (std::uint8_t first_sign = 0; first_sign < 2u; ++first_sign)
            {
                for (std::uint8_t second_sign = 0; second_sign < 2u; ++second_sign)
                {
                    bool valid = true;
                    bool nontrivial = false;
                    std::uint64_t first_sum = 0u;
                    std::uint64_t second_sum = 0u;
                    std::uint32_t selected = 0u;
                    const PItem *singleton = nullptr;
                    for (const PItem &item : p_items)
                    {
                        const bool first_present = item.degree[0][first_sign] != 0u;
                        const bool second_present = item.degree[1][second_sign] != 0u;
                        if (first_present != second_present)
                        {
                            valid = false;
                            break;
                        }
                        if (!first_present)
                            continue;
                        ++selected;
                        singleton = &item;
                        nontrivial |= item.internal;
                        valid &= item.good && item.degree[0][first_sign ^ 1u] == 0u &&
                                 item.degree[1][second_sign ^ 1u] == 0u;
                        ultrabubble_checked_add(first_sum, item.degree[0][first_sign],
                                                "P-node selected first pole");
                        ultrabubble_checked_add(second_sum, item.degree[1][second_sign],
                                                "P-node selected second pole");
                    }
                    if (!valid || selected == 0u)
                        continue;
                    if (first_sum != block_degree[poles[0]][first_sign] ||
                        second_sum != block_degree[poles[1]][second_sign] ||
                        !side_confined(poles[0], first_sign) ||
                        !side_confined(poles[1], second_sign))
                    {
                        continue;
                    }
                    if (selected == 1u)
                    {
                        if (singleton->real)
                            continue;
                        if (singleton->neighbor == bidirected_invalid_node ||
                            tree->node_type(singleton->neighbor) == k_spqr_s_node)
                        {
                            continue;
                        }
                    }
                    emit_pair(sink, signed_sink, poles[0], first_sign, poles[1], second_sign,
                              nontrivial);
                }
            }
        }

        void enumerate_r_expansion(const ExpansionState &state, RawTopologySink &sink,
                                   SignedRawUltrabubbleSink *signed_sink)
        {
            if (!state.initialized || !state.no_inner_extremity ||
                state.acyclic != AcyclicValue::true_value)
            {
                return;
            }
            const std::uint8_t index = reach_index(state.reachability_mask);
            const std::array<std::uint8_t, 2> signs{static_cast<std::uint8_t>(index >> 1u),
                                                    static_cast<std::uint8_t>(index & 1u)};
            for (std::uint32_t pole = 0; pole < 2u; ++pole)
            {
                const std::uint32_t local = state.poles[pole];
                const std::uint8_t sign = signs[pole];
                if (local >= block_degree.size() || state.pole_degree[pole][sign ^ 1u] != 0u ||
                    state.pole_degree[pole][sign] != block_degree[local][sign] ||
                    !side_confined(local, sign))
                {
                    return;
                }
            }
            emit_pair(sink, signed_sink, state.poles[0], signs[0], state.poles[1], signs[1],
                      state.has_internal_vertex);
        }

        void emit_pre_spqr(RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink)
        {
            enumerate_trivial(sink, signed_sink);
            enumerate_whole_block(sink, signed_sink);
        }

        // Called once, when this node's parent side states are ready
        void enumerate_ready_node(std::uint32_t node, RawTopologySink &sink,
                                  SignedRawUltrabubbleSink *signed_sink)
        {
            if (tree == nullptr || plan == nullptr || !node_states.at(node).outgoing_ready)
            {
                throw std::logic_error("ultrabubble node enumerated before reroot state is ready");
            }
            enumerate_p_node(node, sink, signed_sink);

            const auto children = plan->children(node);
            for (const std::uint32_t child : children)
            {
                if (plan->parent(child) != node)
                {
                    throw std::logic_error("ultrabubble child ownership changed during traversal");
                }
                const std::uint8_t child_type = tree->node_type(child);
                const std::uint8_t parent_type = tree->node_type(node);
                if (child_type == k_spqr_r_node && parent_type != k_spqr_p_node)
                {
                    enumerate_r_expansion(node_states.at(child).down, sink, signed_sink);
                }
                if (parent_type == k_spqr_r_node && child_type != k_spqr_p_node)
                {
                    enumerate_r_expansion(node_states.at(child).up, sink, signed_sink);
                }
            }
        }

        std::uint64_t scratch_bytes() const noexcept
        {
            std::uint64_t result = 0u;
            add_scratch(result, vector_capacity_bytes(node_states));
            add_scratch(result, vector_capacity_bytes(topology_nodes));
            add_scratch(result, vector_capacity_bytes(raw_nodes));
            add_scratch(result, vector_capacity_bytes(node_flags));
            add_scratch(result, vector_capacity_bytes(confined_masks));
            add_scratch(result, vector_capacity_bytes(block_edges));
            add_scratch(result, vector_capacity_bytes(block_degree));
            add_scratch(result,
                        scratch_product(static_cast<std::uint64_t>(cut_by_node.bucket_count()),
                                        sizeof(void *)));
            add_scratch(result, scratch_product(static_cast<std::uint64_t>(cut_by_node.size()),
                                                sizeof(decltype(cut_by_node)::value_type) +
                                                    2u * sizeof(void *)));
            add_scratch(result, vector_capacity_bytes(cut_side_block_counts));
            add_scratch(result, vector_capacity_bytes(local_degree));
            add_scratch(result, vector_capacity_bytes(local_extremity));
            add_scratch(result, vector_capacity_bytes(effective_edges));
            add_scratch(result, vector_capacity_bytes(branches));
            add_scratch(result, vector_capacity_bytes(p_items));
            add_scratch(result, vector_capacity_bytes(feedback_marks));
            add_scratch(result, vector_capacity_bytes(side_profiles));
            add_scratch(result, acyclic_workspace.scratch_bytes());
            add_scratch(result, feedback_workspace.scratch_bytes());
            add_scratch(result,
                        scratch_product(static_cast<std::uint64_t>(solo_traversal.capacity()),
                                        sizeof(SoloRunnerState)));
            return result;
        }
    };

    UltrabubbleBlockWorkspace::UltrabubbleBlockWorkspace() : impl_(std::make_unique<Impl>()) {}

    UltrabubbleBlockWorkspace::~UltrabubbleBlockWorkspace() = default;

    UltrabubbleBlockWorkspace::UltrabubbleBlockWorkspace(UltrabubbleBlockWorkspace &&) noexcept =
        default;

    UltrabubbleBlockWorkspace &
    UltrabubbleBlockWorkspace::operator=(UltrabubbleBlockWorkspace &&) noexcept = default;

    void UltrabubbleBlockWorkspace::clear() noexcept
    {
        if (impl_)
            impl_->clear();
    }

    std::uint64_t UltrabubbleBlockWorkspace::scratch_bytes() const noexcept
    {
        return impl_ ? impl_->scratch_bytes() : 0u;
    }

    UltrabubblePolicy::UltrabubblePolicy(const MappedTopologyView &topology,
                                         const TopologyBlockRecord &block,
                                         UltrabubbleBlockWorkspace &workspace,
                                         SignedRawUltrabubbleSink *signed_sink) noexcept
        : topology_(&topology), block_(block), workspace_(&workspace), signed_sink_(signed_sink)
    {
    }

    void UltrabubblePolicy::prepare_block(const BorrowedSpqrTree &tree,
                                          const SpqrTraversalPlan &plan)
    {
        if (topology_ == nullptr || workspace_ == nullptr || workspace_->impl_ == nullptr)
        {
            throw std::logic_error("ultrabubble policy is not bound");
        }
        workspace_->impl_->prepare(*topology_, block_, tree, plan);
        tree_ = &tree;
        plan_ = &plan;
        prepared_ = true;
        pre_spqr_emitted_ = false;
        traversal_complete_ = false;
        finished_ = false;
    }

    void UltrabubblePolicy::postorder(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                                      std::uint32_t node, RawTopologySink &)
    {
        if (!prepared_ || tree_ != &tree || plan_ != &plan)
        {
            throw std::logic_error("ultrabubble postorder binding changed");
        }
        workspace_->impl_->postorder(node);
    }

    void UltrabubblePolicy::begin_reroot(const BorrowedSpqrTree &tree,
                                         const SpqrTraversalPlan &plan, std::uint32_t root,
                                         RawTopologySink &sink)
    {
        if (!prepared_ || tree_ != &tree || plan_ != &plan || root != plan.root() ||
            pre_spqr_emitted_)
        {
            throw std::logic_error("ultrabubble reroot binding changed");
        }
        workspace_->impl_->emit_pre_spqr(sink, signed_sink_);
        pre_spqr_emitted_ = true;
        workspace_->impl_->prepare_outgoing(root);
        workspace_->impl_->enumerate_ready_node(root, sink, signed_sink_);
        if (plan.tree_arc_count() == 0u)
        {
            traversal_complete_ = true;
            finish(sink);
        }
    }

    void UltrabubblePolicy::reroot(const BorrowedSpqrTree &tree, const SpqrTraversalPlan &plan,
                                   std::uint32_t parent, std::uint32_t child, RawTopologySink &sink)
    {
        if (!prepared_ || !pre_spqr_emitted_ || tree_ != &tree || plan_ != &plan ||
            plan.parent(child) != parent ||
            !workspace_->impl_->node_states.at(parent).outgoing_ready)
        {
            throw std::logic_error("ultrabubble preorder binding/order changed");
        }
        workspace_->impl_->prepare_outgoing(child);
        workspace_->impl_->enumerate_ready_node(child, sink, signed_sink_);
        const auto preorder = plan.preorder();
        if (!preorder.empty() && child == preorder.at(preorder.size() - 1u))
        {
            traversal_complete_ = true;
            finish(sink);
        }
    }

    void UltrabubblePolicy::finish(RawTopologySink &sink)
    {
        if (finished_)
            return;
        if (!prepared_ || !traversal_complete_)
        {
            throw std::logic_error("ultrabubble finish precedes the shared traversal");
        }
        (void)sink;
        finished_ = true;
    }

    SpqrTopologyCertificate
    run_spqr_ultrabubble_kernel(const spqr_partition_index::spqr_view::BorrowedSpqrTree &tree,
                                const topov::MappedTopologyView &topology,
                                const topov::TopologyBlockRecord &block,
                                const SpqrTraversalPlan &plan, UltrabubbleBlockWorkspace &workspace,
                                RawTopologySink &sink, SignedRawUltrabubbleSink *signed_sink)
    {
        if (workspace.impl_ == nullptr)
        {
            throw std::logic_error("ultrabubble workspace was moved from");
        }
        UltrabubblePolicy policy(topology, block, workspace, signed_sink);
        policy.prepare_block(tree, plan);
        return run_spqr_reroot(tree, plan, workspace.impl_->solo_traversal, sink, policy);
    }

    SpqrTopologyCertificate
    run_non_tree_ultrabubble_kernel(const topov::MappedTopologyView &topology,
                                    const topov::TopologyBlockRecord &block,
                                    UltrabubbleBlockWorkspace &workspace, RawTopologySink &sink,
                                    SignedRawUltrabubbleSink *signed_sink)
    {
        if (workspace.impl_ == nullptr)
        {
            throw std::logic_error("ultrabubble workspace was moved from");
        }
        workspace.impl_->prepare_non_tree(topology, block);

        CountingRawTopologySink counted_sink(sink);
        workspace.impl_->emit_pre_spqr(counted_sink, signed_sink);

        SpqrTopologyCertificate certificate;
        certificate.pair_factors = counted_sink.pair_factors();
        certificate.clique_factors = counted_sink.clique_factors();
        certificate.clique_endpoints = counted_sink.clique_endpoints();
        certificate.clique_exceptions = counted_sink.clique_exceptions();
        return certificate;
    }

    // Finds feedback arcs in a directed graph, so that cycles can be broken.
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

        std::size_t checked_size(std::uint64_t value, const char *detail)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                invalid(detail);
            }
            return static_cast<std::size_t>(value);
        }

    }

    struct DirectedFeedbackArcAccess
    {
        static void validate(const DirectedCsrView &graph, DirectedFeedbackArcWorkspace &workspace)
        {
            const std::uint64_t n = graph.node_count;
            const std::uint64_t m = graph.edge_count;
            if (m > std::numeric_limits<std::uint32_t>::max())
            {
                invalid("edge count exceeds dense u32 ids");
            }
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
                const std::uint32_t id = graph.edge_ids[edge];
                if (id >= m)
                    invalid("edge id outside dense range");
                if (workspace.edge_id_seen_[id] != 0)
                {
                    invalid("duplicate edge id");
                }
                workspace.edge_id_seen_[id] = 1;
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

            workspace.reverse_offsets_.assign(static_cast<std::size_t>(n) + 1u, 0);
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
            workspace.scc_offsets_.assign(static_cast<std::size_t>(scc_nodes) + 1u, 0);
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
            std::uint32_t clock = 0;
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
            std::uint32_t single_back_id = invalid_node;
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
                workspace.feedback_mark_[single_back_id] = 1;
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
                    std::uint32_t next_count = 0;
                    std::uint32_t only_edge_id = invalid_node;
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
                        workspace.feedback_mark_[only_edge_id] = 1;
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
        for (std::uint32_t edge = 0; edge < graph.edge_count; ++edge)
        {
            if (workspace.feedback_mark_[edge] != 0)
            {
                workspace.feedback_edge_ids_.push_back(edge);
            }
        }
        return DirectedFeedbackArcAccess::result(false, workspace);
    }

    // Finds feedback edges in a bidirected graph, so that cycles can be broken.
    namespace
    {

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
        if (graph.edge_count >
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))
        {
            throw std::overflow_error("tipless bidirected graph has too many dense edge ids");
        }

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

        const std::size_t nodes = static_cast<std::size_t>(graph.node_count);
        const std::size_t edges = static_cast<std::size_t>(graph.edge_count);
        workspace.offsets_.assign(nodes + 1u, 0u);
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
        for (std::uint32_t edge = 0; edge < static_cast<std::uint32_t>(graph.edge_count); ++edge)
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
            static_cast<std::size_t>(feedback.feedback_edge_count));
        for (std::uint64_t index = 0; index < feedback.feedback_edge_count; ++index)
        {
            const std::uint32_t dense = feedback.feedback_edge_ids[static_cast<std::size_t>(index)];
            workspace.feedback_edge_ids_.push_back(graph.edge_at(dense).edge_id);
        }
        return {false, false,
                workspace.feedback_edge_ids_.empty() ? nullptr
                                                     : workspace.feedback_edge_ids_.data(),
                static_cast<std::uint64_t>(workspace.feedback_edge_ids_.size())};
    }

    // Checks if a bidirected graph with two tips (dead ends) has no cycle, and finds where it fails.
    namespace
    {

        std::size_t tip_checked_size(std::uint64_t value, const char *what)
        {
            if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()))
            {
                throw std::overflow_error(std::string("bidirected graph ") + what +
                                          " is too large");
            }
            return static_cast<std::size_t>(value);
        }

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
            (void)tip_checked_size(graph.edge_count, "edge column");
            (void)tip_checked_size(graph.edge_count * 2u, "incidence column");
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
        const std::size_t nodes = static_cast<std::size_t>(graph.node_count);
        const std::size_t edges = tip_checked_size(graph.edge_count, "edge column");

        workspace.offsets_.assign(nodes + 1u, 0u);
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
            tip_checked_size(graph.edge_count * 2u, "incidence column"));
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

        const std::size_t nodes = static_cast<std::size_t>(graph.node_count);
        const std::size_t edges = tip_checked_size(graph.edge_count, "edge column");
        workspace.offsets_.assign(nodes + 1u, 0u);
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

    // Builds the walk order of an SPQR tree read in place from the index, and checks it fits the tree.
    namespace
    {

        using spqr_partition_index::spqr_view::BorrowedSpqrTree;
        [[noreturn]] void reroot_fail(const char *detail)
        {
            throw std::runtime_error(std::string("invalid SPQR traversal plan: ") + detail);
        }

        struct TraversalFrame
        {
            std::uint32_t node = spqr_partition_index::spqr_view::invalid_id;
            std::uint32_t next_child = 0;
        };

    }

    bool SpqrTraversalPlan::valid() const noexcept
    {
        if (!borrowed_parents_.empty())
        {
            const auto n = borrowed_parents_.size();
            return block_ != spqr_partition_index::spqr_view::invalid_id && root_ < n &&
                   n <= std::numeric_limits<std::uint32_t>::max() &&
                   borrowed_child_offsets_.size() == n + 1u &&
                   borrowed_children_.size() + 1u == n && borrowed_preorder_.size() == n &&
                   borrowed_postorder_.size() == n &&
                   borrowed_parents_.data()[root_] == spqr_partition_index::spqr_view::invalid_id &&
                   borrowed_child_offsets_.data()[0] == 0u &&
                   borrowed_child_offsets_.data()[n] == n - 1u &&
                   borrowed_preorder_.data()[0] == root_ &&
                   borrowed_postorder_.data()[n - 1u] == root_;
        }
        const std::size_t node_count = parents_.size();
        return block_ != spqr_partition_index::spqr_view::invalid_id && node_count != 0 &&
               node_count <= std::numeric_limits<std::uint32_t>::max() && root_ < node_count &&
               parent_binding_address_ != 0 && child_offsets_binding_address_ != 0 &&
               child_offsets_.size() == node_count + 1u && children_.size() + 1u == node_count &&
               preorder_.size() == node_count && postorder_.size() == node_count &&
               parents_[root_] == spqr_partition_index::spqr_view::invalid_id &&
               child_offsets_.front() == 0u && child_offsets_.back() == children_.size() &&
               preorder_.front() == root_ && postorder_.back() == root_;
    }

    std::uint32_t SpqrTraversalPlan::parent(std::uint32_t tree_node) const
    {
        if (!valid() || tree_node >= tree_node_count())
        {
            reroot_fail("parent node index");
        }
        if (!borrowed_parents_.empty())
            return borrowed_parents_.at(tree_node);
        return parents_[tree_node];
    }

    SpqrTraversalPlan::NodeSpan SpqrTraversalPlan::children(std::uint32_t tree_node) const
    {
        if (!valid() || tree_node >= tree_node_count())
        {
            reroot_fail("child node index");
        }
        if (!borrowed_parents_.empty())
        {
            const auto begin = borrowed_child_offsets_.at(tree_node);
            const auto end = borrowed_child_offsets_.at(static_cast<std::uint64_t>(tree_node) + 1u);
            if (begin > end || end > borrowed_children_.size())
                reroot_fail("mapped child range");
            return borrowed_children_.subspan(begin, end);
        }
        const std::uint32_t begin = child_offsets_[tree_node];
        const std::uint32_t end = child_offsets_[static_cast<std::size_t>(tree_node) + 1u];
        if (begin > end || end > children_.size())
        {
            reroot_fail("child range");
        }
        const std::uint32_t *data = children_.empty() ? nullptr : children_.data() + begin;
        return {data, static_cast<std::uint64_t>(end - begin)};
    }

    SpqrTraversalPlan::NodeSpan SpqrTraversalPlan::preorder() const noexcept
    {
        if (!borrowed_parents_.empty())
            return borrowed_preorder_;
        return {preorder_.empty() ? nullptr : preorder_.data(),
                static_cast<std::uint64_t>(preorder_.size())};
    }

    SpqrTraversalPlan::NodeSpan SpqrTraversalPlan::postorder() const noexcept
    {
        if (!borrowed_parents_.empty())
            return borrowed_postorder_;
        return {postorder_.empty() ? nullptr : postorder_.data(),
                static_cast<std::uint64_t>(postorder_.size())};
    }

    bool SpqrTraversalPlan::bound_to(const BorrowedSpqrTree &tree) const
    {
        if (!tree.valid())
            return false;
        const auto parents = tree.node_parents();
        const auto child_offsets = tree.child_offsets();
        return bound_to({tree.block(), tree.root(), tree.tree_node_count(), parents.data(),
                         child_offsets.data(), static_cast<std::uint32_t>(child_offsets.size()),
                         nullptr, 0u});
    }

    bool SpqrTraversalPlan::bound_to(const SpqrTraversalColumns &columns) const
    {
        return valid() && block_ == columns.block && root_ == columns.root &&
               tree_node_count() == columns.node_count && columns.parents != nullptr &&
               columns.child_offsets != nullptr &&
               columns.child_offsets_len == columns.node_count + 1u &&
               reinterpret_cast<std::uintptr_t>(columns.parents) == parent_binding_address_ &&
               reinterpret_cast<std::uintptr_t>(columns.child_offsets) ==
                   child_offsets_binding_address_;
    }

    SpqrTraversalPlan build_spqr_traversal_plan(const SpqrTraversalColumns &columns)
    {
        const std::uint32_t node_count = columns.node_count;
        const std::uint32_t root = columns.root;
        if (node_count == 0 || root == spqr_partition_index::spqr_view::invalid_id ||
            root >= node_count || columns.block == spqr_partition_index::spqr_view::invalid_id ||
            columns.parents == nullptr || columns.child_offsets == nullptr ||
            columns.child_offsets_len != node_count + 1u ||
            columns.children_len != node_count - 1u ||
            (columns.children_len != 0u && columns.children == nullptr))
        {
            reroot_fail("tree identity");
        }

        SpqrTraversalPlan plan;
        plan.block_ = columns.block;
        plan.root_ = root;
        plan.parents_.resize(node_count);
        plan.child_offsets_.resize(static_cast<std::size_t>(node_count) + 1u);
        plan.children_.reserve(static_cast<std::size_t>(node_count) - 1u);

        plan.parent_binding_address_ = reinterpret_cast<std::uintptr_t>(columns.parents);
        plan.child_offsets_binding_address_ =
            reinterpret_cast<std::uintptr_t>(columns.child_offsets);

        for (std::uint32_t node = 0; node < node_count; ++node)
        {
            const std::uint32_t parent = columns.parents[node];
            if (node == root)
            {
                if (parent != spqr_partition_index::spqr_view::invalid_id)
                    reroot_fail("root parent");
            }
            else if (parent == spqr_partition_index::spqr_view::invalid_id ||
                     parent >= node_count || parent == node)
            {
                reroot_fail("non-root parent");
            }
            plan.parents_[node] = parent;

            if (plan.children_.size() > std::numeric_limits<std::uint32_t>::max())
            {
                reroot_fail("child offset overflow");
            }
            plan.child_offsets_[node] = static_cast<std::uint32_t>(plan.children_.size());

            const std::uint32_t child_begin = columns.child_offsets[node];
            const std::uint32_t child_end = columns.child_offsets[node + 1u];
            if (child_begin > child_end || child_end > columns.children_len)
            {
                reroot_fail("source child range");
            }
            const std::uint64_t room =
                static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) -
                plan.children_.size();
            if (child_end - child_begin > room)
                reroot_fail("child count overflow");
            for (std::uint32_t offset = child_begin; offset < child_end; ++offset)
            {
                const std::uint32_t child = columns.children[offset];
                if (child == spqr_partition_index::spqr_view::invalid_id || child >= node_count ||
                    child == node)
                {
                    reroot_fail("child node");
                }
                plan.children_.push_back(child);
            }
        }
        plan.child_offsets_[node_count] = static_cast<std::uint32_t>(plan.children_.size());

        const std::size_t expected_arcs = static_cast<std::size_t>(node_count) - 1u;
        if (plan.children_.size() != expected_arcs)
        {
            reroot_fail("tree arc count");
        }

        plan.preorder_.reserve(node_count);
        plan.postorder_.reserve(node_count);
        std::vector<std::uint8_t> state(node_count, 0u);
        std::vector<TraversalFrame> stack;
        stack.reserve(node_count);

        state[root] = 1u;
        plan.preorder_.push_back(root);
        stack.push_back({root, plan.child_offsets_[root]});

        while (!stack.empty())
        {
            TraversalFrame &frame = stack.back();
            const std::uint32_t child_end =
                plan.child_offsets_[static_cast<std::size_t>(frame.node) + 1u];
            if (frame.next_child != child_end)
            {
                const std::uint32_t child = plan.children_[frame.next_child++];
                if (plan.parents_[child] != frame.node)
                {
                    reroot_fail("parent-child mismatch");
                }
                if (state[child] != 0u)
                {
                    reroot_fail("cycle or duplicate child");
                }
                state[child] = 1u;
                plan.preorder_.push_back(child);
                stack.push_back({child, plan.child_offsets_[child]});
                continue;
            }

            state[frame.node] = 2u;
            plan.postorder_.push_back(frame.node);
            stack.pop_back();
        }

        if (plan.preorder_.size() != node_count || plan.postorder_.size() != node_count)
        {
            reroot_fail("disconnected tree");
        }
        if (!plan.valid())
            reroot_fail("internal construction");
        return plan;
    }

    SpqrTraversalPlan build_spqr_traversal_plan(const BorrowedSpqrTree &tree)
    {
        if (!tree.valid())
            reroot_fail("requires a bound non-empty tree");
        const auto parents = tree.node_parents();
        const auto child_offsets = tree.child_offsets();
        const auto children = tree.children_flat();
        const auto pre = tree.traversal_preorder();
        const auto post = tree.traversal_postorder();
        if (!pre.empty() || !post.empty())
        {
            SpqrTraversalPlan plan;
            plan.block_ = tree.block();
            plan.root_ = tree.root();
            plan.parent_binding_address_ = reinterpret_cast<std::uintptr_t>(parents.data());
            plan.child_offsets_binding_address_ =
                reinterpret_cast<std::uintptr_t>(child_offsets.data());
            plan.borrowed_parents_ = parents;
            plan.borrowed_child_offsets_ = child_offsets;
            plan.borrowed_children_ = children;
            plan.borrowed_preorder_ = pre;
            plan.borrowed_postorder_ = post;
            if (!plan.valid())
                reroot_fail("persisted navigation columns");
            return plan;
        }
        return build_spqr_traversal_plan(
            {tree.block(), tree.root(), tree.tree_node_count(), parents.data(),
             child_offsets.data(), static_cast<std::uint32_t>(child_offsets.size()),
             children.data(), static_cast<std::uint32_t>(children.size())});
    }

    void require_spqr_traversal_plan_binding(const BorrowedSpqrTree &tree,
                                             const SpqrTraversalPlan &plan)
    {
        if (!plan.bound_to(tree))
            reroot_fail("tree binding");
    }

    void require_spqr_traversal_plan_binding(const SpqrTraversalColumns &columns,
                                             const SpqrTraversalPlan &plan)
    {
        if (!plan.bound_to(columns))
            reroot_fail("tree binding");
    }

}
