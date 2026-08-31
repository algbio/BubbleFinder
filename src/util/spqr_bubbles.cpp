// Finds snarls, superbubbles and ultrabubbles with the SPQR tree of each block, and the cycle checks this needs.
// Haplobubbles are not searched here. They are bubble pairs found here, sorted later with the haplotype paths.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/spqr_bubbles.hpp"
#include "util/haplobubble.hpp"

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
            workspace.feedback_edge_ids_.push_back(graph.edges[dense].edge_id);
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
            if (graph.edge_count != 0 && graph.edges == nullptr)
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
                const BidirectedEdge &edge = graph.edges[static_cast<std::size_t>(index)];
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
            const BidirectedEdge &edge = graph.edges[index];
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
            const BidirectedEdge &edge = graph.edges[static_cast<std::size_t>(index)];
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
                    const BidirectedEdge &edge = graph.edges[static_cast<std::size_t>(edge_index)];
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
                const BidirectedEdge &edge = graph.edges[index];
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

}
