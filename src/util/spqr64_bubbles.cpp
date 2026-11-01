// Finds snarls, superbubbles and ultrabubbles in very big blocks whose ids need 64 bits, with the cycle checks this
// needs. Same search as spqr_bubbles.cpp, kept apart so that normal blocks keep their smaller 32 bit ids.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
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

#include "util/spqr64_index_reader.hpp"
#include "util/spqr64_bubbles.hpp"
#include "util/spqr_partition_views.hpp"
#include "util/haplobubble.hpp"
#include "spqr_tree.h"
#include "sp_compress.h"
#include "nested_tree.hpp"
#include "util/safe_files.hpp"
#include "util/spqr_bubbles.hpp"
#include "util/nested_tree.hpp"

// Runs the snarl algorithm on SPQR trees for big graphs, using many threads.
namespace haplobubble::spqr_topology::query64
{
    namespace
    {

        namespace spqrv = spqr_partition_index::spqr_view;
        namespace qspqrv = spqr_partition_index::query64;
        namespace topov = spqr_partition_index::topology_view;

        constexpr std::uint32_t invalid32 = std::numeric_limits<std::uint32_t>::max();
        constexpr std::uint8_t node_type_s = 0u;
        constexpr std::uint8_t node_type_p = 1u;
        constexpr std::uint8_t node_type_r = 2u;

        constexpr std::uint8_t snarl_mask() noexcept
        {
            return static_cast<std::uint8_t>(haplobubble::TopologySnarl);
        }

        using ProfileClock = std::chrono::steady_clock;

        bool profile_snarl_reroot_for(std::uint64_t block) noexcept
        {
            return false;
        }

        double profile_elapsed_seconds(ProfileClock::time_point begin) noexcept
        {
            return std::chrono::duration<double>(ProfileClock::now() - begin).count();
        }

        void trace_snarl_reroot(std::uint64_t block, const char *phase, std::uint64_t call,
                                std::uint32_t parent, std::uint32_t child, double seconds)
        {
            if (!profile_snarl_reroot_for(block))
                return;
            std::cerr << "[snarl-reroot-profile] block=" << block << " phase=" << phase
                      << " call=" << call << " parent=" << parent << " child=" << child
                      << " seconds=" << seconds << '\n';
        }

        enum class Sign : std::uint8_t
        {
            plus = 0u,
            minus = 1u,
            none = 2u,
        };

        struct OrientedEndpoint
        {
            std::uint32_t node = invalid32; // node index local to this section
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
            std::array<std::uint32_t, 2> pole{{invalid32, invalid32}}; // ids local to the block
            std::array<Counts, 2> counts{};

            bool valid() const noexcept { return pole[0] != invalid32 && pole[1] != invalid32; }
        };

        struct SnarlNodeState
        {
            BoundaryState down{};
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
        struct Shared
        {
            const qspqrv::KernelTreeReader *tree = nullptr;
            const topov::QueryMappedTopologyView64 *topology = nullptr;
            const SpqrTraversalPlan *plan = nullptr;
            topov::TopologyBlockRecord block{};

            topov::MappedColumn<topov::TopologyNodeRecord> nodes{};
            topov::QueryTopologyEdgeColumn edges{};
            topov::MappedTopologyCsrOffsetColumn csr_offsets{};
            topov::QueryTopologyArcColumn csr_arcs{};
            topov::MappedColumn<std::uint32_t> block_nodes{};
            topov::MappedColumn<std::uint8_t> degree_codes{};
            topov::MappedColumn<std::uint8_t> input_orientations{};
            topov::MappedColumn<topov::TopologyEndpointRecord> input_endpoints{};
            // Shared by all worker threads. Its id stops it from being reused for different topology data
            std::unordered_map<std::uint32_t, topov::TopologyNodeRecord> loop_records;
            std::uint64_t loop_records_binding_id = 0u;

            std::vector<SnarlNodeState> states;
            // Index into states. A triangle S leaf (three edges) under a P node is packed into the slot bits instead
            std::vector<std::uint32_t> state_slots;
            std::vector<BoundaryState> legacy_up;
            topov::MappedExactBlockDegrees exact_degrees{};
            // A tree built in memory has no stored degrees, so count them per block during the input check
            std::vector<Counts> live_degrees;
            bool has_self_loops = false;
            bool derive_outside = false;
            bool verify_outside = false;
            std::vector<std::pair<std::uint32_t, std::uint32_t>> s_memberships;
            std::vector<std::uint32_t> virtual_edge_to_parent;
            std::vector<std::uint32_t> virtual_edge_from_parent;
        };
        std::shared_ptr<Shared> shared;
        Impl() : shared(std::make_shared<Shared>()) {}
        explicit Impl(std::shared_ptr<Shared> backing) : shared(std::move(backing))
        {
            if (shared->tree)
                bind_reader(*shared->tree);
        }
        qspqrv::KernelTreeReader reader_view;
        const qspqrv::KernelTreeReader *tree = nullptr;
        void bind_reader(const qspqrv::KernelTreeReader &source)
        {
            reader_view = source.private_reader();
            tree = source.compact_backed() ? &reader_view : &source;
        }
        decltype(Shared::topology) &topology = shared->topology;
        decltype(Shared::plan) &plan = shared->plan;
        decltype(Shared::block) &block = shared->block;
        decltype(Shared::nodes) &nodes = shared->nodes;
        decltype(Shared::edges) &edges = shared->edges;
        decltype(Shared::csr_offsets) &csr_offsets = shared->csr_offsets;
        decltype(Shared::csr_arcs) &csr_arcs = shared->csr_arcs;
        decltype(Shared::block_nodes) &block_nodes = shared->block_nodes;
        decltype(Shared::degree_codes) &degree_codes = shared->degree_codes;
        decltype(Shared::input_orientations) &input_orientations = shared->input_orientations;
        decltype(Shared::input_endpoints) &input_endpoints = shared->input_endpoints;
        decltype(Shared::states) &states = shared->states;
        decltype(Shared::state_slots) &state_slots = shared->state_slots;
        decltype(Shared::legacy_up) &legacy_up = shared->legacy_up;
        decltype(Shared::exact_degrees) &exact_degrees = shared->exact_degrees;
        decltype(Shared::live_degrees) &live_degrees = shared->live_degrees;
        decltype(Shared::has_self_loops) &has_self_loops = shared->has_self_loops;
        decltype(Shared::derive_outside) &derive_outside = shared->derive_outside;
        decltype(Shared::verify_outside) &verify_outside = shared->verify_outside;
        decltype(Shared::s_memberships) &s_memberships = shared->s_memberships;
        decltype(Shared::virtual_edge_to_parent) &virtual_edge_to_parent =
            shared->virtual_edge_to_parent;
        decltype(Shared::virtual_edge_from_parent) &virtual_edge_from_parent =
            shared->virtual_edge_from_parent;
        std::vector<std::uint32_t> p_pending_s_neighbors;
        std::vector<std::uint8_t> p_status;
        std::vector<Counts> local_counts;
        std::unordered_map<std::uint64_t, std::uint32_t> unique_neighbors;
        // Only a big block run by one worker uses this flat array. Others use small maps
        std::vector<std::uint32_t> dense_unique_neighbors;

        std::vector<std::uint32_t> s_cycle_nodes;
        std::vector<std::uint32_t> s_cycle_edges;
        std::vector<SCutSides> s_cuts;
        std::vector<OrientedEndpoint> cut_oriented;
        std::vector<SignedRawSnarlSide> signed_clique_occurrence;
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
        bool known_p_enabled = false;
        SignedRawSnarlSink *signed_sink = nullptr;
        bool legacy_signed_loop_triviality = false;
        bool local_s3_enabled = false;
        bool profile_local_s3 = false;
        std::uint64_t local_s3_nodes = 0u;
        std::uint32_t known_p_owner = invalid32;
        std::uint64_t known_p_lo = 0, known_p_hi = 0;
        std::vector<std::uint8_t> known_p_signatures;
        // Each worker caches only the last P node, not a big array
        std::uint32_t cached_p_owner = invalid32;
        std::uint8_t cached_p_signatures = 0u;
        std::uint32_t cached_p_projection_owner = invalid32;
        std::uint64_t cached_p_projection_lo = 0u, cached_p_projection_hi = 0u;
        static constexpr std::uint32_t packed_leaf = std::uint32_t{1} << 31u;
        static constexpr std::uint32_t packed_down_ready = 4u;
        static constexpr std::uint32_t packed_cuts_ready = 8u;
        static constexpr std::uint32_t packed_foreign_cut = 16u;
        // P nodes have no S cuts, so reuse that 12 byte slot for the signature counts
        static constexpr std::uint8_t p_signature_ready = 254u;
        static constexpr std::uint8_t p_signature_rejected = 255u;
        mutable std::uint32_t cached_boundary_parent = invalid32;
        mutable std::array<std::uint32_t, 2> cached_boundary_poles{};

        std::uint32_t state_slot(std::uint32_t node) const
        {
            return state_slots.empty() ? node : state_slots[node];
        }

        std::array<std::uint32_t, 2> parent_poles(std::uint32_t node) const
        {
            const auto parent = plan->parent(node);
            if (parent != cached_boundary_parent)
            {
                cached_boundary_poles = tree->parallel_poles(parent);
                if (cached_boundary_poles[1] < cached_boundary_poles[0])
                    std::swap(cached_boundary_poles[0], cached_boundary_poles[1]);
                cached_boundary_parent = parent;
            }
            return cached_boundary_poles;
        }

        BoundaryState down_state(std::uint32_t node) const
        {
            const auto slot = state_slot(node);
            if (state_slots.empty() || !(slot & packed_leaf))
                return states[slot].down;
            if (!(slot & packed_down_ready))
                throw std::runtime_error("packed snarl down state not ready");
            BoundaryState result;
            result.pole = parent_poles(node);
            for (unsigned i = 0; i < 2u; ++i)
                add(result.counts[i], (slot & (1u << i)) ? Sign::minus : Sign::plus);
            return result;
        }

        void store_down(std::uint32_t node, const BoundaryState &value)
        {
            const auto slot = state_slot(node);
            if (state_slots.empty() || !(slot & packed_leaf))
            {
                states[slot].down = value;
                return;
            }
            const auto poles = parent_poles(node);
            std::uint32_t bits = packed_down_ready;
            for (unsigned i = 0; i < 2u; ++i)
            {
                const auto *counts = counts_at(value, poles[i]);
                if (!counts || !((counts->plus == 1u && counts->minus == 0u) ||
                                 (counts->plus == 0u && counts->minus == 1u)))
                    throw std::runtime_error("packed snarl leaf incidence mismatch");
                if (counts->minus)
                    bits |= 1u << i;
            }
            state_slots[node] = (slot & ~7u) | bits;
        }

        void store_s_cuts(std::uint32_t node, const SnarlNodeState &value)
        {
            const auto slot = state_slot(node);
            if (state_slots.empty() || !(slot & packed_leaf))
            {
                states[slot].s_cuts = value.s_cuts;
                states[slot].s_cut_count = value.s_cut_count;
                return;
            }
            const auto poles = parent_poles(node);
            const auto a = topology_node(poles[0]), b = topology_node(poles[1]);
            std::uint32_t bits = packed_cuts_ready;
            for (unsigned i = 0; i < value.s_cut_count; ++i)
                if (value.s_cuts[i] != a && value.s_cuts[i] != b)
                    bits |= packed_foreign_cut;
            state_slots[node] = (slot & ~(packed_cuts_ready | packed_foreign_cut)) | bits;
        }

        bool foreign_cut(std::uint32_t node, std::uint32_t a, std::uint32_t b) const
        {
            const auto slot = state_slot(node);
            if (!state_slots.empty() && (slot & packed_leaf))
            {
                if (!(slot & packed_cuts_ready))
                    throw std::runtime_error("packed snarl cut summary not ready");
                return (slot & packed_foreign_cut) != 0u;
            }
            const auto &value = states[slot];
            for (unsigned i = 0; i < value.s_cut_count; ++i)
                if (value.s_cuts[i] != a && value.s_cuts[i] != b)
                    return true;
            return false;
        }

        std::uint64_t scratch_bytes() const noexcept
        {
            std::uint64_t total = 0u;
            const auto include = [&](std::uint64_t bytes)
            { total = saturating_add_bytes(total, bytes); };
            include(saturating_size_bytes(states.capacity(), sizeof(SnarlNodeState)));
            include(saturating_vector_capacity_bytes(state_slots));
            include(saturating_vector_capacity_bytes(legacy_up));
            include(saturating_vector_capacity_bytes(live_degrees));
            include(saturating_vector_capacity_bytes(dense_unique_neighbors));
            include(saturating_vector_capacity_bytes(p_pending_s_neighbors));
            include(saturating_vector_capacity_bytes(p_status));
            include(saturating_vector_capacity_bytes(s_memberships));
            include(saturating_vector_capacity_bytes(local_counts));
            include(saturating_vector_capacity_bytes(virtual_edge_to_parent));
            include(saturating_vector_capacity_bytes(virtual_edge_from_parent));
            include(saturating_vector_capacity_bytes(s_cycle_nodes));
            include(saturating_vector_capacity_bytes(s_cycle_edges));
            include(saturating_vector_capacity_bytes(s_cuts));
            include(saturating_vector_capacity_bytes(cut_oriented));
            include(saturating_vector_capacity_bytes(clique_endpoints));
            include(saturating_vector_capacity_bytes(signed_clique_occurrence));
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
            const auto &loop_records = shared->loop_records;
            if (!loop_records.empty())
            {
                const auto found = loop_records.find(node);
                if (found != loop_records.end())
                    return found->second;
            }
            return nodes.at(node);
        }

        // Loops on one side of a node are ignored. A node with a loop joining its two sides never bounds a snarl
        // The topology data keeps loops, so loop nodes get placeholder records here

        template <class View> void bind_loop_records(const View &view)
        {
            auto &loop_records = shared->loop_records;
            auto &loop_records_binding_id = shared->loop_records_binding_id;
            const std::uint64_t key = view.binding_id();
            if (key == 0u)
                throw std::runtime_error("unbound snarl topology view");
            if (key == loop_records_binding_id)
                return;
            loop_records.clear();
            // Set the key only after the full scan succeeds, so a failed run leaves no half built cache
            loop_records_binding_id = 0u;
            if ((view.header().flags & topov::has_self_loop_incidences_flag) == 0u)
            {
                loop_records_binding_id = key;
                return;
            }
            std::unordered_map<std::uint32_t, std::uint8_t> kinds;
            for (std::uint64_t i = 0u; i < edges.size; ++i)
            {
                const auto &edge = edges.at(i);
                if (edge.source != edge.target)
                    continue;
                if (edge.source >= nodes.size)
                    throw std::runtime_error("TOPOLOGY self-loop node is out of range");
                kinds[static_cast<std::uint32_t>(edge.source)] |=
                    source_sign(edge.orientation) == target_sign(edge.orientation) ? 1u : 2u;
            }
            for (const auto &entry : kinds)
            {
                const std::uint32_t node = entry.first;
                const bool proper = (entry.second & 2u) != 0u;
                topov::TopologyNodeRecord record = nodes.at(node);
                bool plus = false, minus = false;
                const auto range = csr_range(node);
                for (std::uint64_t at = range.first; at < range.second; ++at)
                {
                    const auto &arc = csr_arcs.at(at);
                    if (arc.neighbor == node)
                        continue;
                    const auto signs = arc_signs(node, arc);
                    if (signs.first == Sign::plus)
                        plus = true;
                    else if (signs.first == Sign::minus)
                        minus = true;
                }
                const bool both = plus && minus;
                if ((record.flags & topov::node_trash_flag) == 0u)
                {
                    if (proper || both)
                        record.flags &= ~topov::node_tip_flag;
                    else
                        record.flags |= topov::node_tip_flag;
                }
                if (proper)
                {
                    const std::uint32_t bad = (record.flags & topov::node_cut_flag) != 0u
                                                  ? bad_class(record)
                                                  : (both ? 1u : 0u);
                    const std::uint32_t next = std::min<std::uint32_t>(2u, bad + 1u);
                    record.flags |= topov::node_cut_flag;
                    // class 1 means the only bad block is the loop's own virtual block
                    record.reserved = topov::node_snarl_ready_valid_mask |
                                      (next << topov::node_snarl_ready_bad_class_shift) |
                                      (next == 1u ? topov::node_snarl_ready_last_bad_mask : 0u);
                }
                loop_records.emplace(node, record);
            }
            loop_records_binding_id = key;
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

        topov::TopologyEndpointRecord input_endpoint(std::uint64_t edge) const
        {
            if (edge >= input_edge_count())
            {
                throw std::out_of_range("snarl block input edge");
            }
            return input_endpoints.at(block.input_edge_begin + edge);
        }

        std::uint8_t input_orientation(std::uint64_t edge) const
        {
            if (edge >= input_edge_count())
            {
                throw std::out_of_range("snarl block input orientation");
            }
            return input_orientations.at(block.input_edge_begin + edge);
        }

        Sign input_sign_at(std::uint64_t edge, std::uint32_t block_local) const
        {
            const auto endpoints = input_endpoint(edge);
            const std::uint8_t orientation = input_orientation(edge);
            if (endpoints.source == block_local)
                return source_sign(orientation);
            if (endpoints.target == block_local)
                return target_sign(orientation);
            return Sign::none;
        }

        Counts input_counts_at(std::uint64_t edge, std::uint32_t block_local) const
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

        BoundaryState derived_outside(std::uint32_t child) const
        {
            const auto inside = down_state(child);
            if (!inside.valid())
                throw std::runtime_error("missing snarl inside boundary");
            BoundaryState result;
            result.pole = inside.pole;
            for (std::size_t pole = 0; pole != 2u; ++pole)
            {
                if (inside.pole[pole] >= block_node_count())
                    throw std::out_of_range("snarl outside boundary pole");
                Counts total;
                if (!live_degrees.empty())
                    total = live_degrees.at(inside.pole[pole]);
                else
                {
                    const auto degree = exact_degrees.at(block.node_begin + inside.pole[pole]);
                    total = {degree[0], degree[1]};
                }
                result.counts[pole] = subtract(total, inside.counts[pole]);
            }
            return result;
        }

        BoundaryState outside_side(std::uint32_t child) const
        {
            return derive_outside ? derived_outside(child) : legacy_up.at(child);
        }

        BoundaryState neighbor_side(std::uint32_t owner, std::uint32_t neighbor) const
        {
            if (owner != plan->root() && plan->parent(owner) == neighbor)
            {
                return outside_side(owner);
            }
            if (plan->parent(neighbor) == owner)
            {
                return down_state(neighbor);
            }
            throw std::runtime_error("SPQR virtual twin is not a traversal neighbor");
        }

        std::uint32_t find_virtual_to(const qspqrv::SkeletonReader &skeleton,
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

        std::uint32_t indexed_virtual_edge_to(std::uint32_t owner, std::uint32_t neighbor) const
        {
            if (owner >= plan->tree_node_count() || neighbor >= plan->tree_node_count())
            {
                throw std::runtime_error("SPQR virtual edge endpoint is out of range");
            }
            std::uint32_t edge = invalid32;
            if (owner != plan->root() && plan->parent(owner) == neighbor)
            {
                edge = tree->has_transient_parent_edges() ? tree->transient_parent_edge(owner)
                                                          : virtual_edge_to_parent.at(owner);
            }
            else if (neighbor != plan->root() && plan->parent(neighbor) == owner)
            {
                edge = tree->has_transient_parent_edges()
                           ? tree->transient_parent_twin_edge(neighbor)
                           : virtual_edge_from_parent.at(neighbor);
            }
            else
            {
                throw std::runtime_error("SPQR virtual edge is not a traversal neighbor");
            }
            if (edge == invalid32)
            {
                throw std::runtime_error("missing indexed SPQR virtual edge");
            }
            if (tree->has_transient_parent_edges() &&
                tree->skeleton(owner).virtual_twin(edge).tree_node != neighbor)
            {
                throw std::runtime_error("persisted snarl parent edge disagrees with tree");
            }
            return edge;
        }

        void build_virtual_edge_lookup()
        {
            // Trees from newer files or built in memory already have these. Others rebuild them here
            if (tree->has_transient_parent_edges())
            {
                virtual_edge_to_parent.clear();
                virtual_edge_from_parent.clear();
                return;
            }
            const std::uint32_t count = plan->tree_node_count();
            virtual_edge_to_parent.assign(count, invalid32);
            virtual_edge_from_parent.assign(count, invalid32);
            for (std::uint32_t node = 0; node != count; ++node)
            {
                const auto skeleton = tree->skeleton(node);
                for (std::uint32_t edge = 0; edge != skeleton.edge_count(); ++edge)
                {
                    if (!skeleton.is_virtual(edge))
                        continue;
                    const auto twin = skeleton.virtual_twin(edge);
                    const std::uint32_t neighbor = twin.tree_node;
                    if (neighbor >= count || neighbor == node)
                    {
                        throw std::runtime_error("invalid SPQR virtual twin node");
                    }
                    if (node != plan->root() && plan->parent(node) == neighbor)
                    {
                        std::uint32_t &slot = virtual_edge_to_parent[node];
                        if (slot != invalid32)
                        {
                            throw std::runtime_error("duplicate SPQR virtual edge to parent");
                        }
                        slot = edge;
                    }
                    else if (neighbor != plan->root() && plan->parent(neighbor) == node)
                    {
                        std::uint32_t &slot = virtual_edge_from_parent[neighbor];
                        if (slot != invalid32)
                        {
                            throw std::runtime_error("duplicate SPQR virtual edge from parent");
                        }
                        slot = edge;
                    }
                }
            }
            for (std::uint32_t node = 0; node != count; ++node)
            {
                if (node == plan->root())
                    continue;
                if (virtual_edge_to_parent[node] == invalid32 ||
                    virtual_edge_from_parent[node] == invalid32)
                {
                    throw std::runtime_error("SPQR traversal edge lacks indexed virtual twins");
                }
            }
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
            // Leaf with no children. Its two edges were saved at setup, so no need to decode again
            if (!state_slots.empty() && (state_slots[node] & packed_leaf))
            {
                if (!(state_slots[node] & packed_down_ready))
                    throw std::runtime_error("packed snarl leaf not initialized");
                return;
            }
            const std::uint32_t parent = plan->parent(node);
            const auto skeleton = tree->skeleton(node);
            if (const auto *series = skeleton.leaf_series_recipe())
            {
                if (series[5] != parent || !plan->children(node).empty())
                    throw std::runtime_error("leaf series macro parent binding");
                BoundaryState state;
                state.pole = {{series[2], series[0]}};
                state.counts[0] = input_counts_at(series[4], series[2]);
                state.counts[1] = input_counts_at(series[3], series[0]);
                store_down(node, state);
                return;
            }
            const std::uint32_t parent_edge = indexed_virtual_edge_to(node, parent);
            const auto &boundary_edge = skeleton.edge(parent_edge);

            BoundaryState state;
            state.pole[0] = skeleton.original(boundary_edge.target);
            state.pole[1] = skeleton.original(boundary_edge.source);
            if (tree->compact_backed() && tree->node_type(node) != node_type_p)
            {
                // only edges at the two poles count, so use the CSR, not a scan of a huge skeleton
                const std::array<std::uint32_t, 2> local_poles{
                    {boundary_edge.target, boundary_edge.source}};
                for (unsigned p = 0; p < 2u; ++p)
                {
                    const auto incident = skeleton.incidences(local_poles[p]);
                    unsigned parent_occurrences = 0u;
                    for (const auto edge : incident)
                    {
                        if (edge == parent_edge)
                        {
                            ++parent_occurrences;
                            continue;
                        }
                        if (!skeleton.is_virtual(edge))
                        {
                            add(state.counts[p],
                                input_counts_at(skeleton.real_edge(edge), state.pole[p]));
                        }
                        else
                        {
                            const auto neighbor = skeleton.virtual_twin(edge).tree_node;
                            if (neighbor == parent || plan->parent(neighbor) != node)
                                throw std::runtime_error("snarl boundary child binding");
                            const auto down = down_state(neighbor);
                            const auto *count = counts_at(down, state.pole[p]);
                            if (!down.valid() || count == nullptr)
                                throw std::runtime_error("snarl boundary child pole");
                            add(state.counts[p], *count);
                        }
                    }
                    if (parent_occurrences != 1u)
                        throw std::runtime_error("snarl boundary parent incidence");
                }
                store_down(node, state);
                return;
            }
            const bool capture_p = local_s3_enabled && derive_outside && tree->compact_backed() &&
                                   tree->node_type(node) == node_type_p &&
                                   skeleton.node_count() == 2u && skeleton.edge_count() <= 7u &&
                                   plan->children(node).size() <= 4u;
            // At most six branches, so each count fits in a byte. The counts go in the unused S cut slot.
            // The parent side is added later, once every S cut summary is ready
            std::array<std::uint32_t, 3> signatures{{0u, 0xffffffffu, 0u}};
            bool rejected_p = false;
            const auto capture_branch = [&](const BoundaryState &branch, std::uint32_t neighbor)
            {
                if (!capture_p || rejected_p)
                    return;
                const auto *a = counts_at(branch, skeleton.original(0u));
                const auto *b = counts_at(branch, skeleton.original(1u));
                if (!a || !b)
                    throw std::logic_error("snarl P summary pole mismatch");
                if (mixed(*a) || mixed(*b))
                {
                    rejected_p = true;
                    return;
                }
                const auto sa = unique_sign(*a), sb = unique_sign(*b);
                const unsigned li = sa == Sign::minus ? 1u : 0u;
                const unsigned ri = sb == Sign::minus ? 1u : 0u;
                if (sa != Sign::none)
                    signatures[2] += 1u << (8u * li);
                if (sb != Sign::none)
                    signatures[2] += 1u << (8u * (ri + 2u));
                if (sa == Sign::none || sb == Sign::none)
                    return;
                const auto q = 2u * li + ri, shift = 8u * q;
                if (((signatures[0] >> shift) & 255u) == 0u && neighbor != invalid32)
                {
                    const auto children = plan->children(node);
                    unsigned ordinal = 0u;
                    while (ordinal < children.size() && children.at(ordinal) != neighbor)
                        ++ordinal;
                    if (ordinal == children.size())
                        throw std::logic_error("snarl P child summary binding");
                    signatures[1] = (signatures[1] & ~(255u << shift)) | (ordinal << shift);
                }
                signatures[0] += 1u << shift;
            };

            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint64_t input = skeleton.real_edge(edge);
                    BoundaryState real;
                    real.pole = state.pole;
                    for (std::size_t pole = 0; pole < state.pole.size(); ++pole)
                    {
                        const auto count = input_counts_at(input, state.pole[pole]);
                        add(state.counts[pole], count);
                        if (capture_p)
                            real.counts[pole] = count;
                    }
                    capture_branch(real, invalid32);
                    continue;
                }
                const std::uint32_t neighbor = skeleton.virtual_twin(edge).tree_node;
                if (neighbor == parent)
                    continue;
                const auto down = down_state(neighbor);
                capture_branch(down, neighbor);
                merge_boundary(state, down);
            }
            store_down(node, state);
            if (capture_p)
            {
                auto &stored = states.at(state_slot(node));
                stored.s_cuts = signatures;
                stored.s_cut_count = rejected_p ? p_signature_rejected : p_signature_ready;
            }
        }

        void build_local_counts_for_parent_skeleton(std::uint32_t parent,
                                                    const qspqrv::SkeletonReader &skeleton,
                                                    std::vector<Counts> &out)
        {
            out.assign(skeleton.node_count(), Counts{});
            for (std::uint32_t edge = 0; edge < skeleton.edge_count(); ++edge)
            {
                const auto &record = skeleton.edge(edge);
                if (!skeleton.is_virtual(edge))
                {
                    const std::uint64_t input = skeleton.real_edge(edge);
                    const std::uint32_t source_block = skeleton.original(record.source);
                    const std::uint32_t target_block = skeleton.original(record.target);
                    add(out.at(record.source), input_sign_at(input, source_block));
                    add(out.at(record.target), input_sign_at(input, target_block));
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
                add(out.at(record.source), *at_source);
                add(out.at(record.target), *at_target);
            }
        }

        // Sum over the skeleton once, then subtract each child. Workers share no counters
        void compute_all_up(std::uint32_t parent)
        {
            if (derive_outside && !verify_outside)
                return;
            if (plan->children(parent).empty())
                return;
            const auto skeleton = tree->skeleton(parent);
            build_local_counts_for_parent_skeleton(parent, skeleton, local_counts);
            for (const auto child : plan->children(parent))
            {
                const auto child_edge = indexed_virtual_edge_to(parent, child);
                const auto child_side = down_state(child);
                if (!child_side.valid())
                    throw std::runtime_error("missing child boundary before parent-push reroot");
                BoundaryState result;
                result.pole = child_side.pole;
                const auto edge = skeleton.edge(child_edge);
                for (std::size_t pole = 0; pole < result.pole.size(); ++pole)
                {
                    auto local = invalid32;
                    if (skeleton.original(edge.source) == result.pole[pole])
                        local = edge.source;
                    else if (skeleton.original(edge.target) == result.pole[pole])
                        local = edge.target;
                    const auto *excluded = counts_at(child_side, result.pole[pole]);
                    if (local == invalid32 || excluded == nullptr)
                        throw std::runtime_error("parent-push reroot boundary pole");
                    result.counts[pole] = subtract(local_counts.at(local), *excluded);
                }
                legacy_up.at(child) = result;
                if (verify_outside)
                {
                    const auto derived = derived_outside(child);
                    for (std::size_t pole = 0; pole != 2u; ++pole)
                        if (derived.pole[pole] != result.pole[pole] ||
                            derived.counts[pole].plus != result.counts[pole].plus ||
                            derived.counts[pole].minus != result.counts[pole].minus)
                            throw std::runtime_error(
                                "snarl complement differs from parent-push oracle");
                }
            }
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
                                        const topov::QueryTopologyArc64 &arc) const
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
            constexpr auto ambiguous_value = invalid32 - 1u;
            if (!dense_unique_neighbors.empty())
            {
                const auto cached = dense_unique_neighbors.at(key);
                if (cached != invalid32)
                    return cached == ambiguous_value ? invalid32 : cached;
            }
            else
            {
                const auto cached = unique_neighbors.find(key);
                if (cached != unique_neighbors.end())
                    return cached->second;
            }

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
            int repeated_loops = -1;
            for (std::uint64_t i = range.first; i < range.second && !ambiguous; ++i)
            {
                const auto &arc = csr_arcs.at(i);
                // Self loops were split by a middle node, so a loop reaches here only through that node
                if (arc.neighbor == node)
                    continue;
                if (legacy_signed_loop_triviality && arc.neighbor == node)
                {
                    // repeated self links get split in buildSnarlGraph, so check only nodes with a loop
                    if (repeated_loops < 0)
                    {
                        unsigned count = 0;
                        for (auto j = range.first; j < range.second && count < 2u; ++j)
                        {
                            const auto loop = csr_arcs.at(j);
                            if (loop.neighbor == node &&
                                loop.flags == topov::arc_self_loop_first_flag)
                                ++count;
                        }
                        repeated_loops = count >= 2u;
                    }
                    if (repeated_loops)
                        continue;
                }
                const auto signs = arc_signs(node, arc);
                // for signed output a self loop takes its source sign at both ends
                const auto incident_sign =
                    legacy_signed_loop_triviality && arc.flags == topov::arc_self_loop_second_flag
                        ? signs.second
                        : signs.first;
                if (incident_sign != sign)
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
            if (!dense_unique_neighbors.empty())
                dense_unique_neighbors.at(key) = slot == invalid32 ? ambiguous_value : slot;
            else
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

        bool matches_known_p(std::uint64_t a, std::uint64_t b) const noexcept
        {
            if (b < a)
                std::swap(a, b);
            return known_p_owner != invalid32 && a == known_p_lo && b == known_p_hi;
        }

        bool known_nontrivial(const OrientedEndpoint &first, const OrientedEndpoint &second,
                              std::uint64_t a, std::uint64_t b)
        {
            if (first.sign == Sign::none || second.sign == Sign::none)
                return oriented_pair_nontrivial(first, second);
            auto sa = unsigned(first.sign == Sign::minus),
                 sb = unsigned(second.sign == Sign::minus);
            if (b < a)
                std::swap(sa, sb);
            const unsigned q = 2u * sa + sb;
            if (cached_p_owner != known_p_owner)
            {
                cached_p_owner = known_p_owner;
                cached_p_signatures = 0u;
            }
            auto &flags = known_p_signatures.empty() ? cached_p_signatures
                                                     : known_p_signatures.at(known_p_owner);
            if (!(flags & (1u << q)))
            {
                const bool nt = oriented_pair_nontrivial(first, second);
                flags |= (1u << q) | (unsigned(nt) << (q + 4u));
            }
            return (flags & (1u << (q + 4u))) != 0u;
        }

        template <class Work> void with_known_p(std::uint32_t owner, Work &&work)
        {
            if (cached_p_projection_owner != owner)
            {
                const auto poles = tree->parallel_poles(owner);
                cached_p_projection_lo = raw_node(topology_node(poles[0]));
                cached_p_projection_hi = raw_node(topology_node(poles[1]));
                if (cached_p_projection_hi < cached_p_projection_lo)
                    std::swap(cached_p_projection_lo, cached_p_projection_hi);
                cached_p_projection_owner = owner;
            }
            const auto previous = known_p_owner;
            const auto old_lo = known_p_lo, old_hi = known_p_hi;
            known_p_owner = owner;
            known_p_lo = cached_p_projection_lo;
            known_p_hi = cached_p_projection_hi;
            try
            {
                work();
            }
            catch (...)
            {
                known_p_owner = previous;
                known_p_lo = old_lo;
                known_p_hi = old_hi;
                throw;
            }
            known_p_owner = previous;
            known_p_lo = old_lo;
            known_p_hi = old_hi;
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
            const bool known = matches_known_p(first_raw, second_raw);
            const bool nontrivial = known ? known_nontrivial(first, second, first_raw, second_raw)
                                          : oriented_pair_nontrivial(first, second);
            if (signed_sink)
                signed_sink->push_snarl(first_raw, static_cast<std::uint8_t>(first.sign),
                                        second_raw, static_cast<std::uint8_t>(second.sign),
                                        nontrivial, first.node, second.node);
            const auto pair = make_raw_topology_pair(first_raw, second_raw, snarl_mask(),
                                                     nontrivial ? snarl_mask() : 0u);
            if (known)
                sink.push_known_p_pair(known_p_owner, pair);
            else
                sink.push_pair(pair);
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
            const bool known = matches_known_p(raw_node(first.node), raw_node(second.node));
            const bool nontrivial =
                known ? known_nontrivial(first, second, raw_node(first.node), raw_node(second.node))
                      : oriented_pair_nontrivial(first, second);
            if (signed_sink)
                signed_sink->push_snarl(raw_node(first.node), static_cast<std::uint8_t>(first.sign),
                                        raw_node(second.node),
                                        static_cast<std::uint8_t>(second.sign), nontrivial,
                                        first.node, second.node);
            const auto clique = make_raw_topology_clique_view(
                clique_endpoints.data(), clique_endpoints.size(), snarl_mask(),
                nontrivial ? snarl_mask() : 0u, factor_id);
            if (known)
                sink.push_known_p_clique(known_p_owner, clique);
            else
                sink.push_clique(clique);
        }

        Sign skeleton_edge_sign(std::uint32_t owner, const qspqrv::SkeletonReader &skeleton,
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

        std::uint32_t other_endpoint(const qspqrv::SkeletonEdge &edge, std::uint32_t node) const
        {
            if (edge.source == node)
                return edge.target;
            if (edge.target == node)
                return edge.source;
            throw std::runtime_error("skeleton incidence endpoint mismatch");
        }

        bool mixed_self_loop(std::uint32_t node)
        {
            // always false, because a loop makes its node a bad cut (see bind_loop_records)
            (void)node;
            return false;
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
            if (!state_slots.empty() && (state_slots[node] & (packed_leaf | packed_cuts_ready)) ==
                                            (packed_leaf | packed_cuts_ready))
            {
                // This leaf was finished on its first read. Its cut bit is still set for P nodes
                return;
            }
            const auto skeleton = tree->skeleton(node);
            SnarlNodeState result;
            if (known_p_enabled && node != plan->root() && plan->children(node).empty() &&
                tree->node_type(plan->parent(node)) == node_type_p && skeleton.node_count() == 3u &&
                skeleton.edge_count() == 3u)
            {
                with_known_p(plan->parent(node),
                             [&]
                             {
                                 if (!emit_local_s3(node, skeleton, sink, result))
                                     emit_s_body(node, skeleton, sink, result);
                             });
            }
            else
                emit_s_body(node, skeleton, sink, result);
            store_s_cuts(node, result);
        }

        bool emit_local_s3(std::uint32_t node, const qspqrv::SkeletonReader &sk,
                           RawTopologySink &sink, SnarlNodeState &result,
                           const SpCompressLeafRecipe64 *native_series = nullptr)
        {
            if (!local_s3_enabled || !derive_outside)
                return false;
            const auto parent = plan->parent(node);
            if (!native_series && !sk.has_cyclic_order())
                return false;
            SpCompressLeafRecipe64 converted{};
            if (!native_series)
                if (const auto *old = sk.leaf_series_recipe())
                {
                    converted = {old[0], old[1], old[2], old[3],
                                 old[4], old[5], old[6], qspqrv::no_edge};
                    native_series = &converted;
                }
            std::array<std::uint32_t, 3> local{}, mapped{};
            std::array<Sign, 3> previous{}, next{};
            previous.fill(Sign::none);
            next.fill(Sign::none);
            if (const auto *series = native_series)
            {
                // The S3 leaf is the cycle pole_a, middle, pole_b, so read the three cut sides directly
                if (series->neighbor != parent)
                    throw std::runtime_error("snarl S3 recipe parent");
                const std::array<std::uint32_t, 3> vertices{
                    {series->pole_a, series->middle, series->pole_b}};
                for (unsigned i = 0; i < 3u; ++i)
                {
                    local[i] = vertices[i];
                    mapped[i] = topology_node(local[i]);
                }
                if (local[0] == local[1] || local[0] == local[2] || local[1] == local[2])
                    throw std::runtime_error("snarl S3 recipe repeated vertex");
                const auto sides = [&](std::uint64_t edge, std::uint32_t a, std::uint32_t b)
                {
                    const auto ep = input_endpoint(edge);
                    const auto orientation = input_orientation(edge);
                    if (ep.source == a && ep.target == b)
                        return std::array<Sign, 2>{
                            {source_sign(orientation), target_sign(orientation)}};
                    if (ep.source == b && ep.target == a)
                        return std::array<Sign, 2>{
                            {target_sign(orientation), source_sign(orientation)}};
                    throw std::runtime_error("snarl S3 recipe real-edge poles");
                };
                const auto first = sides(series->first, local[0], local[1]);
                const auto second = sides(series->second, local[1], local[2]);
                next[0] = first[0];
                previous[1] = first[1];
                next[1] = second[0];
                previous[2] = second[1];
                const auto complement = [&](std::uint32_t vertex, Sign inside)
                {
                    Counts total;
                    if (!live_degrees.empty())
                        total = live_degrees.at(vertex);
                    else
                    {
                        const auto degree = exact_degrees.at(block.node_begin + vertex);
                        total = {degree[0], degree[1]};
                    }
                    Counts one;
                    add(one, inside);
                    return unique_sign(subtract(total, one));
                };
                previous[0] = complement(local[0], next[0]);
                next[2] = complement(local[2], previous[2]);
            }
            else
            {
                for (unsigned i = 0; i < 3u; ++i)
                {
                    local[i] = sk.original(i);
                    mapped[i] = topology_node(local[i]);
                }
                if (local[0] == local[1] || local[0] == local[2] || local[1] == local[2])
                    return false;
                unsigned virtual_count = 0u;
                for (unsigned e = 0; e < 3u; ++e)
                {
                    const unsigned b = (e + 1u) % 3u;
                    const auto edge = sk.edge(e);
                    if (!((edge.source == e && edge.target == b) ||
                          (edge.source == b && edge.target == e)))
                        throw std::runtime_error("query S3 cyclic-order binding");
                    if (edge.real_edge != qspqrv::no_edge)
                    {
                        const auto ep = input_endpoint(edge.real_edge);
                        const auto o = input_orientation(edge.real_edge);
                        const auto sign_at = [&](std::uint32_t v) {
                            return ep.source == v   ? source_sign(o)
                                   : ep.target == v ? target_sign(o)
                                                    : Sign::none;
                        };
                        next[e] = sign_at(local[e]);
                        previous[b] = sign_at(local[b]);
                    }
                    else
                    {
                        if (sk.virtual_twin(e).tree_node != parent)
                            return false;
                        ++virtual_count;
                        const auto outside = outside_side(node);
                        const auto a_counts = counts_at(outside, local[e]);
                        const auto b_counts = counts_at(outside, local[b]);
                        next[e] = a_counts ? unique_sign(*a_counts) : Sign::none;
                        previous[b] = b_counts ? unique_sign(*b_counts) : Sign::none;
                    }
                }
                if (virtual_count != 1u)
                    return false;
            }
            result.s_cut_count = 0u;
            std::array<unsigned, 3> cuts{};
            unsigned count = 0u;
            for (unsigned i = 0; i < 3u; ++i)
            {
                const auto record = node_record(mapped[i]);
                const bool eligible =
                    (!(record.flags & topov::node_cut_flag) || bad_class(record) == 1u) &&
                    previous[i] != Sign::none && next[i] != Sign::none && previous[i] != next[i];
                if (eligible)
                {
                    cuts[count++] = i;
                    result.s_cuts[result.s_cut_count++] = mapped[i];
                }
            }
            if (profile_local_s3)
                ++local_s3_nodes;
            // keep the same cyclic event order, because emit_p() still runs after all S cuts are ready
            if (count < 2u)
                return true;
            for (unsigned i = 0; i < count; ++i)
            {
                const auto a = cuts[i], b = cuts[(i + 1u) % count];
                push_pair(sink, {mapped[a], next[a]}, {mapped[b], previous[b]});
            }
            if (count == 3u)
                for (unsigned i = 0; i < 3u; ++i)
                {
                    const auto c = cuts[i];
                    if (!mixed_self_loop(mapped[c]))
                        continue;
                    const auto a = cuts[(i + 2u) % 3u], b = cuts[(i + 1u) % 3u];
                    const OrientedEndpoint first{mapped[a], next[a]},
                        second{mapped[b], previous[b]};
                    if (first.node != second.node && verify_small_component(first, second))
                        push_pair(sink, first, second);
                }
            return true;
        }

        void emit_s_body(std::uint32_t node, const qspqrv::SkeletonReader &skeleton,
                         RawTopologySink &sink, SnarlNodeState &node_state)
        {
            node_state.s_cut_count = 0;
            if (skeleton.node_count() < 2u || skeleton.edge_count() < 2u)
                return;

            auto &cycle_nodes = s_cycle_nodes;
            auto &cycle_edges = s_cycle_edges;
            const bool indexed_cycle = skeleton.has_cyclic_order();
            if (!indexed_cycle)
            {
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
            }
            const std::size_t cycle_size = skeleton.node_count();
            const auto cycle_node = [&](std::size_t i)
            { return indexed_cycle ? static_cast<std::uint32_t>(i) : cycle_nodes[i]; };
            const auto cycle_edge = [&](std::size_t i)
            { return indexed_cycle ? static_cast<std::uint32_t>(i) : cycle_edges[i]; };

            auto &cuts = s_cuts;
            cuts.clear();
            cuts.reserve(cycle_size);

            for (std::size_t i = 0; i < cycle_size; ++i)
            {
                const std::uint32_t block_local = skeleton.original(cycle_node(i));
                const std::uint32_t topology_local = topology_node(block_local);
                const auto &record = node_record(topology_local);
                bool eligible =
                    ((record.flags & topov::node_cut_flag) != 0u && bad_class(record) == 1u) ||
                    ((record.flags & topov::node_cut_flag) == 0u);
                const std::uint32_t previous = cycle_edge((i + cycle_size - 1u) % cycle_size);
                const std::uint32_t next = cycle_edge(i);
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
            const BoundaryState down = down_state(child);
            const BoundaryState up = outside_side(child);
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
            if (known_p_enabled)
                with_known_p(node, [&] { emit_p_body(node, sink); });
            else
                emit_p_body(node, sink);
        }

        void emit_p_body(std::uint32_t node, RawTopologySink &sink)
        {
            const auto &cached = states.at(state_slot(node));
            if (cached.s_cut_count == p_signature_rejected)
                return;
            if (cached.s_cut_count == p_signature_ready)
            {
                const auto poles = tree->parallel_poles(node);
                const auto left_node = topology_node(poles[0]),
                           right_node = topology_node(poles[1]);
                if (dangling_outside(left_node) || dangling_outside(right_node))
                    return;
                const auto outside = outside_side(node);
                const auto *a = counts_at(outside, poles[0]);
                const auto *b = counts_at(outside, poles[1]);
                if (!a || !b)
                    throw std::logic_error("snarl P outside poles");
                if (mixed(*a) || mixed(*b))
                    return;
                const auto sa = unique_sign(*a), sb = unique_sign(*b);
                const unsigned pl = sa == Sign::minus ? 1u : 0u;
                const unsigned pr = sb == Sign::minus ? 1u : 0u;
                for (unsigned li = 0; li < 2u; ++li)
                    for (unsigned ri = 0; ri < 2u; ++ri)
                    {
                        const unsigned q = 2u * li + ri, shift = 8u * q;
                        const bool parent_left = sa != Sign::none && pl == li;
                        const bool parent_right = sb != Sign::none && pr == ri;
                        const unsigned local = (cached.s_cuts[0] >> shift) & 255u;
                        const unsigned shared = local + unsigned(parent_left && parent_right);
                        if (!shared ||
                            ((cached.s_cuts[2] >> (8u * li)) & 255u) + parent_left != shared ||
                            ((cached.s_cuts[2] >> (8u * (ri + 2u))) & 255u) + parent_right !=
                                shared)
                            continue;
                        if (shared == 1u)
                        {
                            std::uint32_t neighbor = plan->parent(node);
                            if (local)
                            {
                                const auto ordinal = (cached.s_cuts[1] >> shift) & 255u;
                                neighbor =
                                    ordinal == 255u ? invalid32 : plan->children(node).at(ordinal);
                            }
                            if (neighbor != invalid32 && tree->node_type(neighbor) == node_type_s &&
                                foreign_cut(neighbor, left_node, right_node))
                                continue;
                        }
                        const auto factor_id = (std::uint64_t(node) << 2u) | (li << 1u) | ri;
                        push_p_factor(sink, {left_node, li ? Sign::minus : Sign::plus},
                                      {right_node, ri ? Sign::minus : Sign::plus}, factor_id);
                    }
                return;
            }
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
                    const std::uint64_t input = skeleton.real_edge(edge);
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
                                if (foreign_cut(neighbor, left_node, right_node))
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
            if (tree->has_s_memberships())
            {
                const auto a = tree->s_memberships(first);
                const auto b = tree->s_memberships(second);
                std::uint64_t i = 0u, j = 0u;
                while (i < a.size() && j < b.size())
                {
                    const auto left = a.at(i), right = b.at(j);
                    if (left == right)
                    {
                        if (left >= tree->tree_node_count() || tree->node_type(left) != node_type_s)
                            throw std::runtime_error("invalid persisted S membership owner");
                        return true;
                    }
                    if (left < right)
                        ++i;
                    else
                        ++j;
                }
                return false;
            }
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

        void emit_e(RawTopologySink &sink, std::uint64_t first = 0,
                    std::uint64_t last = std::numeric_limits<std::uint64_t>::max())
        {
            const auto edge_in_s = derive_outside && !has_self_loops
                                       ? tree->real_edge_s_memberships()
                                       : spqrv::BorrowedSpqrSpan<std::uint8_t>{};
            if (degree_codes.size < block.node_end)
            {
                throw std::runtime_error("TOPOLOGY block degree codes are truncated");
            }
            for (std::uint64_t edge = first; edge < std::min(last, input_edge_count()); ++edge)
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
                    if (flipped &&
                        (!edge_in_s.empty() ? edge_in_s.at(edge) != 0u
                                            : share_s_node(endpoints.source, endpoints.target)))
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
            reader_view = {};
            tree = nullptr;
            if (plan && plan->tree_node_count() >= 100000u)
            {
                std::vector<SnarlNodeState>().swap(states);
                std::vector<std::uint32_t>().swap(state_slots);
                std::vector<BoundaryState>().swap(legacy_up);
                std::vector<Counts>().swap(live_degrees);
            }
        }

        void validate_and_prepare(const qspqrv::KernelTreeReader &borrowed_tree,
                                  const topov::QueryMappedTopologyView64 &mapped_topology,
                                  const topov::TopologyBlockRecord &topology_block,
                                  const SpqrTraversalPlan &traversal_plan,
                                  bool phase_barriers = false,
                                  RawTopologySink *early_leaf_output = nullptr)
        {
            known_p_enabled = false;
            std::vector<std::uint32_t>().swap(dense_unique_neighbors);
            known_p_owner = invalid32;
            cached_p_projection_owner = invalid32;
            cached_boundary_parent = invalid32;
            local_s3_enabled = phase_barriers && std::getenv("BF_EXPERIMENTAL_J1_PIPELINE") &&
                               !std::getenv("BF_DISABLE_LOCAL_SNARL_S3");
            profile_local_s3 = false;
            local_s3_nodes = 0u;
            qspqrv::require_kernel_plan_binding(borrowed_tree, traversal_plan);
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

            shared->tree = &borrowed_tree;
            bind_reader(borrowed_tree);
            topology = &mapped_topology;
            plan = &traversal_plan;
            block = topology_block;
            nodes = topology->nodes();
            edges = topology->query_edges();
            csr_offsets = topology->csr_offsets();
            csr_arcs = topology->query_csr_arcs();
            bind_loop_records(*topology);
            block_nodes = topology->block_nodes();
            degree_codes = topology->block_node_degree_codes();
            input_orientations = topology->block_input_orientations();
            input_endpoints = topology->block_input_endpoints();
            exact_degrees = topology->exact_block_degrees();
            live_degrees.clear();
            has_self_loops = false;
            const char *disable_outside = std::getenv("BF_DISABLE_SNARL_COMPLEMENT");
            const char *verify = nullptr;
            derive_outside =
                !exact_degrees.empty() && !(disable_outside && disable_outside[0] == '1');
            verify_outside = derive_outside && verify && verify[0] == '1';
            if (derive_outside && exact_degrees.size < block.node_end)
                throw std::runtime_error("snarl exact block degree range");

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
            if (block_node_count() > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::length_error("snarl block exceeds local id width");
            }
            const bool build_live_degrees = tree->compact_backed() && exact_degrees.empty() &&
                                            !(disable_outside && disable_outside[0] == '1');
            if (build_live_degrees)
            {
                live_degrees.assign(block_node_count(), {});
                derive_outside = true;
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
                const auto orientation = input_orientations.at(i);
                if (build_live_degrees)
                {
                    add(live_degrees[endpoint.source], source_sign(orientation));
                    add(live_degrees[endpoint.target], endpoint.source == endpoint.target
                                                           ? source_sign(orientation)
                                                           : target_sign(orientation));
                }
                if (endpoint.source == endpoint.target)
                {
                    has_self_loops = true;
                    // Stored degrees count self loops another way, so fall back here
                    if (!build_live_degrees)
                    {
                        derive_outside = false;
                        verify_outside = false;
                    }
                }
            }

            states.clear();
            state_slots.clear();
            const auto state_count = traversal_plan.tree_node_count();
            const bool pack_states = phase_barriers && tree->compact_backed() &&
                                     state_count >= 100000u && state_count < packed_leaf;
            const bool summarize_empty_s3 = pack_states && derive_outside &&
                                            std::getenv("BF_DISABLE_LOCAL_SNARL_S3") == nullptr;
            // Only for serial output. The outside of the block is known, so these leaf cuts skip the parent's DP
            const bool emit_native_s3 = summarize_empty_s3 && early_leaf_output;
            const auto neighbor_budget = std::max<std::uint64_t>(64u, 4u * block_node_count());
            if (unique_neighbors.bucket_count() > neighbor_budget)
            {
                decltype(unique_neighbors) empty;
                unique_neighbors.swap(empty);
            }
            else if (!unique_neighbors.empty())
                unique_neighbors.clear();
            known_p_signatures.clear();
            if (emit_native_s3)
            {
                local_s3_enabled = known_p_enabled = true;
                known_p_signatures.resize(state_count);
                if (nodes.size <= std::uint64_t{invalid32} - 1u &&
                    nodes.size <= 2u * block_node_count())
                    dense_unique_neighbors.assign(2u * nodes.size, invalid32);
                signed_sink = nullptr;
                legacy_signed_loop_triviality = false;
            }
            if (pack_states)
                state_slots.resize(state_count);
            std::uint32_t dense_states = 0u;
            legacy_up.assign(
                !derive_outside || verify_outside ? traversal_plan.tree_node_count() : 0u, {});
            if (!phase_barriers)
            {
                p_pending_s_neighbors.assign(traversal_plan.tree_node_count(), 0u);
                p_status.assign(traversal_plan.tree_node_count(), 0u);
            }
            else
            {
                p_pending_s_neighbors.clear();
                p_status.clear();
            }
            build_virtual_edge_lookup();
            p_remaining = 0u;
            s_memberships.clear();
            for (std::uint32_t node = 0; node < traversal_plan.tree_node_count(); ++node)
            {
                const std::uint8_t type = tree->node_type(node);
                if (type > node_type_r)
                {
                    throw std::runtime_error("SPQR node type is invalid");
                }
                if (pack_states)
                {
                    bool leaf = false;
                    bool silent = false, foreign = false;
                    BoundaryState leaf_down;
                    SpCompressLeafRecipe64 prepared_leaf{};
                    if (type == node_type_s && node != plan->root() &&
                        plan->children(node).empty() &&
                        tree->node_type(plan->parent(node)) == node_type_p)
                    {
                        if (tree->leaf_triangle(node, prepared_leaf))
                        {
                            const auto &r = prepared_leaf;
                            leaf = r.neighbor == plan->parent(node) && r.pole_a != r.middle &&
                                   r.pole_a != r.pole_b && r.middle != r.pole_b;
                            if (leaf)
                            {
                                leaf_down.pole = {{r.pole_b, r.pole_a}};
                                leaf_down.counts[0] = input_counts_at(r.second, r.pole_b);
                                leaf_down.counts[1] = input_counts_at(r.first, r.pole_a);
                                if (summarize_empty_s3 && !emit_native_s3)
                                {
                                    bool possible_boundary_cut = false;
                                    for (unsigned p = 0; p < 2u; ++p)
                                    {
                                        Counts total;
                                        if (!live_degrees.empty())
                                            total = live_degrees.at(leaf_down.pole[p]);
                                        else
                                        {
                                            const auto d = exact_degrees.at(block.node_begin +
                                                                            leaf_down.pole[p]);
                                            total = {d[0], d[1]};
                                        }
                                        const auto inside = unique_sign(leaf_down.counts[p]);
                                        const auto outside =
                                            unique_sign(subtract(total, leaf_down.counts[p]));
                                        possible_boundary_cut |=
                                            outside != Sign::none && outside != inside;
                                    }
                                    silent = !possible_boundary_cut;
                                    if (silent)
                                    {
                                        const auto first =
                                            unique_sign(input_counts_at(r.first, r.middle));
                                        const auto second =
                                            unique_sign(input_counts_at(r.second, r.middle));
                                        const auto record = node_record(topology_node(r.middle));
                                        foreign = (!(record.flags & topov::node_cut_flag) ||
                                                   bad_class(record) == 1u) &&
                                                  first != Sign::none && second != Sign::none &&
                                                  first != second;
                                    }
                                }
                            }
                        }
                    }
                    state_slots[node] = leaf ? packed_leaf : dense_states++;
                    if (leaf)
                        store_down(node, leaf_down);
                    if (silent)
                        state_slots[node] |=
                            packed_cuts_ready | (foreign ? packed_foreign_cut : 0u);
                    else if (leaf && emit_native_s3)
                    {
                        SnarlNodeState cuts;
                        with_known_p(plan->parent(node),
                                     [&]
                                     {
                                         if (!emit_local_s3(node, {}, *early_leaf_output, cuts,
                                                            &prepared_leaf))
                                             throw std::logic_error(
                                                 "native leaf preparation lost its recipe");
                                     });
                        store_s_cuts(node, cuts);
                    }
                }
                if (type == node_type_p && !phase_barriers)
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
                if (type != node_type_s || tree->has_s_memberships() ||
                    (derive_outside && !has_self_loops && !tree->real_edge_s_memberships().empty()))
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
            states.resize(pack_states ? dense_states : state_count);
            std::sort(s_memberships.begin(), s_memberships.end());
            s_memberships.erase(std::unique(s_memberships.begin(), s_memberships.end()),
                                s_memberships.end());

            reroot_seen = 0;
            reroot_begun = false;
            is_finished = false;
            is_prepared = true;
        }

        void make_clique_factor(const std::vector<OrientedEndpoint> &oriented,
                                std::uint64_t factor_id, RawTopologySink &sink)
        {
            const bool observe_occurrence = signed_sink && signed_sink->wants_clique_occurrences();
            if (observe_occurrence)
            {
                signed_clique_occurrence.clear();
                signed_clique_occurrence.reserve(oriented.size());
                for (const auto &endpoint : oriented)
                {
                    if (endpoint.node == invalid32 || endpoint.sign == Sign::none ||
                        trash(endpoint.node))
                        continue;
                    signed_clique_occurrence.push_back(
                        {raw_node(endpoint.node), endpoint.node,
                         unique_neighbor(endpoint.node, endpoint.sign),
                         static_cast<std::uint8_t>(endpoint.sign)});
                }
                if (signed_clique_occurrence.size() >= 2u)
                    signed_sink->push_snarl_clique(signed_clique_occurrence.data(),
                                                   signed_clique_occurrence.size());
            }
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

            // The standalone output lists cut cliques as signed pairs, so keep the signs before merging
            if (signed_sink && !observe_occurrence)
            {
                for (std::size_t i = 0; i < oriented_raw.size(); ++i)
                {
                    for (std::size_t j = i + 1u; j < oriented_raw.size(); ++j)
                    {
                        const auto &a = oriented_raw[i];
                        const auto &b = oriented_raw[j];
                        if (std::get<0>(a) == std::get<0>(b) && std::get<2>(a) == std::get<2>(b))
                            continue;
                        signed_sink->push_snarl(
                            std::get<0>(a), static_cast<std::uint8_t>(std::get<2>(a)),
                            std::get<0>(b), static_cast<std::uint8_t>(std::get<2>(b)),
                            oriented_pair_nontrivial({std::get<1>(a), std::get<2>(a)},
                                                     {std::get<1>(b), std::get<2>(b)}),
                            std::get<1>(a), std::get<1>(b));
                    }
                }
            }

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
                    // Several nodes share this graph id, so pairs with this group are never trivial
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
    void SnarlWorkspace::bind_native_factors(const topov::QueryMappedTopologyView64 &topology,
                                             const topov::TopologyBlockRecord &block,
                                             bool dense_cache)
    {
        if (!topology.valid() || block.node_begin > block.node_end ||
            block.node_end > topology.block_nodes().size)
            throw std::invalid_argument("native snarl factor binding");
        auto &s = *impl_;
        s.topology = &topology;
        s.block = block;
        s.nodes = topology.nodes();
        s.edges = topology.query_edges();
        s.csr_offsets = topology.csr_offsets();
        s.csr_arcs = topology.query_csr_arcs();
        s.bind_loop_records(topology);
        s.known_p_enabled = false;
        s.known_p_owner = invalid32;
        s.unique_neighbors.clear();
        if (dense_cache && block.node_end - block.node_begin >= 100000u &&
            s.nodes.size <= std::uint64_t{invalid32} - 1u &&
            s.nodes.size <= 2u * (block.node_end - block.node_begin))
            s.dense_unique_neighbors.assign(2u * s.nodes.size, invalid32);
        else
            s.dense_unique_neighbors.clear();
        s.signed_sink = nullptr;
        s.legacy_signed_loop_triviality = false;
    }
    void SnarlWorkspace::emit_native_pair(std::uint32_t first, bool first_minus,
                                          std::uint32_t second, bool second_minus, bool p_factor,
                                          std::uint64_t factor_id, RawTopologySink &output)
    {
        const OrientedEndpoint a{first, first_minus ? Sign::minus : Sign::plus};
        const OrientedEndpoint b{second, second_minus ? Sign::minus : Sign::plus};
        impl_->signed_sink = output.signed_snarl_sink();
        if (p_factor)
            impl_->push_p_factor(output, a, b, factor_id);
        else
            impl_->push_pair(output, a, b);
    }
    void
    SnarlWorkspace::emit_native_two_pole_block(const topov::QueryMappedTopologyView64 &topology,
                                               const topov::TopologyBlockRecord &block,
                                               RawTopologySink &output)
    {
        if (block.node_end - block.node_begin != 2u ||
            block.input_edge_end - block.input_edge_begin < 2u)
            throw std::invalid_argument("native two-pole block shape");
        bind_native_factors(topology, block);
        auto &s = *impl_;
        const auto block_nodes = topology.block_nodes();
        const auto degrees = topology.block_node_degree_codes();
        const std::array<std::uint32_t, 2> poles{
            {block_nodes.at(block.node_begin), block_nodes.at(block.node_begin + 1u)}};
        s.signed_sink = output.signed_snarl_sink();
        s.legacy_signed_loop_triviality = s.signed_sink && s.signed_sink->legacy_loop_triviality();
        // repeated self links make this pole a cut, since buildSnarlGraph splits each copy
        // a mixed loop then adds a bad block, so count each loop once, not once per CSR entry
        const auto repeated_mixed_loop = [&](std::uint32_t node)
        {
            std::uint64_t loop_count = 0;
            std::uint64_t mixed_count = 0;
            const auto range = s.csr_range(node);
            for (auto i = range.first; i < range.second; ++i)
            {
                const auto arc = s.csr_arcs.at(i);
                if (arc.flags == topov::arc_self_loop_second_flag)
                    continue;
                const auto edge = s.edges.at(arc.edge);
                if (edge.source != node || edge.target != node)
                    continue;
                const auto signs = s.arc_signs(node, arc);
                const bool mixed = signs.first != signs.second;
                ++loop_count;
                mixed_count += mixed;
            }
            return loop_count > 1u && mixed_count != 0u;
        };
        if (repeated_mixed_loop(poles[0]) || repeated_mixed_loop(poles[1]))
            return;
        if (block.input_edge_end - block.input_edge_begin > 2u)
        {
            // same real branch counts as emit_p_body(), and every parallel link is counted
            if (s.dangling_outside(poles[0]) || s.dangling_outside(poles[1]))
                return;
            std::array<std::uint64_t, 2> left{}, right{};
            std::array<std::array<std::uint64_t, 2>, 2> both{};
            for (auto edge = block.input_edge_begin; edge < block.input_edge_end; ++edge)
            {
                const auto ep = topology.block_input_endpoints().at(edge);
                if (ep.source >= 2u || ep.target >= 2u)
                    throw std::runtime_error("native two-pole block endpoint");
                if (ep.source == ep.target)
                    return; // not a parallel edge block
                const auto orientation = topology.block_input_orientations().at(edge);
                auto a = source_sign(orientation), b = target_sign(orientation);
                if (ep.source == 1u)
                    std::swap(a, b);
                const unsigned li = a == Sign::minus, ri = b == Sign::minus;
                ++left[li];
                ++right[ri];
                ++both[li][ri];
            }
            for (unsigned li = 0; li < 2u; ++li)
                for (unsigned ri = 0; ri < 2u; ++ri)
                    if (both[li][ri] != 0u && left[li] == both[li][ri] && right[ri] == both[li][ri])
                        s.push_p_factor(output, {poles[0], li ? Sign::minus : Sign::plus},
                                        {poles[1], ri ? Sign::minus : Sign::plus}, 2u * li + ri);
            return;
        }
        for (unsigned i = 0; i < 2u; ++i)
        {
            if (s.cut(poles[i]) && bad_class(s.node_record(poles[i])) != 1u)
                return;
            const auto degree = degrees.at(block.node_begin + i);
            if (topov::decode_block_node_degree_plus(degree) != 1u ||
                topov::decode_block_node_degree_minus(degree) != 1u)
                return;
        }
        for (unsigned i = 0; i < 2u; ++i)
        {
            const auto edge = block.input_edge_begin + i;
            const auto endpoints = topology.block_input_endpoints().at(edge);
            if (endpoints.source >= 2u || endpoints.target >= 2u)
                throw std::runtime_error("native two-edge cycle endpoint");
            if (endpoints.source == endpoints.target)
                continue;
            const auto orientation = topology.block_input_orientations().at(edge);
            s.push_pair(output, {poles[endpoints.source], source_sign(orientation)},
                        {poles[endpoints.target], target_sign(orientation)});
        }
    }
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

    void SnarlRerootPolicy::prepare_block(const qspqrv::KernelTreeReader &tree,
                                          const topov::QueryMappedTopologyView64 &topology,
                                          const topov::TopologyBlockRecord &block,
                                          const SpqrTraversalPlan &plan)
    {
        if (workspace_ == nullptr || workspace_->impl_ == nullptr)
        {
            throw std::logic_error("snarl policy has no workspace");
        }
        workspace_->impl_->validate_and_prepare(tree, topology, block, plan);
    }

    void SnarlRerootPolicy::postorder(const qspqrv::KernelTreeReader &tree,
                                      const SpqrTraversalPlan &plan, std::uint32_t tree_node,
                                      RawTopologySink &)
    {
        auto &impl = *workspace_->impl_;
        if (!impl.is_prepared || impl.shared->tree != &tree || impl.plan != &plan)
        {
            throw std::logic_error("snarl policy postorder before prepare");
        }
        impl.compute_down(tree_node);
    }

    void SnarlRerootPolicy::begin_reroot(const qspqrv::KernelTreeReader &tree,
                                         const SpqrTraversalPlan &plan, std::uint32_t root,
                                         RawTopologySink &sink)
    {
        auto &impl = *workspace_->impl_;
        if (!impl.is_prepared || impl.shared->tree != &tree || impl.plan != &plan ||
            root != plan.root())
        {
            throw std::logic_error("snarl policy root binding mismatch");
        }
        if (impl.reroot_begun || impl.is_finished)
        {
            throw std::logic_error("snarl policy reroot began twice");
        }
        impl.reroot_begun = true;
        impl.signed_sink = sink.signed_snarl_sink();
        impl.legacy_signed_loop_triviality =
            impl.signed_sink && impl.signed_sink->legacy_loop_triviality();
        impl.compute_all_up(root);
        impl.emit_e(sink);
        impl.mark_tree_node_ready(root, sink);
        if (plan.tree_arc_count() == 0u)
            impl.finish(sink);
    }

    void SnarlRerootPolicy::reroot(const qspqrv::KernelTreeReader &tree,
                                   const SpqrTraversalPlan &plan, std::uint32_t parent,
                                   std::uint32_t child, RawTopologySink &sink)
    {
        auto &impl = *workspace_->impl_;
        if (!impl.is_prepared || impl.shared->tree != &tree || impl.plan != &plan ||
            plan.parent(child) != parent || !impl.reroot_begun || impl.is_finished)
        {
            throw std::logic_error("snarl policy reroot binding mismatch");
        }
        const std::uint64_t call = impl.reroot_seen;
        const bool trace =
            profile_snarl_reroot_for(plan.block()) && plan.tree_node_count() >= 1000000u;
        const bool force_trace = trace && call < 16u;
        if (!trace)
        {
            impl.compute_all_up(child);
            impl.emit_rr(parent, child, sink);
            impl.mark_tree_node_ready(child, sink);
            ++impl.reroot_seen;
            if (impl.reroot_seen == plan.tree_arc_count())
                impl.finish(sink);
            return;
        }
        auto phase_begin = ProfileClock::now();
        impl.compute_all_up(child);
        double seconds = profile_elapsed_seconds(phase_begin);
        if (force_trace || seconds >= 0.05)
        {
            trace_snarl_reroot(plan.block(), "compute_up", call, parent, child, seconds);
        }
        phase_begin = ProfileClock::now();
        impl.emit_rr(parent, child, sink);
        seconds = profile_elapsed_seconds(phase_begin);
        if (force_trace || seconds >= 0.05)
        {
            trace_snarl_reroot(plan.block(), "emit_rr", call, parent, child, seconds);
        }
        phase_begin = ProfileClock::now();
        impl.mark_tree_node_ready(child, sink);
        seconds = profile_elapsed_seconds(phase_begin);
        if (force_trace || seconds >= 0.05)
        {
            trace_snarl_reroot(plan.block(), "mark_ready", call, parent, child, seconds);
        }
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

    SpqrTopologyCertificate emit_cut_snarl_factors(const topov::QueryMappedTopologyView64 &topology,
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
        impl.signed_sink = sink.signed_snarl_sink();
        impl.legacy_signed_loop_triviality =
            impl.signed_sink && impl.signed_sink->legacy_loop_triviality();
        impl.nodes = topology.nodes();
        impl.edges = topology.query_edges();
        impl.csr_offsets = topology.csr_offsets();
        impl.csr_arcs = topology.query_csr_arcs();
        impl.bind_loop_records(topology);
        impl.unique_neighbors.clear();
        std::vector<std::uint32_t>().swap(impl.dense_unique_neighbors);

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

        std::uint64_t stop_count = 0u;
        for (std::uint64_t node = component.node_begin; node < component.node_end; ++node)
        {
            std::uint8_t flags = 0u;
            const std::uint32_t local = static_cast<std::uint32_t>(node);
            if (impl.good_cut(local) || impl.tip(local))
                flags |= stop_node;
            if (impl.trash(local))
                flags |= trash_node;
            stop_count += (flags & stop_node) != 0u;
            impl.component_state[static_cast<std::size_t>(node - component.node_begin)] = flags;
        }

        // Output at cut vertices repeats neighbor lookups, so use the dense cache for big components only
        if (count >= 100000u && impl.nodes.size <= 2u * count &&
            impl.nodes.size < std::uint64_t{invalid32} - 1u &&
            stop_count >= (impl.nodes.size + 7u) / 8u)
        {
            decltype(impl.unique_neighbors) empty;
            impl.unique_neighbors.swap(empty);
            impl.dense_unique_neighbors.assign(2u * impl.nodes.size, invalid32);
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
                    // Mix component_id into the local id. The result is not globally unique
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

    SpqrTopologyCertificate run_parallel_spqr_snarl_kernel(
        const qspqrv::KernelTreeReader &tree, const topov::QueryMappedTopologyView64 &topology,
        const topov::TopologyBlockRecord &block, const SpqrTraversalPlan &plan,
        const SpqrSubtreeSchedule &schedule, SnarlWorkspace &workspace,
        const std::vector<RawTopologySink *> &outputs)
    {
        if (!workspace.impl_ || outputs.size() != schedule.workers())
            throw std::invalid_argument("parallel snarl lanes");
        auto &state = *workspace.impl_;
        const bool serial = schedule.workers() == 1u;
        std::vector<std::unique_ptr<CountingRawTopologySink>> sinks;
        for (const auto *output : outputs)
            if (!output)
                throw std::invalid_argument("null parallel snarl sink");
        for (auto *output : outputs)
            sinks.emplace_back(std::make_unique<CountingRawTopologySink>(*output));
        const bool early_leaf_output = serial && tree.compact_backed() &&
                                       outputs[0]->accepts_known_p() &&
                                       !outputs[0]->signed_snarl_sink();
        // Both modes finish all S node summaries before any P output, so no ready flags are needed
        state.validate_and_prepare(tree, topology, block, plan, true,
                                   early_leaf_output ? sinks[0].get() : nullptr);
        if (serial && tree.compact_backed() && plan.tree_node_count() >= 100000u &&
            state.nodes.size <= std::uint64_t{invalid32} - 1u &&
            state.nodes.size <= 2u * state.block_node_count())
        {
            // two reserved values, unseen and ambiguous (the check above leaves room)
            if (state.dense_unique_neighbors.empty())
                state.dense_unique_neighbors.assign(2u * state.nodes.size, invalid32);
        }
        state.known_p_enabled = serial && outputs[0] && outputs[0]->accepts_known_p();
        if (serial && tree.compact_backed() && state.known_p_enabled)
            state.local_s3_enabled = std::getenv("BF_DISABLE_LOCAL_SNARL_S3") == nullptr;
        state.known_p_owner = invalid32;
        if (state.known_p_enabled)
            state.known_p_signatures.resize(plan.tree_node_count());
        state.p_pending_s_neighbors.clear();
        state.p_status.clear();
        std::vector<std::unique_ptr<SnarlWorkspace::Impl>> forks;
        std::vector<SnarlWorkspace::Impl *> contexts{&state};
        for (std::size_t lane = 0; lane < outputs.size(); ++lane)
        {
            if (lane)
            {
                forks.emplace_back(std::make_unique<SnarlWorkspace::Impl>(state.shared));
                contexts.push_back(forks.back().get());
            }
        }
        for (std::size_t lane = 0; lane < contexts.size(); ++lane)
        {
            contexts[lane]->profile_local_s3 = state.profile_local_s3;
            contexts[lane]->signed_sink = outputs[lane]->signed_snarl_sink();
            contexts[lane]->legacy_signed_loop_triviality =
                contexts[lane]->signed_sink &&
                contexts[lane]->signed_sink->legacy_loop_triviality();
        }
        if (!serial && !std::getenv("BF_DISABLE_PARALLEL_LOCAL_SNARL"))
        {
            for (std::size_t lane = 0; lane < contexts.size(); ++lane)
            {
                auto &local = *contexts[lane];
                local.known_p_enabled = outputs[lane]->accepts_known_p();
                local.known_p_owner = invalid32;
                local.cached_p_owner = invalid32;
                local.cached_p_signatures = 0u;
                local.local_s3_enabled =
                    local.known_p_enabled && !std::getenv("BF_DISABLE_LOCAL_SNARL_S3");
            }
        }
        std::vector<std::uint64_t> post(outputs.size()), pre(outputs.size());
        schedule.postorder(
            [&](auto lane, auto node)
            {
                contexts[lane]->compute_down(node);
                ++post[lane];
            });
        const auto emit_s_rr = [&](auto lane, auto id)
        {
            const auto node = static_cast<std::uint32_t>(id);
            if (tree.node_type(node) == node_type_s)
                contexts[lane]->emit_s(node, *sinks[lane]);
            if (node != plan.root())
                contexts[lane]->emit_rr(plan.parent(node), node, *sinks[lane]);
        };
        schedule.preorder(
            [&](auto lane, auto node)
            {
                contexts[lane]->compute_all_up(node);
                ++pre[lane];
                // Emitting S nodes and tree edges only needs this state and the finished child states,
                // so do it now while the data is in cache
                if (serial)
                    emit_s_rr(lane, node);
            });
        if (!serial)
            schedule.independent(plan.tree_node_count(), emit_s_rr);
        // all S summaries are done here, before any P node reads them
        schedule.independent(plan.tree_node_count(),
                             [&](auto lane, auto id)
                             {
                                 if (tree.node_type(id) == node_type_p)
                                     contexts[lane]->emit_p(id, *sinks[lane]);
                             });
        // Work in chunks to avoid one atomic operation per input edge
        constexpr std::uint64_t chunk = 16384;
        const auto chunks = (state.input_edge_count() + chunk - 1u) / chunk;
        schedule.batches(chunks, [&](auto lane, auto i)
                         { contexts[lane]->emit_e(*sinks[lane], i * chunk, (i + 1u) * chunk); });
        state.p_remaining = 0;
        state.is_finished = true;
        const auto certificate = subtree_certificate(plan, sinks, post, pre);
        state.reader_view = {};
        state.tree = nullptr;
        if (state.profile_local_s3)
        {
            std::uint64_t local_s3_nodes = 0u;
            for (const auto *context : contexts)
                local_s3_nodes += context->local_s3_nodes;
            if (local_s3_nodes)
                std::cerr << "[snarl-query-s3] nodes=" << local_s3_nodes << '\n';
        }
        // Nothing needs the DP states after output, so free them now for big blocks
        if (plan.tree_node_count() >= 100000u)
        {
            std::vector<SnarlNodeState>().swap(state.states);
            std::vector<std::uint32_t>().swap(state.state_slots);
            std::vector<BoundaryState>().swap(state.legacy_up);
            std::vector<Counts>().swap(state.live_degrees);
            std::vector<std::uint32_t>().swap(state.dense_unique_neighbors);
            std::vector<std::uint8_t>().swap(state.known_p_signatures);
        }
        return certificate;
    }

    SpqrTopologyCertificate run_spqr_snarl_kernel(const qspqrv::KernelTreeReader &tree,
                                                  const topov::QueryMappedTopologyView64 &topology,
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

            void postorder(const qspqrv::KernelTreeReader &tree, const SpqrTraversalPlan &plan,
                           std::uint32_t node, SpqrRerootWorkspace<EmptyState> &,
                           RawTopologySink &sink)
            {
                policy.postorder(tree, plan, node, sink);
            }

            void begin_reroot(const qspqrv::KernelTreeReader &tree, const SpqrTraversalPlan &plan,
                              std::uint32_t root, SpqrRerootWorkspace<EmptyState> &,
                              RawTopologySink &sink)
            {
                policy.begin_reroot(tree, plan, root, sink);
            }

            void reroot(const qspqrv::KernelTreeReader &tree, const SpqrTraversalPlan &plan,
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
            qspqrv::run_kernel_reroot(tree, plan, scheduler_workspace, sink, adapter);
        policy.finish_block(sink);
        return certificate;
    }

}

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
